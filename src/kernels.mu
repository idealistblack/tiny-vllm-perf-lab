#include "musa_compat.h"
#include "kernels.muh"
#include <iostream>
#include <vector>

// TODO perhaps share these between main.cpp and kernels.mu to not duplicate them?

constexpr int N_LAYERS = 24; // 固定适配 SmolLM2-1.7B
constexpr int EMBEDDING_LENGTH = 2048;
constexpr int KV_DIM = 2048;
constexpr int HEAD_DIM = 64;
constexpr float SQRT_HEAD_DIM = 8;
constexpr int NUM_Q_HEADS = 32;
constexpr int GQA_Q_TO_K_RATIO = 1;
constexpr int MAX_SEQ_LEN = 2048; // TODO: make it tunable
constexpr int BLOCK_SIZE = 16;    // TODO: tunable as well, defined the size of a single page in pagedattn
constexpr int V_OFFSET = BLOCK_SIZE * KV_DIM * sizeof(__mt_bfloat16);
constexpr int BLOCK_BYTES = V_OFFSET * 2;                    // * 2 because K and V
constexpr int MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN / BLOCK_SIZE; // 2048 / 16 = 128


float *d_inv_freq = nullptr; 
float *d_cos_table = nullptr; // [max_seq_len, head_dim]
float *d_sin_table = nullptr; // [max_seq_len, head_dim]

static musaStream_t g_compute_stream = nullptr;

void set_kernel_stream(musaStream_t stream)
{
    g_compute_stream = stream;
}

// prefill / shared

// gpu_input_tokens - N tokens
// gpu_input_embeds - N * sizeof(__mt_bfloat16) * 2048
// embed_tokens - (100000+smth, 2048)
// num_input_tokens - N (just N, not N tokens)
__global__ void embeddingGatherKernel(int *gpu_input_tokens, __mt_bfloat16 *gpu_input_embeds, __mt_bfloat16 *embed_tokens, int num_input_tokens)
{
    int workIndex = threadIdx.x + blockIdx.x * 2048;
    if (workIndex < num_input_tokens * 2048)
    {
        gpu_input_embeds[workIndex] = embed_tokens[gpu_input_tokens[blockIdx.x] * 2048 + threadIdx.x];
        gpu_input_embeds[workIndex + 1024] = embed_tokens[gpu_input_tokens[blockIdx.x] * 2048 + threadIdx.x + 1024];
    }
}

void embeddingGather(int *gpu_input_tokens, __mt_bfloat16 *gpu_input_embeds, __mt_bfloat16 *embed_tokens, int num_input_tokens)
{
    // even though embedding is 2048, I can only dispatch 1024 because it's max threads per block on my gpu
    embeddingGatherKernel<<<num_input_tokens, 1024, 0, g_compute_stream>>>(gpu_input_tokens, gpu_input_embeds, embed_tokens, num_input_tokens);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

constexpr int RMS_THREADS = 1024;
__global__ void rmsNormKernel(__mt_bfloat16 *input, __mt_bfloat16 *output, __mt_bfloat16 *norm_weights)
{
    constexpr int threads = RMS_THREADS;
    constexpr int count = EMBEDDING_LENGTH / threads;
    __shared__ float sums[threads / 32];
    const int t = threadIdx.x;
    const int idx = blockIdx.x * EMBEDDING_LENGTH + t;
    float values[count];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < count; ++i)
    {
        values[i] = (float)input[idx + i * threads];
        sum += values[i] * values[i];
    }
#pragma unroll
    for (int step = 1; step < 32; step *= 2)
        sum += __shfl_down_sync(WARP_FULL_MASK, sum, step);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();
    if (t < 32)
    {
        sum = t < threads / 32 ? sums[t] : 0.0f;
#pragma unroll
        for (int step = 1; step < threads / 32; step *= 2)
            sum += __shfl_down_sync(WARP_FULL_MASK, sum, step);
        if (t == 0) sums[0] = rsqrtf(sum / 2048.0f + 1.0e-5f);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < count; ++i)
        output[idx + i * threads] = (__mt_bfloat16)((values[i] * sums[0]) * (float)norm_weights[t + i * threads]);
}

// (N, 2048) -> (N, 2048)
void rmsNorm(__mt_bfloat16 *input, __mt_bfloat16 *output, __mt_bfloat16 *norm_weights, int num_tokens)
{
    rmsNormKernel<<<num_tokens, RMS_THREADS, 0, g_compute_stream>>>(input, output, norm_weights);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

void init_rope_frequencies(int head_dim, int max_seq_len, float rope_theta)
{
    int half_dim = head_dim / 2;
    std::vector<float> inv_freq(half_dim);
    for (int i = 0; i < half_dim; i++)
    {
        inv_freq[i] = 1.0f / std::pow(rope_theta, (2.0f * i) / head_dim);
    }
    musaMalloc(&d_inv_freq, half_dim * sizeof(float));
    musaMemcpy(d_inv_freq, inv_freq.data(), half_dim * sizeof(float), musaMemcpyHostToDevice);

    std::vector<float> cos_table(max_seq_len * head_dim);
    std::vector<float> sin_table(max_seq_len * head_dim);

    for (int pos = 0; pos < max_seq_len; pos++)
    {
        for (int i = 0; i < half_dim; i++)
        {
            float angle = pos * inv_freq[i];
            float c = std::cos(angle);
            float s = std::sin(angle);
            cos_table[pos * head_dim + 2 * i] = c;
            cos_table[pos * head_dim + 2 * i + 1] = c;
            sin_table[pos * head_dim + 2 * i] = s;
            sin_table[pos * head_dim + 2 * i + 1] = s;
        }
    }

    musaMalloc(&d_cos_table, max_seq_len * head_dim * sizeof(float));
    musaMalloc(&d_sin_table, max_seq_len * head_dim * sizeof(float));
    musaMemcpy(d_cos_table, cos_table.data(),
               max_seq_len * head_dim * sizeof(float), musaMemcpyHostToDevice);
    musaMemcpy(d_sin_table, sin_table.data(),
               max_seq_len * head_dim * sizeof(float), musaMemcpyHostToDevice);
}

void free_rope_frequencies(void)
{
    if (d_inv_freq)
    {
        musaFree(d_inv_freq);
        d_inv_freq = nullptr;
    }
    if (d_cos_table)
    {
        musaFree(d_cos_table);
        d_cos_table = nullptr;
    }
    if (d_sin_table)
    {
        musaFree(d_sin_table);
        d_sin_table = nullptr;
    }
}

__global__ void ropeKernel_llama3(__mt_bfloat16 *input, int num_tokens, int proj_dim,
                                  int head_dim, const float *cos_table, const float *sin_table)
{
    int token_idx = blockIdx.x;
    int tid = threadIdx.x;
    int half_proj = proj_dim / 2;
    int half_dim = head_dim / 2;

    if (tid >= half_proj)
        return;

    int head_idx = tid / half_dim;
    int pair_idx = tid % half_dim;

    int base = token_idx * proj_dim + head_idx * head_dim;
    int idx1 = base + pair_idx;
    int idx2 = base + pair_idx + half_dim;

    float x1 = (float)input[idx1];
    float x2 = (float)input[idx2];

    int table_idx = token_idx * head_dim + pair_idx * 2;
    float c = cos_table[table_idx];
    float s = sin_table[table_idx];

    input[idx1] = (__mt_bfloat16)(x1 * c - x2 * s);
    input[idx2] = (__mt_bfloat16)(x1 * s + x2 * c);
}

void rope(__mt_bfloat16 *input, int num_tokens, int proj_dim)
{
    int num_threads = proj_dim / 2;
    if (num_threads > 1024)
    {
        std::cout << "Can't launch more than 1024 threads per block, RoPE kernel not launched";
        return;
    }

    ropeKernel_llama3<<<num_tokens, num_threads, 0, g_compute_stream>>>(
        input, num_tokens, proj_dim, HEAD_DIM, d_cos_table, d_sin_table);

#ifdef DEBUG
    musaError_t error = musaGetLastError();
    if (error != musaSuccess)
    {
        std::cout << "CUDA error: " << musaGetErrorString(error)
                  << " (code: " << error << ")" << std::endl;
    }
#endif
}

__global__ void causalMaskKernel(__mt_bfloat16 *input, int num_tokens)
{
    if (threadIdx.x + blockIdx.x * blockDim.x >= num_tokens * num_tokens * NUM_Q_HEADS)
    {
        return;
    }

    int column = threadIdx.x;
    int row = blockIdx.x % num_tokens;
    if (column > row)
    {
        input[blockIdx.x * num_tokens + threadIdx.x] = -HUGE_VALF;
    }
}

void causalMask(__mt_bfloat16 *input, int num_tokens)
{
    if (num_tokens > 1024)
    {
        std::cout << "Can't launch more than 1024 threads per block, Causal mask kernel not launched";
        return;
    }

    causalMaskKernel<<<num_tokens * NUM_Q_HEADS, num_tokens, 0, g_compute_stream>>>(input, num_tokens);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

__global__ void softmaxKernel(__mt_bfloat16 *input, int num_tokens)
{
    __shared__ float m[1024]; // running max per tree node
    __shared__ float d[1024]; // running denominator (sum of exp) per tree node

    int workIndex = blockIdx.x * num_tokens + threadIdx.x;
    float token = (float)input[workIndex];

    // leaf: this thread owns a single element
    m[threadIdx.x] = token;
    // A masked score contributes no probability mass.
    d[threadIdx.x] = token == -HUGE_VALF ? 0.0f : 1.0f;
    __syncthreads();

    // one reduction: running max AND running sum, before the same __syncthreads()
    for (int i = 1; i < num_tokens; i = i * 2)
    {
        if (threadIdx.x % (i * 2) == 0 && threadIdx.x + i < num_tokens)
        {
            float m_a = m[threadIdx.x];
            float d_a = d[threadIdx.x];
            float m_b = m[threadIdx.x + i];
            float d_b = d[threadIdx.x + i];

            float m_new = fmaxf(m_a, m_b);
            // Avoid -inf - (-inf) when either subtree is entirely masked.
            float d_new = (d_a > 0.0f ? d_a * expf(m_a - m_new) : 0.0f) +
                          (d_b > 0.0f ? d_b * expf(m_b - m_new) : 0.0f);

            m[threadIdx.x] = m_new;
            d[threadIdx.x] = d_new;
        }
        __syncthreads();
    }

    input[workIndex] = (__mt_bfloat16)((d[0] > 0.0f && token != -HUGE_VALF)
                                          ? expf(token - m[0]) / d[0]
                                          : 0.0f);
}

// input are masked attention scores (NUM_Q_HEADS, num_tok, num_tok)
void softmax(__mt_bfloat16 *input, int num_tokens)
{
    if (num_tokens > 1024)
    {
        std::cout << "Can't launch more than 1024 threads per block, Softmax kernel not launched";
        return;
    }

    softmaxKernel<<<num_tokens * NUM_Q_HEADS, num_tokens, 0, g_compute_stream>>>(input, num_tokens);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

__global__ void residualKernel(__mt_bfloat16 *input, __mt_bfloat16 *input_embeds)
{
    int workIndex = threadIdx.x + blockIdx.x * 2048;
    input[workIndex] = input[workIndex] + input_embeds[workIndex];
    input[workIndex + 1024] = input[workIndex + 1024] + input_embeds[workIndex + 1024];
}

// (num_tok, 2048) + (num_tok, 2048) -> (num_tok, 2048)
void residualAdd(__mt_bfloat16 *input, __mt_bfloat16 *input_embeds, int num_tokens)
{
    residualKernel<<<num_tokens, 1024, 0, g_compute_stream>>>(input, input_embeds);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

__global__ void siluKernel(__mt_bfloat16 *a, __mt_bfloat16 *b)
{
    int workIndex = threadIdx.x + blockIdx.x * 8192;
    for (int i = 0; i < 8192; i += 1024)
    {
        a[workIndex + i] = (__mt_bfloat16)((float)a[workIndex + i] * (1 / (1 + expf(-(float)a[workIndex + i]))) * (float)b[workIndex + i]);
    }
}

// in-place, overwriting a
void silu(__mt_bfloat16 *a, __mt_bfloat16 *b, int num_tokens)
{
    siluKernel<<<num_tokens, 1024, 0, g_compute_stream>>>(a, b);
}

// decode
__global__ void embeddingGatherKernelDecode(int *gpu_last_tokens, int num_tokens, __mt_bfloat16 *output, __mt_bfloat16 *embed_tokens)
{
    int input_token = gpu_last_tokens[blockIdx.x];
    int workIndex = blockIdx.x * 2048 + threadIdx.x;
    if (workIndex < num_tokens * 2048)
    {
        output[workIndex] = embed_tokens[input_token * 2048 + threadIdx.x];
        output[workIndex + 1024] = embed_tokens[input_token * 2048 + threadIdx.x + 1024];
    }
}

void embeddingGatherDecode(int *gpu_last_tokens, int num_tokens, __mt_bfloat16 *output, __mt_bfloat16 *embed_tokens)
{
    // even though embedding is 2048, I can only dispatch 1024 because it's max threads per block on my gpu
    embeddingGatherKernelDecode<<<num_tokens, 1024, 0, g_compute_stream>>>(gpu_last_tokens, num_tokens, output, embed_tokens);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

__global__ void ropeKernelDecode(__mt_bfloat16 *q_proj, __mt_bfloat16 *k_proj, const int *gpu_seq_lens,
                                 const float *cos_table, const float *sin_table)
{
    const int is_k = blockIdx.x;
    const int active_slot = blockIdx.y;
    __mt_bfloat16 *input = is_k ? (k_proj + active_slot * KV_DIM)
                                : (q_proj + active_slot * EMBEDDING_LENGTH);
    const int proj_dim = is_k ? KV_DIM : EMBEDDING_LENGTH;
    const int position_in_sequence = gpu_seq_lens[active_slot] - 1;
    if (threadIdx.x < proj_dim / 2)
    {
        int half_dim = HEAD_DIM / 2;
        int head_idx = threadIdx.x / half_dim;
        int pair_idx = threadIdx.x % half_dim;
        int idx1 = head_idx * HEAD_DIM + pair_idx;
        int idx2 = idx1 + half_dim;
        int table_idx = position_in_sequence * HEAD_DIM + 2 * pair_idx;
        float c = cos_table[table_idx];
        float s = sin_table[table_idx];
        __mt_bfloat16 prev_2i = input[idx1];
        __mt_bfloat16 prev_2i_1 = input[idx2];
        input[idx1] = (__mt_bfloat16)((float)prev_2i * c - (float)prev_2i_1 * s);
        input[idx2] = (__mt_bfloat16)((float)prev_2i * s + (float)prev_2i_1 * c);
    }
}

// 每个活跃槽的 Q/K 分别由两个 block 处理，位置从设备端 seq_lens 读取。
void ropeDecode(__mt_bfloat16 *q_proj, __mt_bfloat16 *k_proj, const int *gpu_seq_lens, int num_active_slots)
{
    static_assert(EMBEDDING_LENGTH / 2 <= 1024 && KV_DIM / 2 <= 1024,
                  "RoPE projection exceeds 1024 pairs");
    ropeKernelDecode<<<dim3(2, num_active_slots), 1024, 0, g_compute_stream>>>(
        q_proj, k_proj, gpu_seq_lens, d_cos_table, d_sin_table);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

constexpr int KV_SCATTER_BYTES = KV_DIM * sizeof(__mt_bfloat16);
constexpr int KV_SCATTER_THREADS = KV_SCATTER_BYTES / sizeof(uint4);
static_assert(KV_SCATTER_BYTES % sizeof(uint4) == 0 && KV_SCATTER_THREADS <= 1024,
              "KV scatter layout must be copyable with 16-byte vectors");

__global__ void kvScatterPrefillKernel(__mt_bfloat16 *kv_cache, const __mt_bfloat16 *k_proj, const __mt_bfloat16 *v_proj,
                                       const int *block_table_gpu, int slot, int layer, int num_tokens)
{
    const int token_idx = blockIdx.x;
    const int is_v = blockIdx.y;
    if (token_idx >= num_tokens)
        return;
    const int logical_block = token_idx / BLOCK_SIZE;
    const int token_in_block = token_idx % BLOCK_SIZE;
    const int physical_block = block_table_gpu[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + logical_block];
    char *block_base = reinterpret_cast<char *>(kv_cache) +
                       static_cast<size_t>(physical_block) * BLOCK_BYTES + (is_v ? V_OFFSET : 0);
    uint4 *dst = reinterpret_cast<uint4 *>(block_base + static_cast<size_t>(token_in_block) * KV_SCATTER_BYTES);
    const uint4 *src = reinterpret_cast<const uint4 *>(
        (is_v ? v_proj : k_proj) + static_cast<size_t>(token_idx) * KV_DIM);
    dst[threadIdx.x] = src[threadIdx.x];
}

__global__ void kvScatterDecodeKernel(__mt_bfloat16 *kv_cache, const __mt_bfloat16 *k_proj, const __mt_bfloat16 *v_proj,
                                      const int *block_table_gpu, const int *gpu_active_slots, const int *gpu_seq_lens, int layer)
{
    const int active_slot_idx = blockIdx.x;
    const int is_v = blockIdx.y;
    const int slot = gpu_active_slots[active_slot_idx];
    const int position = gpu_seq_lens[active_slot_idx] - 1;
    const int logical_block = position / BLOCK_SIZE;
    const int token_in_block = position % BLOCK_SIZE;
    const int physical_block = block_table_gpu[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + logical_block];
    char *block_base = reinterpret_cast<char *>(kv_cache) +
                       static_cast<size_t>(physical_block) * BLOCK_BYTES + (is_v ? V_OFFSET : 0);
    uint4 *dst = reinterpret_cast<uint4 *>(block_base + static_cast<size_t>(token_in_block) * KV_SCATTER_BYTES);
    const uint4 *src = reinterpret_cast<const uint4 *>(
        (is_v ? v_proj : k_proj) + static_cast<size_t>(active_slot_idx) * KV_DIM);
    dst[threadIdx.x] = src[threadIdx.x];
}

void kvScatterPrefill(__mt_bfloat16 *kv_cache, const __mt_bfloat16 *k_proj, const __mt_bfloat16 *v_proj,
                      const int *block_table_gpu, int slot, int layer, int num_tokens)
{
    kvScatterPrefillKernel<<<dim3(num_tokens, 2), KV_SCATTER_THREADS, 0, g_compute_stream>>>(
        kv_cache, k_proj, v_proj, block_table_gpu, slot, layer, num_tokens);
}

void kvScatterDecode(__mt_bfloat16 *kv_cache, const __mt_bfloat16 *k_proj, const __mt_bfloat16 *v_proj,
                     const int *block_table_gpu, const int *gpu_active_slots, const int *gpu_seq_lens, int layer, int num_active_slots)
{
    kvScatterDecodeKernel<<<dim3(num_active_slots, 2), KV_SCATTER_THREADS, 0, g_compute_stream>>>(
        kv_cache, k_proj, v_proj, block_table_gpu, gpu_active_slots, gpu_seq_lens, layer);
}

// seq_len increases by 1 with every new token
__global__ void softmaxKernelDecode(__mt_bfloat16 *input, int seq_len)
{
    __shared__ float m[1024];
    __shared__ float d[1024];

    int workIndex = blockIdx.x * MAX_SEQ_LEN + threadIdx.x;
    float token = (float)input[workIndex];

    m[threadIdx.x] = token;
    d[threadIdx.x] = token == -HUGE_VALF ? 0.0f : 1.0f;
    __syncthreads();

    for (int i = 1; i < seq_len; i = i * 2)
    {
        if (threadIdx.x % (i * 2) == 0 && threadIdx.x + i < seq_len)
        {
            float m_a = m[threadIdx.x];
            float d_a = d[threadIdx.x];
            float m_b = m[threadIdx.x + i];
            float d_b = d[threadIdx.x + i];

            float m_new = fmaxf(m_a, m_b);
            float d_new = (d_a > 0.0f ? d_a * expf(m_a - m_new) : 0.0f) +
                          (d_b > 0.0f ? d_b * expf(m_b - m_new) : 0.0f);

            m[threadIdx.x] = m_new;
            d[threadIdx.x] = d_new;
        }
        __syncthreads();
    }

    input[workIndex] = (__mt_bfloat16)((d[0] > 0.0f && token != -HUGE_VALF)
                                          ? expf(token - m[0]) / d[0]
                                          : 0.0f);
}

// input are masked attention scores (NUM_Q_HEADS, seq_len)
void softmaxDecode(__mt_bfloat16 *input, int seq_len)
{
    if (seq_len > 1024)
    {
        std::cout << "Can't launch more than 1024 threads per block, Softmax kernel not launched";
        return;
    }

    softmaxKernelDecode<<<NUM_Q_HEADS, seq_len, 0, g_compute_stream>>>(input, seq_len);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "CUDA last error: " << musaGetLastError() << std::endl;
    }
#endif
}

// 每个 KV 分段由一个 block 的四个 warp 协作处理，仅写入局部状态。
__global__ void pagedAttentionKernel(int layer, __mt_bfloat16 *output, __mt_bfloat16 *q_proj, __mt_bfloat16 *kv_cache, int *block_table_gpu, int *gpu_seq_lens, int *gpu_active_slots, float *partials)
{
    static_assert(HEAD_DIM == 64, "pagedAttentionKernel requires HEAD_DIM == 64");
    constexpr int NUM_WARPS = 4;
    __shared__ float partial_max[NUM_WARPS];
    __shared__ float partial_d[NUM_WARPS];
    __shared__ float partial_acc[NUM_WARPS][HEAD_DIM];
    int active_slot = blockIdx.x;
    int slot = gpu_active_slots[active_slot];
    int q_head_id = blockIdx.y;
    int thread_id = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;
    int kv_head_idx = q_head_id / GQA_Q_TO_K_RATIO;
    int q_offset = active_slot * EMBEDDING_LENGTH + q_head_id * HEAD_DIM + thread_id;
    float q0 = (float)q_proj[q_offset];
    float q1 = (float)q_proj[q_offset + 32];
    int seq_len = gpu_seq_lens[active_slot];
    int num_blocks = (seq_len + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int blocks_per_split = (num_blocks + gridDim.z - 1) / gridDim.z;
    int first_block = blockIdx.z * blocks_per_split;
    int last_block = min(first_block + blocks_per_split, num_blocks);
    // 空分片整块退出，仍写入合并所需的中性状态，避免复用旧结果。
    const int partial_offset = ((active_slot * NUM_Q_HEADS + q_head_id) * ATTENTION_KV_SPLITS + blockIdx.z) * ATTENTION_PARTIAL_SIZE;
    if (first_block >= last_block)
    {
        if (threadIdx.x < ATTENTION_PARTIAL_SIZE)
            partials[partial_offset + threadIdx.x] = threadIdx.x == HEAD_DIM ? -INFINITY : 0.0f;
        return;
    }

    float current_max = -INFINITY;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float d = 0.0f;

    for (int logical_block_idx = first_block; logical_block_idx < last_block; ++logical_block_idx)
    {
        int physical_block = block_table_gpu[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + logical_block_idx];
        int tokens_in_block = min(seq_len - logical_block_idx * BLOCK_SIZE, BLOCK_SIZE);
        constexpr int TILE_TOKENS = 2;
        constexpr int TILE_STRIDE = NUM_WARPS * TILE_TOKENS;
        const __mt_bfloat16 *page_k = reinterpret_cast<const __mt_bfloat16 *>(reinterpret_cast<const char *>(kv_cache) + physical_block * BLOCK_BYTES) + kv_head_idx * HEAD_DIM + thread_id;
        const __mt_bfloat16 *page_v = page_k + V_OFFSET / sizeof(__mt_bfloat16);
        float k0[TILE_TOKENS], k1[TILE_TOKENS];
        float v0[TILE_TOKENS], v1[TILE_TOKENS];
        // 流水线预热：每个 warp 将首个 tile 的两个 token 装入寄存器。
#pragma unroll
        for (int i = 0; i < TILE_TOKENS; ++i)
        {
            int token = warp_id + i * NUM_WARPS;
            if (token < tokens_in_block)
            {
                int offset = token * KV_DIM;
                k0[i] = (float)page_k[offset];
                k1[i] = (float)page_k[offset + 32];
                v0[i] = (float)page_v[offset];
                v1[i] = (float)page_v[offset + 32];
            }
        }
        for (int tile = 0; tile + warp_id < tokens_in_block; tile += TILE_STRIDE)
        {
            float next_k0[TILE_TOKENS], next_k1[TILE_TOKENS];
            float next_v0[TILE_TOKENS], next_v1[TILE_TOKENS];
            // 独立的下一 tile 加载先于当前 tile 的归约和指数运算发出。
#pragma unroll
            for (int i = 0; i < TILE_TOKENS; ++i)
            {
                int token = tile + TILE_STRIDE + warp_id + i * NUM_WARPS;
                if (token < tokens_in_block)
                {
                    int offset = token * KV_DIM;
                    next_k0[i] = (float)page_k[offset];
                    next_k1[i] = (float)page_k[offset + 32];
                    next_v0[i] = (float)page_v[offset];
                    next_v1[i] = (float)page_v[offset + 32];
                }
            }
#pragma unroll
            for (int i = 0; i < TILE_TOKENS; ++i)
            {
                int token = tile + warp_id + i * NUM_WARPS;
                if (token < tokens_in_block)
                {
                    float qk = q0 * k0[i] + q1 * k1[i];
                    qk += __shfl_down_sync(WARP_FULL_MASK, qk, 16);
                    qk += __shfl_down_sync(WARP_FULL_MASK, qk, 8);
                    qk += __shfl_down_sync(WARP_FULL_MASK, qk, 4);
                    qk += __shfl_down_sync(WARP_FULL_MASK, qk, 2);
                    qk += __shfl_down_sync(WARP_FULL_MASK, qk, 1);
                    float dot_product = __shfl_sync(WARP_FULL_MASK, qk, 0) / SQRT_HEAD_DIM;
                    // 两个缩放因子中总有一个为 1，另一个由分数差决定。
                    const bool higher = dot_product > current_max;
                    const float scale = expf(-fabsf(dot_product - current_max));
                    const float correction_factor = higher ? scale : 1.0f;
                    const float exp_score = higher ? 1.0f : scale;
                    if (higher) current_max = dot_product;
                    d = d * correction_factor + exp_score;
                    acc0 = acc0 * correction_factor + exp_score * v0[i];
                    acc1 = acc1 * correction_factor + exp_score * v1[i];
                }
            }
#pragma unroll
            for (int i = 0; i < TILE_TOKENS; ++i)
            {
                // 仅转交已加载的数据，最后一轮不读取未初始化的预取槽位。
                if (tile + TILE_STRIDE + warp_id + i * NUM_WARPS < tokens_in_block)
                {
                    k0[i] = next_k0[i];
                    k1[i] = next_k1[i];
                    v0[i] = next_v0[i];
                    v1[i] = next_v1[i];
                }
            }
        }
    }
    partial_acc[warp_id][thread_id] = acc0;
    partial_acc[warp_id][thread_id + 32] = acc1;
    if (thread_id == 0)
    {
        partial_max[warp_id] = current_max;
        partial_d[warp_id] = d;
    }
    // 同一分段的四个 warp 完成后，合并为未归一化的 FP32 状态。
    __syncthreads();
    if (warp_id == 0)
    {
        float merged_max = -INFINITY;
        for (int w = 0; w < NUM_WARPS; ++w)
        {
            merged_max = fmaxf(merged_max, partial_max[w]);
        }
        float merged_d = 0.0f;
        float merged_acc0 = 0.0f;
        float merged_acc1 = 0.0f;
        for (int w = 0; w < NUM_WARPS; ++w)
        {
            // 空分段不参与合并，避免对无有效 token 的状态做缩放。
            if (partial_d[w] > 0.0f)
            {
                float scale = expf(partial_max[w] - merged_max);
                merged_d += scale * partial_d[w];
                merged_acc0 += scale * partial_acc[w][thread_id];
                merged_acc1 += scale * partial_acc[w][thread_id + 32];
            }
        }
        // 单分片时同一头的 Q 已全部读完，可以直接原地写回。
        if (gridDim.z == 1)
        {
            output[q_offset] = merged_acc0 / merged_d;
            output[q_offset + 32] = merged_acc1 / merged_d;
            return;
        }
        partials[partial_offset + thread_id] = merged_acc0;
        partials[partial_offset + thread_id + 32] = merged_acc1;
        if (thread_id == 0)
        {
            partials[partial_offset + HEAD_DIM] = merged_max;
            partials[partial_offset + HEAD_DIM + 1] = merged_d;
        }
    }
}

// 同一 stream 中在所有分段完成后执行，此时才允许覆盖 Q 所在的输出缓冲区。
__global__ void pagedAttentionReduceKernel(const float *partials, __mt_bfloat16 *output)
{
    int lane = threadIdx.x;
    int head = blockIdx.x * NUM_Q_HEADS + blockIdx.y;
    int base = head * ATTENTION_KV_SPLITS * ATTENTION_PARTIAL_SIZE;
    float merged_max = -INFINITY;
    for (int split = 0; split < ATTENTION_KV_SPLITS; ++split)
    {
        merged_max = fmaxf(merged_max, partials[base + split * ATTENTION_PARTIAL_SIZE + HEAD_DIM]);
    }
    float merged_d = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int split = 0; split < ATTENTION_KV_SPLITS; ++split)
    {
        int offset = base + split * ATTENTION_PARTIAL_SIZE;
        float d = partials[offset + HEAD_DIM + 1];
        // 空分段的最大值为负无穷、分母为零，不参与缩放。
        if (d > 0.0f)
        {
            float scale = expf(partials[offset + HEAD_DIM] - merged_max);
            merged_d += scale * d;
            acc0 += scale * partials[offset + lane];
            acc1 += scale * partials[offset + lane + 32];
        }
    }
    output[head * HEAD_DIM + lane] = acc0 / merged_d;
    output[head * HEAD_DIM + lane + 32] = acc1 / merged_d;
}

void pagedAttention(int layer, int num_active_slots, __mt_bfloat16 *q_proj, __mt_bfloat16 *kv_cache, int *block_table_gpu, int *gpu_seq_lens, int *gpu_active_slots, __mt_bfloat16 *output, float *partials, int splits)
{
    static_assert(ATTENTION_PARTIAL_SIZE == HEAD_DIM + 2, "Attention partial layout mismatch");
    pagedAttentionKernel<<<dim3(num_active_slots, NUM_Q_HEADS, splits), 128, 0, g_compute_stream>>>(layer, output, q_proj, kv_cache, block_table_gpu, gpu_seq_lens, gpu_active_slots, partials);
    if (splits == 1) return;
    pagedAttentionReduceKernel<<<dim3(num_active_slots, NUM_Q_HEADS), 32, 0, g_compute_stream>>>(partials, output);
}

__global__ void residualAddRmsNormKernel(__mt_bfloat16 *hidden_state, const __mt_bfloat16 *residual, __mt_bfloat16 *output, const __mt_bfloat16 *norm_weights)
{
    constexpr int threads = RMS_THREADS;
    constexpr int count = EMBEDDING_LENGTH / threads;

    __shared__ float sums[threads / 32];

    const int t = threadIdx.x;
    const int idx = blockIdx.x * EMBEDDING_LENGTH + t;

    float values[count];
    float sum = 0.0f;

#pragma unroll
    for (int i = 0; i < count; ++i)
    {
        const int offset = idx + i * threads;
        __mt_bfloat16 added = hidden_state[offset] + residual[offset];

        hidden_state[offset] = added;
        values[i] = (float)added;
        sum += values[i] * values[i];
    }

#pragma unroll
    for (int step = 1; step < 32; step *= 2)
        sum += __shfl_down_sync(WARP_FULL_MASK, sum, step);

    if (t % 32 == 0)
        sums[t / 32] = sum;

    __syncthreads();

    if (t < 32)
    {
        sum = t < threads / 32 ? sums[t] : 0.0f;

#pragma unroll
        for (int step = 1; step < threads / 32; step *= 2)
            sum += __shfl_down_sync(WARP_FULL_MASK, sum, step);

        if (t == 0)
            sums[0] = rsqrtf(sum / 2048.0f + 1.0e-5f);
    }

    __syncthreads();

#pragma unroll
    for (int i = 0; i < count; ++i)
    {
        output[idx + i * threads] = (__mt_bfloat16)(
            (values[i] * sums[0]) *
            (float)norm_weights[t + i * threads]);
    }
}

void residualAddRmsNorm(__mt_bfloat16 *hidden_state, const __mt_bfloat16 *residual, __mt_bfloat16 *output, const __mt_bfloat16 *norm_weights, int num_tokens)
{
    if (num_tokens <= 0)
        return;

    residualAddRmsNormKernel<<<num_tokens, RMS_THREADS, 0, g_compute_stream>>>(hidden_state, residual, output, norm_weights);

#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "MUSA kernel launch error: " << error << std::endl;
    }
#endif
}

__global__ void causalMaskSoftmaxKernel(__mt_bfloat16 *input, int num_tokens)
{
    __shared__ float m[1024];
    __shared__ float d[1024];

    const int column = threadIdx.x;
    const int row = blockIdx.x % num_tokens;
    const int workIndex = blockIdx.x * num_tokens + column;
    float token = -HUGE_VALF;
    if (column <= row)
        token = (float)input[workIndex];

    m[column] = token;
    d[column] = token == -HUGE_VALF ? 0.0f : 1.0f;
    __syncthreads();

    for (int i = 1; i < num_tokens; i *= 2)
    {
        if (column % (i * 2) == 0 && column + i < num_tokens)
        {
            float m_a = m[column];
            float d_a = d[column];
            float m_b = m[column + i];
            float d_b = d[column + i];
            float m_new = fmaxf(m_a, m_b);
            float d_new = (d_a > 0.0f ? d_a * expf(m_a - m_new) : 0.0f) +
                          (d_b > 0.0f ? d_b * expf(m_b - m_new) : 0.0f);

            m[column] = m_new;
            d[column] = d_new;
        }
        __syncthreads();
    }

    input[workIndex] = (__mt_bfloat16)((d[0] > 0.0f && token != -HUGE_VALF)
                                          ? expf(token - m[0]) / d[0]
                                          : 0.0f);
}

void causalMaskSoftmax(__mt_bfloat16 *input, int num_tokens)
{
    if (num_tokens <= 0)
        return;
    if (num_tokens > 1024)
    {
        std::cout << "Can't launch more than 1024 threads per block, Causal mask softmax kernel not launched";
        return;
    }

    causalMaskSoftmaxKernel<<<num_tokens * NUM_Q_HEADS, num_tokens, 0, g_compute_stream>>>>(input, num_tokens);
#ifdef DEBUG
    musaError error = musaGetLastError();
    if (error != musaError::musaSuccess)
    {
        std::cout << "MUSA kernel launch error: " << error << std::endl;
    }
#endif
}