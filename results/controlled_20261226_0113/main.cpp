#include <chrono>
#include <cassert>
#include <musa_profiler_api.h>
#include <iostream>
#include <numeric>
#include <fstream>
#include "musa_compat.h"
#include <queue>
#include <algorithm>
#define JSON_USE_IMPLICIT_CONVERSIONS 0
#include "json.hpp"
#include "kernels.muh"

using json = nlohmann::json;

constexpr int MAX_NEW_TOKENS_GENERATED = 20; // TODO: parameterize it with program arguments
constexpr int B_TO_MB = 1024 * 1024;
constexpr int B_TO_GB = 1024 * 1024 * 1024;
constexpr int N_LAYERS = 24; // 固定适配 SmolLM2-1.7B
constexpr int EMBEDDING_LENGTH = 2048;
constexpr int HIDDEN_DIM = 8192;
constexpr int KV_DIM = 2048;
constexpr int HEAD_DIM = 64;
constexpr int NUM_Q_HEADS = 32;
constexpr int NUM_K_HEADS = 32;
constexpr int NUM_V_HEADS = 32;
constexpr int GQA_Q_TO_K_RATIO = 1;
constexpr int GQA_ATTN_SCORES_TO_V_RATIO = 1;
constexpr int VOCAB_SIZE = 49152;
constexpr int MAX_SEQ_LEN = 2048;            // TODO: make it tunable
constexpr int BATCH_SIZE = 2;                // TODO: not even close to being good, it's just here to have batching
constexpr int MAX_PROMPT_LEN = 512;          // TODO: arbitrary, tunable
constexpr int MAX_BUFFER_SIZE = std::max(MAX_PROMPT_LEN, BATCH_SIZE);
constexpr int BLOCK_SIZE = 16; // TODO: tunable as well, defined the size of a single page in pagedattn
constexpr int V_OFFSET = BLOCK_SIZE * KV_DIM * sizeof(__mt_bfloat16);
constexpr int BLOCK_BYTES = V_OFFSET * 2;                         // * 2 because K and V
constexpr size_t KV_CACHE_SIZE_BYTES = 2ULL * 1024 * 1024 * 1024; // TODO: 2GB
constexpr int MAX_BLOCKS_PER_SEQ = MAX_SEQ_LEN / BLOCK_SIZE;      // 2048 / 16 = 128
constexpr int NUM_BLOCKS = KV_CACHE_SIZE_BYTES / BLOCK_BYTES;     // 2*1024*1024*1024/(16*512*2*2) = 65536
constexpr int MAX_SEQUENCES = BATCH_SIZE;

int checkGPUStatus()
{
    int device_count = 0;
    musaGetDeviceCount(&device_count);
    if (device_count == 0)
    {
        std::cerr << "No CUDA devices found\n";
        return 1;
    }

    musaDeviceProp prop;
    musaGetDeviceProperties(&prop, 0);
    std::cout << "Device: " << prop.name << "\n";
    std::cout << "Compute capability: " << prop.major << "." << prop.minor << "\n";
    std::cout << "Global memory: " << prop.totalGlobalMem / B_TO_MB << " MB\n";
    std::cout << "SM count: " << prop.multiProcessorCount << "\n";
    std::cout << "Max threads per block: " << prop.maxThreadsPerBlock << std::endl;
    size_t free_mem;
    size_t total_mem;
    musaMemGetInfo(&free_mem, &total_mem);
    std::cout << "Free memory: " << free_mem / B_TO_GB << "GB, total memory: " << total_mem / B_TO_GB << "GB\n";
    return 0;
}

struct Weights
{
    __mt_bfloat16 *embed_tokens;
    __mt_bfloat16 *input_layernorm[N_LAYERS];
    __mt_bfloat16 *mlp_gate_proj[N_LAYERS];
    __mt_bfloat16 *mlp_up_proj[N_LAYERS];
    __mt_bfloat16 *mlp_down_proj[N_LAYERS];
    __mt_bfloat16 *post_attn_layernorms[N_LAYERS];
    __mt_bfloat16 *w_k[N_LAYERS];
    __mt_bfloat16 *w_o[N_LAYERS];
    __mt_bfloat16 *w_q[N_LAYERS];
    __mt_bfloat16 *w_v[N_LAYERS];
    __mt_bfloat16 *norm;
};

int loadWeights(Weights &weights, const std::string &model_dir)
{
    if (checkGPUStatus() != 0)
    {
        return 1;
    }

    // READ SAFETENSORS
    std::ifstream safetensors_file(model_dir + "/model.safetensors", std::ios_base::binary);
    if (!safetensors_file.is_open())
    {
        std::cout << "Can't open model.safetensors file\n";
        safetensors_file.close();
        return 1;
    }

    // READ SAFETENSORS HEADER SIZE
    uint64_t header_size;
    safetensors_file.read(reinterpret_cast<char *>(&header_size), 8);
    // READ SAFETENSORS HEADER
    std::string header;
    header.resize(header_size);
    safetensors_file.read(header.data(), header_size);
    // READ OFFSETS OF EVERY LAYER (TENSOR) TO KNOW WHERE EVERY LAYER STARTS AND ENDS IN THE MEMORY
    std::unordered_map<std::string, uint64_t> offsets;
    json header_json = json::parse(header);
    uint64_t max_offset = 0;
    for (auto &[key, value] : header_json.items())
    {
        if (key == "__metadata__")
        {
            continue;
        }
        uint64_t offset_end = value["data_offsets"].at(1).get<uint64_t>();
        if (offset_end > max_offset)
        {
            max_offset = offset_end;
        }
        offsets[key] = value["data_offsets"].at(0).get<uint64_t>();
    }

    void *model_weights;
    musaMalloc(&model_weights, max_offset); // max_offset tells where the model weights end in the memory

    std::vector<char> model_weights_cpu;
    model_weights_cpu.resize(max_offset);
    safetensors_file.read(model_weights_cpu.data(), max_offset);

    musaMemcpy(model_weights, model_weights_cpu.data(), max_offset, musaMemcpyHostToDevice);
    safetensors_file.close();
    // BASICALLY A HELPER STRUCT TO HAVE AN EASY ACCESS TO ANY MODEL WEIGHTS ON GPU
    // TODO: right now I know the model structure since it's always llama 3.2 1B-Instruct, but maybe it would be convenient
    //       to store dimensions somewhere for even easier access?
    weights.embed_tokens = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.embed_tokens.weight"));
    weights.norm = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.norm.weight"));
    for (int i = 0; i < N_LAYERS; ++i)
    {
        weights.input_layernorm[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".input_layernorm.weight"));
        weights.mlp_down_proj[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.down_proj.weight"));
        weights.mlp_gate_proj[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.gate_proj.weight"));
        weights.mlp_up_proj[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".mlp.up_proj.weight"));
        weights.post_attn_layernorms[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".post_attention_layernorm.weight"));
        weights.w_k[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.k_proj.weight"));
        weights.w_o[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.o_proj.weight"));
        weights.w_q[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.q_proj.weight"));
        weights.w_v[i] = (__mt_bfloat16 *)((char *)model_weights + offsets.at("model.layers." + std::to_string(i) + ".self_attn.v_proj.weight"));
    }
    return 0;
}

// TODO: clean up this mess lol XD (I mean, the arguments list is so long, but maybe that's unavoidable, I don't know yet)
void prefill(std::vector<int> &prompt, std::queue<std::vector<int>> &queue, int &prompt_len, std::vector<bool> &is_slot_free, int slot, int *gpu_input_tokens, mt_bfloat16 *input_embeddings, Weights &weights, mt_bfloat16 *hidden_state, mt_bfloat16 *rms_norms, mt_bfloat16 *&q_proj, mt_bfloat16 *buf_2048_1, mublasHandle_t cublas_handle, float &q_proj_alpha, float &q_proj_beta, float &k_proj_alpha, float &k_proj_beta, float &v_proj_alpha, float &v_proj_beta, mt_bfloat16 *prefill_attn_scores, float &attn_alpha, float &attn_beta, mt_bfloat16 *&attn_scores_v, float &attn_scores_v_alpha, float &attn_scores_v_beta, mt_bfloat16 *&o_proj, mt_bfloat16 *buf_2048_2, float &o_proj_alpha, float &o_proj_beta, float &gate_alpha, float &gate_beta, mt_bfloat16 *gate, float &up_alpha, float &up_beta, mt_bfloat16 *up, mt_bfloat16 *&down, float &down_alpha, float &down_beta, float &embed_alpha, float &embed_beta, mt_bfloat16 *embed_proj, std::vector<mt_bfloat16> &embed_proj_cpu, std::vector<std::vector<int>> &generated_tokens, std::vector<int> &last_generated_tokens, std::vector<int> &current_prompt_len, __mt_bfloat16 *k_proj_temp_buf, __mt_bfloat16 *v_proj_temp_buf, std::vector<int> &block_table, int *block_table_gpu, std::vector<int> &free_blocks, __mt_bfloat16 *kv_cache)
{
    prompt = queue.front();
    prompt_len = prompt.size();
    queue.pop();
    is_slot_free[slot] = false;

    musaMemcpy(gpu_input_tokens, prompt.data(), prompt_len * sizeof(int), musaMemcpyHostToDevice);
    embeddingGather(gpu_input_tokens, input_embeddings, weights.embed_tokens, prompt_len);

    musaMemcpy(hidden_state,
               input_embeddings,
               prompt_len * EMBEDDING_LENGTH * sizeof(__mt_bfloat16),
               musaMemcpyDeviceToDevice);
    // 指针数组在各层间复用；各头共享只读 V，输出区域互不重叠。
    const size_t ptr_bytes = NUM_Q_HEADS * sizeof(void *);
    const void *v_ptrs[NUM_Q_HEADS];
    const void *p_ptrs[NUM_Q_HEADS];
    void *o_ptrs[NUM_Q_HEADS];
    const void **v_ptrs_gpu;
    const void **p_ptrs_gpu;
    void **o_ptrs_gpu;
    musaMalloc(&v_ptrs_gpu, ptr_bytes);
    musaMalloc(&p_ptrs_gpu, ptr_bytes);
    musaMalloc(&o_ptrs_gpu, ptr_bytes);
    for (int i = 0; i < NUM_Q_HEADS; ++i)
    {
        const int v_head_idx = i / GQA_ATTN_SCORES_TO_V_RATIO;
        v_ptrs[i] = v_proj_temp_buf + v_head_idx * HEAD_DIM;
        p_ptrs[i] = prefill_attn_scores + static_cast<size_t>(i) * prompt_len * prompt_len;
        o_ptrs[i] = buf_2048_1 + i * HEAD_DIM;
    }
    musaMemcpy(v_ptrs_gpu, v_ptrs, ptr_bytes, musaMemcpyHostToDevice);
    musaMemcpy(p_ptrs_gpu, p_ptrs, ptr_bytes, musaMemcpyHostToDevice);
    musaMemcpy(o_ptrs_gpu, o_ptrs, ptr_bytes, musaMemcpyHostToDevice);

    for (int layer = 0; layer < N_LAYERS; ++layer)
    {
        rmsNorm(hidden_state, rms_norms, weights.input_layernorm[layer], prompt_len);

        // Q = inputs * wq^T; my matrices are row-major, cublas expects column-major
        // it perceives my matrices as transposed
        // there's a trick where C = A * B == C^T = B^T * A^T
        // so in my scenario cublas sees now: Q = inputs^T * wq^T^T = inputs ^T * wq
        // so I need to do: Q^T = wq ^T * inputs
        // the beauty is that we don't need to transpose Q^T back to Q
        // because cublas sees the output as column-major
        // so it's in fact transposed
        // final dim (num_tok, EMBEDDING_LENGTH)
        q_proj = buf_2048_1;
        mublasStatus_t q_proj_status = mublasGemmEx(cublas_handle,
                                                    MUBLAS_OP_T,
                                                    MUBLAS_OP_N,
                                                    EMBEDDING_LENGTH,
                                                    prompt_len,
                                                    EMBEDDING_LENGTH,
                                                    &q_proj_alpha,
                                                    weights.w_q[layer],
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    rms_norms,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    &q_proj_beta,
                                                    q_proj,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    MUBLAS_COMPUTE_32F,
                                                    MUBLAS_GEMM_DEFAULT);

        // input = (num_tokens, EMBEDDING_LENGTH), weights = (KV_DIM, EMBEDDING_LENGTH)
        // after trick: (KV_DIM, EMBEDDING_LENGTH) * (EMBEDDING_LENGTH, num_tokens) -> (KV_DIM, num_tokens), which really is (num_tok, KV_DIM)
        // lda: EMBEDDING_LENGTH, ldb: EMBEDDING_LENGTH, ldc: KV_DIM
        mublasStatus_t k_proj_status = mublasGemmEx(cublas_handle,
                                                    MUBLAS_OP_T,
                                                    MUBLAS_OP_N,
                                                    KV_DIM,
                                                    prompt_len,
                                                    EMBEDDING_LENGTH,
                                                    &k_proj_alpha,
                                                    weights.w_k[layer],
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    rms_norms,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    &k_proj_beta,
                                                    k_proj_temp_buf,
                                                    MUSA_R_16BF,
                                                    KV_DIM,
                                                    MUBLAS_COMPUTE_32F,
                                                    MUBLAS_GEMM_DEFAULT);

        // same as K projection
        mublasStatus_t v_proj_status = mublasGemmEx(cublas_handle,
                                                    MUBLAS_OP_T,
                                                    MUBLAS_OP_N,
                                                    KV_DIM,
                                                    prompt_len,
                                                    EMBEDDING_LENGTH,
                                                    &v_proj_alpha,
                                                    weights.w_v[layer],
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    rms_norms,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    &v_proj_beta,
                                                    v_proj_temp_buf,
                                                    MUSA_R_16BF,
                                                    KV_DIM,
                                                    MUBLAS_COMPUTE_32F,
                                                    MUBLAS_GEMM_DEFAULT);

        // RoPE now

        rope(q_proj, prompt_len, EMBEDDING_LENGTH);
        rope(k_proj_temp_buf, prompt_len, KV_DIM);

        // PagedAttention - scatter K and V into blocks
        // slot - index within batch
        // layer - index of layer
        // ceil(prompt_len/BLOCK_SIZE) = number of blocks needed to allocate in block table
        for (int token_idx = 0; token_idx < prompt_len; token_idx += BLOCK_SIZE)
        {
            int num_tokens_to_copy = prompt_len - token_idx;
            if (num_tokens_to_copy > BLOCK_SIZE)
            {
                num_tokens_to_copy = BLOCK_SIZE;
            }
            // read index of physical block from logical block_table
            // if -1, then need to allocate the new block
            // pop from free_blocks
            // write its value to block_table on the same position we read from
            // compute address of this block table in kv_cache
            // write tokens to it
            int block_idx = token_idx / BLOCK_SIZE;
            int block = block_table[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + block_idx];
            if (block == -1)
            {
                int physical_block_idx = free_blocks.back();
                free_blocks.pop_back();
                block = physical_block_idx;
                block_table[slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + block_idx] = block;
            }
            else
            {
                assert(false && "block must be -1 during prefill - what happened?");
                // probably in prefill this doesn't make a lot of sense? but will matter in decode
            }

            // store K
            __mt_bfloat16 *k_cache_ptr = (__mt_bfloat16 *)((char *)kv_cache + block * BLOCK_BYTES);
            __mt_bfloat16 *k_proj_ptr = k_proj_temp_buf + token_idx * KV_DIM;
            musaMemcpy(k_cache_ptr, k_proj_ptr, num_tokens_to_copy * KV_DIM * sizeof(__mt_bfloat16), musaMemcpyDeviceToDevice);

            // store V
            __mt_bfloat16 *v_cache_ptr = (__mt_bfloat16 *)((char *)kv_cache + block * BLOCK_BYTES + V_OFFSET);
            __mt_bfloat16 *v_proj_ptr = v_proj_temp_buf + token_idx * KV_DIM;
            musaMemcpy(v_cache_ptr, v_proj_ptr, num_tokens_to_copy * KV_DIM * sizeof(__mt_bfloat16), musaMemcpyDeviceToDevice);
        }

        // attention scores
        // per head, 64 elements each
        // so total 32 heads
        // Q (num_tok, 2048)
        // K (num_tok, 512)
        // GQA grouping reuses 1 K head per 4 consecutive Q heads
        // Q_head (num_tok, 64)
        // K_head (num_tok, 64)
        // attn_score_head = Q_head * K_head^T / sqrt(64)
        // so: head output dims (num_tok, num_tok)
        // total output (32, num_tok, num_tok)
        for (int i = 0; i < NUM_Q_HEADS; ++i)
        {
            int k_head_idx = i / GQA_Q_TO_K_RATIO;
            __mt_bfloat16 *q_head = q_proj + i * HEAD_DIM;
            __mt_bfloat16 *k_head = k_proj_temp_buf + k_head_idx * HEAD_DIM;
            __mt_bfloat16 *attn_score_head = prefill_attn_scores + prompt_len * prompt_len * i;

            mublasStatus_t attn_score_status = mublasGemmEx(cublas_handle,
                                                            MUBLAS_OP_T,
                                                            MUBLAS_OP_N,
                                                            prompt_len,
                                                            prompt_len,
                                                            HEAD_DIM,
                                                            &attn_alpha,
                                                            k_head,
                                                            MUSA_R_16BF,
                                                            KV_DIM,
                                                            q_head,
                                                            MUSA_R_16BF,
                                                            EMBEDDING_LENGTH,
                                                            &attn_beta,
                                                            attn_score_head,
                                                            MUSA_R_16BF,
                                                            prompt_len,
                                                            MUBLAS_COMPUTE_32F,
                                                            MUBLAS_GEMM_DEFAULT);
        }

        causalMask(prefill_attn_scores, prompt_len);

        softmax(prefill_attn_scores, prompt_len);

        // attn scores * V
        // (32, num_tok, num_tok) * (num_tok, 512)
        // GQA - 4 Q heads share 1 V head
        // attn_scores dim (32, num_tok, num_tok)
        // attn_scores head dim (num_tok, num_tok)
        // V dim (num_tok, 512)
        // NUM_V_HEADS is 8 -> 512 / 8 = 64
        // V_head dim (num_tok, 64)
        // output head dim: scores head * V head -> (num_tok, num_tok) * (num_tok, 64) = (num_tok, 64)
        // in total 32 output heads: so (num_tok, 64 * 32) = (num_tok, 2048)
        attn_scores_v = buf_2048_1;
        mublasStatus_t attn_score_status = mublasGemmBatchedEx(cublas_handle,
                                                            MUBLAS_OP_N,
                                                            MUBLAS_OP_N,
                                                            HEAD_DIM,
                                                            prompt_len,
                                                            prompt_len,
                                                            &attn_scores_v_alpha,
                                                            v_ptrs_gpu,
                                                            MUSA_R_16BF,
                                                            KV_DIM,
                                                            p_ptrs_gpu,
                                                            MUSA_R_16BF,
                                                            prompt_len,
                                                            &attn_scores_v_beta,
                                                            o_ptrs_gpu,
                                                            MUSA_R_16BF,
                                                            EMBEDDING_LENGTH,
                                                            NUM_Q_HEADS,
                                                            MUBLAS_COMPUTE_32F,
                                                            MUBLAS_GEMM_DEFAULT);

        // output projection, it will be an input for MLP blocks
        // attn_scores_v * w_o^T
        // (num_tok, 2048) * (2048, 2048) -> (num_tok, 2048)
        // same as Q projection, so copy paste
        o_proj = buf_2048_2;
        mublasStatus_t o_proj_status = mublasGemmEx(cublas_handle,
                                                    MUBLAS_OP_T,
                                                    MUBLAS_OP_N,
                                                    EMBEDDING_LENGTH,
                                                    prompt_len,
                                                    EMBEDDING_LENGTH,
                                                    &o_proj_alpha,
                                                    weights.w_o[layer],
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    attn_scores_v,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    &o_proj_beta,
                                                    o_proj,
                                                    MUSA_R_16BF,
                                                    EMBEDDING_LENGTH,
                                                    MUBLAS_COMPUTE_32F,
                                                    MUBLAS_GEMM_DEFAULT);

        // (num_tok, 2048) + (num_tok, 2048) -> (num_tok, 2048)
        residualAdd(hidden_state, o_proj, prompt_len);
        // post attention RMS Norm
        rmsNorm(hidden_state, rms_norms, weights.post_attn_layernorms[layer], prompt_len);

        // SwiGLU time - just MLP + SiLU
        // gate = hidden_state (rms-normed) * mlp_gate_proj ^ T
        // HIDDEN_DIM = 8192
        // (num_tok, 2048) * (2048, 8192) -> (num_tok, 8192)
        // my data is row major so transpose trick
        // gate ^T = (mlp_gate_proj ^ T)^T * hidden_state^T
        // gate ^T = mlp_gate_proj * hidden_state^T
        // (num_tok, 8192)^T = (8192, 2048) * (2048, num_tok)
        // but data is perceived as column major so I need to transpose mlp_gate_proj
        // to make it work
        // m 8192 n num_tok k 2048 lda 2048 ldb 2048 ldc 8192
        mublasStatus_t gate_status = mublasGemmEx(cublas_handle,
                                                  MUBLAS_OP_T,
                                                  MUBLAS_OP_N,
                                                  HIDDEN_DIM,
                                                  prompt_len,
                                                  EMBEDDING_LENGTH,
                                                  &gate_alpha,
                                                  weights.mlp_gate_proj[layer],
                                                  MUSA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  rms_norms,
                                                  MUSA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  &gate_beta,
                                                  gate,
                                                  MUSA_R_16BF,
                                                  HIDDEN_DIM,
                                                  MUBLAS_COMPUTE_32F,
                                                  MUBLAS_GEMM_DEFAULT);

        // up, the same dims as gate
        mublasStatus_t up_status = mublasGemmEx(cublas_handle,
                                                MUBLAS_OP_T,
                                                MUBLAS_OP_N,
                                                HIDDEN_DIM,
                                                prompt_len,
                                                EMBEDDING_LENGTH,
                                                &up_alpha,
                                                weights.mlp_up_proj[layer],
                                                MUSA_R_16BF,
                                                EMBEDDING_LENGTH,
                                                rms_norms,
                                                MUSA_R_16BF,
                                                EMBEDDING_LENGTH,
                                                &up_beta,
                                                up,
                                                MUSA_R_16BF,
                                                HIDDEN_DIM,
                                                MUBLAS_COMPUTE_32F,
                                                MUBLAS_GEMM_DEFAULT);

        // SiLU
        // after_silu = SiLU(gate) * up (element-wise multication)
        // after_silu = gate * (1 / (1 + e^(-gate))) * up
        // gate is dim (num_tok, 8192), up too
        silu(gate, up, prompt_len); // gate = after_silu now

        // down projection
        // output = post-silu * down_proj^T
        // dims: (num_tok, 8192) * (2048, 8192) ^ T = (num_tok, 8192) * (8192, 2048) = (num_tok, 2048)
        // output^T = (down_proj^T)^T * post-silu^T
        // output^T = down_proj * post-silu^T
        // cublas sees them already as transposed so only down_proj I need to transpose
        // dims = (2048, 8192) * (8192, num_tok) = (2048, num_tok)
        // m: 2048 n: num_tok, k: 8192
        // lda: 8192, ldb: 8192, ldc: 2048
        down = buf_2048_2;
        mublasStatus_t down_status = mublasGemmEx(cublas_handle,
                                                  MUBLAS_OP_T,
                                                  MUBLAS_OP_N,
                                                  EMBEDDING_LENGTH,
                                                  prompt_len,
                                                  HIDDEN_DIM,
                                                  &down_alpha,
                                                  weights.mlp_down_proj[layer],
                                                  MUSA_R_16BF,
                                                  HIDDEN_DIM,
                                                  gate,
                                                  MUSA_R_16BF,
                                                  HIDDEN_DIM,
                                                  &down_beta,
                                                  down,
                                                  MUSA_R_16BF,
                                                  EMBEDDING_LENGTH,
                                                  MUBLAS_COMPUTE_32F,
                                                  MUBLAS_GEMM_DEFAULT);

        // (num_tok, 2048) + (num_tok, 2048) -> (num_tok, 2048)
        residualAdd(hidden_state, down, prompt_len);
    }
    rmsNorm(hidden_state, rms_norms, weights.norm, prompt_len);

    // logits = rms_norms * weights.embed_tokens^T
    // dim rms_norms: (num_tok, 2048), dim embed_tokens: (128256, 2048)
    // logits dim = (num_tok, 2048) * (2048, 128256) = (num_tok, 128256) => m = num_tok, n = 128256, k = 2048
    // I leave this comment above because it shows a bug in my thinking
    // because I use the cublas trick, logits are transposed so m and n should be swapped
    // so m 128256, n num_tok
    // data is row major so we treat it as transposed and use the trick
    // logits^T = ((weights.embed_tokens^T)^T * rms_norms^T
    // logits^T = weights.embed_tokens * rms_norms^T
    // so we need to transpose embed_tokens, because rms_norms already
    // appears to cublas as transposed
    // lda = 2048, ldb = 2048, ldc = 128256

    mublasStatus_t embed_status = mublasGemmEx(cublas_handle,
                                               MUBLAS_OP_T,
                                               MUBLAS_OP_N,
                                               VOCAB_SIZE,
                                               prompt_len,
                                               EMBEDDING_LENGTH,
                                               &embed_alpha,
                                               weights.embed_tokens,
                                               MUSA_R_16BF,
                                               EMBEDDING_LENGTH,
                                               rms_norms,
                                               MUSA_R_16BF,
                                               EMBEDDING_LENGTH,
                                               &embed_beta,
                                               embed_proj,
                                               MUSA_R_16BF,
                                               VOCAB_SIZE,
                                               MUBLAS_COMPUTE_32F,
                                               MUBLAS_GEMM_DEFAULT);

    musaMemcpy(embed_proj_cpu.data(), embed_proj, sizeof(__mt_bfloat16) * prompt_len * VOCAB_SIZE, musaMemcpyDeviceToHost);
    // 上面的同步回传已等待各层计算完成，此时可以释放批量指针数组。
    musaFree(v_ptrs_gpu);
    musaFree(p_ptrs_gpu);
    musaFree(o_ptrs_gpu);
    // argmax to get the output token
    // TODO: write a proper kernel for it
    // for now just a simple CPU function
    int last_token_offset = (prompt_len - 1) * VOCAB_SIZE;
    float max_token = (float)embed_proj_cpu[last_token_offset];
    int max_token_idx = 0;
    for (int token_idx = 0; token_idx < VOCAB_SIZE; ++token_idx)
    {
        if ((float)embed_proj_cpu[token_idx + last_token_offset] > max_token)
        {
            max_token = embed_proj_cpu[token_idx + last_token_offset];
            max_token_idx = token_idx;
        }
    }
    std::cout << "Output token: " << (float)max_token << ", token index: " << std::to_string(max_token_idx) << std::endl;

    generated_tokens[slot].push_back(max_token_idx);
    last_generated_tokens[slot] = max_token_idx;
    current_prompt_len[slot] = prompt_len;

    // synchronize state of block_table with block_table_gpu
    // TODO: do it more clever and not copy full table unnecessarily
    musaMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int), musaMemcpyHostToDevice);
}

int main(int argc, char *argv[])
{
    const std::string model_dir = argc > 1 ? argv[1] : "SmolLM2-1.7B-Instruct";
    std::ifstream input_file(model_dir + "/prompts.json");
    if (!input_file)
    {
        std::cerr << "请先运行 python python/batching_test_tokens.py --model " << model_dir << "\n";
        return 1;
    }
    const json inputs = json::parse(input_file);
    const auto eos_ids = inputs.at("eos_token_ids").get<std::vector<int>>();
    std::queue<std::vector<int>> queue;
    mublasHandle_t cublas_handle;
    mublasStatus_t status = mublasCreate(&cublas_handle);
    if (status != MUBLAS_STATUS_SUCCESS)
    {
        std::cerr << "cuBLAS init failed, status: " << status << "\n";
        return 1;
    }

    Weights weights{};
    if (loadWeights(weights, model_dir) != 0)
    {
        return 1;
    }

    // Frequency initialization
    init_rope_frequencies(HEAD_DIM, MAX_SEQ_LEN, 130000.0f);

    // allocator for pagedattn
    __mt_bfloat16 *kv_cache;
    musaMalloc(&kv_cache, KV_CACHE_SIZE_BYTES);
    std::vector<int> free_blocks(NUM_BLOCKS);
    std::iota(free_blocks.begin(), free_blocks.end(), 0);
    std::vector<int> block_table(MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ, -1);
    int *block_table_gpu;
    musaMalloc(&block_table_gpu, MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int));

    // BATCH
    std::vector<bool> is_slot_free(BATCH_SIZE, true); // set to false when slot taken, set to true when free
    auto release_slot = [&](int slot) {
        is_slot_free[slot] = true;
        for (int i = slot * N_LAYERS * MAX_BLOCKS_PER_SEQ;
             i < (slot + 1) * N_LAYERS * MAX_BLOCKS_PER_SEQ; ++i)
        {
            if (block_table[i] != -1)
            {
                free_blocks.push_back(block_table[i]);
                block_table[i] = -1;
            }
        }
        musaMemcpy(block_table_gpu, block_table.data(), block_table.size() * sizeof(int), musaMemcpyHostToDevice);
    };

    std::vector<std::vector<int>> generated_tokens(BATCH_SIZE);
    std::vector<int> last_generated_tokens(BATCH_SIZE);
    std::vector<int> current_prompt_len(BATCH_SIZE, 0);

    // needed to provide contiguous data for decode
    std::vector<int> active_slots;
    std::vector<int> active_tokens;

    int *gpu_active_slots;
    musaMalloc(&gpu_active_slots, BATCH_SIZE * sizeof(int));
    int *gpu_seq_lens;
    musaMalloc(&gpu_seq_lens, BATCH_SIZE * sizeof(int));

    // TODO: recalculate input_tokens_size and prompt_lengths always when there is a change to prompt_under_prefill
    // TODO: right now I handle input manually, it's the least interesting part, will come back to it when continuous batching and pagedattn works

    std::vector<int> prompt;
    int prompt_len;
    int *gpu_input_tokens;
    musaMalloc(&gpu_input_tokens, MAX_PROMPT_LEN * sizeof(int));
    __mt_bfloat16 *input_embeddings;
    musaMalloc(&input_embeddings, MAX_PROMPT_LEN * sizeof(__mt_bfloat16) * EMBEDDING_LENGTH);

    __mt_bfloat16 *hidden_state;
    musaMalloc(&hidden_state, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * EMBEDDING_LENGTH);

    __mt_bfloat16 *rms_norms;
    musaMalloc(&rms_norms, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * EMBEDDING_LENGTH);

    __mt_bfloat16 *buf_2048_1; // shared between q_proj and attn_scores_v
    musaMalloc(&buf_2048_1, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * EMBEDDING_LENGTH);
    __mt_bfloat16 *q_proj;
    float q_proj_alpha = 1.0f;
    float q_proj_beta = 0.0f;

    // K and V cache
    __mt_bfloat16 *k_proj_temp_buf;
    musaMalloc(&k_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__mt_bfloat16));

    __mt_bfloat16 *v_proj_temp_buf;
    musaMalloc(&v_proj_temp_buf, MAX_PROMPT_LEN * KV_DIM * sizeof(__mt_bfloat16));

    float k_proj_alpha = 1.0f;
    float k_proj_beta = 0.0f;

    float v_proj_alpha = 1.0f;
    float v_proj_beta = 0.0f;

    __mt_bfloat16 *prefill_attn_scores;
    musaMalloc(&prefill_attn_scores, MAX_PROMPT_LEN * MAX_PROMPT_LEN * sizeof(__mt_bfloat16) * NUM_Q_HEADS);
    float attn_alpha = 1.0f / 8.0f;
    float attn_beta = 0.0f;

    __mt_bfloat16 *attn_scores_v;
    float attn_scores_v_alpha = 1.0f;
    float attn_scores_v_beta = 0.0f;

    __mt_bfloat16 *buf_2048_2; // shared between o_proj and down
    musaMalloc(&buf_2048_2, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * EMBEDDING_LENGTH);
    __mt_bfloat16 *o_proj;
    float o_proj_alpha = 1.0f;
    float o_proj_beta = 0.0f;

    __mt_bfloat16 *gate;
    musaMalloc(&gate, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * HIDDEN_DIM);
    float gate_alpha = 1.0f;
    float gate_beta = 0.0f;

    __mt_bfloat16 *up;
    musaMalloc(&up, MAX_BUFFER_SIZE * sizeof(__mt_bfloat16) * HIDDEN_DIM);
    float up_alpha = 1.0f;
    float up_beta = 0.0f;

    __mt_bfloat16 *down;
    float down_alpha = 1.0f;
    float down_beta = 0.0f;

    __mt_bfloat16 *embed_proj;
    musaMalloc(&embed_proj, sizeof(__mt_bfloat16) * MAX_BUFFER_SIZE * VOCAB_SIZE);
    float embed_alpha = 1.0f;
    float embed_beta = 0.0f;

    std::vector<__mt_bfloat16> embed_proj_cpu;
    embed_proj_cpu.resize(MAX_BUFFER_SIZE * VOCAB_SIZE);
    // decode-only allocation
    int *gpu_last_tokens;
    musaMalloc(&gpu_last_tokens, BATCH_SIZE * sizeof(int));
    // TODO: move argmax to GPU and get rid of these CPU<->GPU tokens moves

    // reused temporary buffers for K and V cache computation during decode
    __mt_bfloat16 *k_proj_batched_buffer;
    musaMalloc(&k_proj_batched_buffer, BATCH_SIZE * sizeof(__mt_bfloat16) * KV_DIM);

    __mt_bfloat16 *v_proj_batched_buffer;
    musaMalloc(&v_proj_batched_buffer, BATCH_SIZE * sizeof(__mt_bfloat16) * KV_DIM);

    // 所有层复用 Split-KV 的 FP32 局部状态，不在解码循环中分配。
    float *attention_partials;
    musaMalloc(&attention_partials, BATCH_SIZE * NUM_Q_HEADS * ATTENTION_KV_SPLITS * ATTENTION_PARTIAL_SIZE * sizeof(float));

    const int groups[8][3]={{128,64,1},{32,64,1},{64,64,1},{256,64,1},{512,64,1},{128,32,1},{128,128,1},{128,64,2}};
    const int selected=argc>2?std::stoi(argv[2]):-1;
    const int warm=argc>3?std::stoi(argv[3]):1;
    const int measured=argc>4?std::stoi(argv[4]):3;
    const auto seed=inputs.at("prompts").at(0).get<std::vector<int>>();
    assert(seed.size()==37);
    using Clock=std::chrono::steady_clock;
    for(int gi=0;gi<8;++gi) {
      if(selected>=0 && selected!=gi)continue;
      int L=groups[gi][0], O=groups[gi][1], B=groups[gi][2];
      for(int rep=-warm;rep<measured;++rep) {
        queue={};
        std::iota(free_blocks.begin(),free_blocks.end(),0);
        assert(free_blocks.size()==NUM_BLOCKS);
        for(int slot=0;slot<BATCH_SIZE;++slot) {generated_tokens[slot].clear();current_prompt_len[slot]=0;last_generated_tokens[slot]=0;assert(is_slot_free[slot]);}
        std::vector<int> ids(L);for(int j=0;j<L;++j)ids[j]=seed[j%seed.size()];
        for(int slot=0;slot<B;++slot)queue.push(ids);
        assert(musaDeviceSynchronize()==musaSuccess);
        if(rep>=0)musaProfilerStart();
        auto t0=Clock::now(),tfirst=t0,tpre=t0,tend=t0;
        for(int slot=0;slot<B;++slot) {
        prefill(prompt, queue, prompt_len, is_slot_free, slot, gpu_input_tokens, input_embeddings, weights, hidden_state, rms_norms, q_proj, buf_2048_1, cublas_handle, q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta, v_proj_alpha, v_proj_beta, prefill_attn_scores, attn_alpha, attn_beta, attn_scores_v, attn_scores_v_alpha, attn_scores_v_beta, o_proj, buf_2048_2, o_proj_alpha, o_proj_beta, gate_alpha, gate_beta, gate, up_alpha, up_beta, up, down, down_alpha, down_beta, embed_alpha, embed_beta, embed_proj, embed_proj_cpu, generated_tokens, last_generated_tokens, current_prompt_len, k_proj_temp_buf, v_proj_temp_buf, block_table, block_table_gpu, free_blocks, kv_cache);
          if(slot==0)tfirst=Clock::now();
        }
        tpre=Clock::now();
    while (true) // exit condition irrelevant for now, since it's an inference server that's supposed to run foreveeer!!!
    {
        active_slots.clear();
        active_tokens.clear();
        for (int slot = 0; slot < BATCH_SIZE; ++slot)
        {
            if (is_slot_free[slot])
            {
                if (queue.empty())
                {
                    continue;
                }
                generated_tokens[slot].clear();
                prefill(prompt, queue, prompt_len, is_slot_free, slot, gpu_input_tokens, input_embeddings, weights, hidden_state, rms_norms, q_proj, buf_2048_1, cublas_handle, q_proj_alpha, q_proj_beta, k_proj_alpha, k_proj_beta, v_proj_alpha, v_proj_beta, prefill_attn_scores, attn_alpha, attn_beta, attn_scores_v, attn_scores_v_alpha, attn_scores_v_beta, o_proj, buf_2048_2, o_proj_alpha, o_proj_beta, gate_alpha, gate_beta, gate, up_alpha, up_beta, up, down, down_alpha, down_beta, embed_alpha, embed_beta, embed_proj, embed_proj_cpu, generated_tokens, last_generated_tokens, current_prompt_len, k_proj_temp_buf, v_proj_temp_buf, block_table, block_table_gpu, free_blocks, kv_cache);
            }
            if (generated_tokens[slot].size() >= static_cast<size_t>(O))
            {
                release_slot(slot);
                continue;
            }
            active_slots.push_back(slot);
            active_tokens.push_back(last_generated_tokens[slot]);
        }
        int num_active_slots = active_slots.size();
        if (num_active_slots == 0)
        {
            if (queue.empty())
            {
                break; // TODO: continue will make sense when I will finally write to queue, for now it has predefined size so break instead
            }
            continue;
        }

        // copy useful data to gpu
        musaMemcpy(gpu_last_tokens, active_tokens.data(), num_active_slots * sizeof(int), musaMemcpyHostToDevice);
        musaMemcpy(gpu_active_slots, active_slots.data(), num_active_slots * sizeof(int), musaMemcpyHostToDevice);
        int max_seq_len = 0;
        std::vector<int> seq_lens(num_active_slots);
        for (int slot = 0; slot < num_active_slots; ++slot)
        {
            int active_slot = active_slots[slot];
            seq_lens[slot] = current_prompt_len[active_slot] + 1;
            max_seq_len = std::max(max_seq_len, seq_lens[slot]);
        }
        musaMemcpy(gpu_seq_lens, seq_lens.data(), seq_lens.size() * sizeof(int), musaMemcpyHostToDevice);

        embeddingGatherDecode(gpu_last_tokens, num_active_slots, hidden_state, weights.embed_tokens);
        for (int layer = 0; layer < N_LAYERS; ++layer)
        {
            rmsNorm(hidden_state, rms_norms, weights.input_layernorm[layer], num_active_slots);
            q_proj = buf_2048_1;
            // q proj (num_prompts, 2048)
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         EMBEDDING_LENGTH, // m
                         num_active_slots, // n
                         EMBEDDING_LENGTH, // k
                         &q_proj_alpha,
                         weights.w_q[layer], // A
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH, // lda
                         rms_norms,        // B
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH, // ldb
                         &q_proj_beta,
                         q_proj, // C
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH, // ldc
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);
            // k proj (1, 512), writing output to next position in current layer's K cache
            // K proj = rms_norms (num_prompt, 2048) * W_k (512, 2048)
            // W_k is actually stored as 512, 2048 (out features, in features)
            // so that's why we need to transpose it
            // all the data is stored in row major and cublas reads it as column major
            // so all the data appears as transposed
            // so data actually apppears as (2048, num_prompt) * (2048, 512)
            // the output of matmul will also be produced as transposed, so we can say that
            // in our mental model we talk about K_proj^T
            // and to get K_proj^T we can do transposition trick and write the cublas call as
            // W_k^T * rms_nroms
            // so we end up with: K_proj^T = W_k^T (512, 2048) * rms_norms (2048, num_prompt)
            // result dim is K_proj^T = (512, num_prompt)
            // but it's transposed, so in fact we get correct output dimension (num_prompt, 512)
            // it was great for num_prompt=1, but the problem is that prompts have different length
            // that's why we have vector of current_prompt_len, but also we can't write to K_proj
            // directly, so I write to temp buffer kv_proj_batched_buffer and the scatter
            // output to K_proj in a loop
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         KV_DIM,           // m = 512
                         num_active_slots, // n = num prompts
                         EMBEDDING_LENGTH, // k = 2048
                         &k_proj_alpha,
                         weights.w_k[layer], // A
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH, // lda 2048, because W_k is in memory as 512, 2048
                         // so the gap between subsequent elements is 2048
                         rms_norms, // B
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH, // ldb, same reason for rms_norms
                         &k_proj_beta,
                         k_proj_batched_buffer, // TODO C
                         MUSA_R_16BF,
                         KV_DIM, // ldc = 512
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            // same
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         KV_DIM,
                         num_active_slots,
                         EMBEDDING_LENGTH,
                         &v_proj_alpha,
                         weights.w_v[layer],
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         rms_norms,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         &v_proj_beta,
                         v_proj_batched_buffer,
                         MUSA_R_16BF,
                         KV_DIM,
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            for (int slot = 0; slot < num_active_slots; ++slot)
            {
                int active_slot = active_slots[slot];
                ropeDecode(q_proj + slot * EMBEDDING_LENGTH,
                           k_proj_batched_buffer + slot * KV_DIM,
                           current_prompt_len[active_slot]);
            }

            // PagedAttn scatter k and v from a temp buffer, like in the prefill
            for (int slot = 0; slot < num_active_slots; ++slot)
            {
                int active_slot = active_slots[slot];
                int seq_len = current_prompt_len[active_slot]; // + generated tokens?
                int logical_block_idx = seq_len / BLOCK_SIZE;
                int token_in_block_idx = seq_len % BLOCK_SIZE;
                int block = block_table[active_slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + logical_block_idx];
                if (token_in_block_idx == 0)
                {
                    int physical_block_idx = free_blocks.back();
                    free_blocks.pop_back();
                    block = physical_block_idx;
                    block_table[active_slot * N_LAYERS * MAX_BLOCKS_PER_SEQ + layer * MAX_BLOCKS_PER_SEQ + logical_block_idx] = block;
                }
                __mt_bfloat16 *k_cache_ptr = (__mt_bfloat16 *)((char *)kv_cache + block * BLOCK_BYTES + token_in_block_idx * KV_DIM * sizeof(__mt_bfloat16));
                __mt_bfloat16 *k_proj_ptr = k_proj_batched_buffer + slot * KV_DIM;
                musaMemcpy(k_cache_ptr, k_proj_ptr, KV_DIM * sizeof(__mt_bfloat16), musaMemcpyDeviceToDevice);

                __mt_bfloat16 *v_cache_ptr = (__mt_bfloat16 *)((char *)kv_cache + block * BLOCK_BYTES + V_OFFSET + token_in_block_idx * KV_DIM * sizeof(__mt_bfloat16));
                __mt_bfloat16 *v_proj_ptr = v_proj_batched_buffer + slot * KV_DIM;
                musaMemcpy(v_cache_ptr, v_proj_ptr, KV_DIM * sizeof(__mt_bfloat16), musaMemcpyDeviceToDevice);
            }

            // synchronize block table on cpu with block table on gpu (for attention)
            musaMemcpy(block_table_gpu, block_table.data(), MAX_SEQUENCES * N_LAYERS * MAX_BLOCKS_PER_SEQ * sizeof(int), musaMemcpyHostToDevice);

            pagedAttention(layer, num_active_slots, q_proj, kv_cache, block_table_gpu, gpu_seq_lens, gpu_active_slots, buf_2048_1, attention_partials, max_seq_len);

            o_proj = buf_2048_2;
            // (1, 2048) * (2048, 2048) -> (1, 2048)
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         EMBEDDING_LENGTH, // m
                         num_active_slots, // n
                         EMBEDDING_LENGTH, // k
                         &o_proj_alpha,
                         weights.w_o[layer],
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         buf_2048_1,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         &o_proj_beta,
                         o_proj,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            residualAdd(hidden_state, o_proj, num_active_slots);

            rmsNorm(hidden_state, rms_norms, weights.post_attn_layernorms[layer], num_active_slots);

            // MLP
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         HIDDEN_DIM,       // m
                         num_active_slots, // n
                         EMBEDDING_LENGTH, // k
                         &gate_alpha,
                         weights.mlp_gate_proj[layer],
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         rms_norms,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         &gate_beta,
                         gate,
                         MUSA_R_16BF,
                         HIDDEN_DIM,
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            // (1, 2048) * (2048, 8192) -> (1, 8192)
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         HIDDEN_DIM,       // m
                         num_active_slots, // n
                         EMBEDDING_LENGTH, // k
                         &up_alpha,
                         weights.mlp_up_proj[layer],
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         rms_norms,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         &up_beta,
                         up,
                         MUSA_R_16BF,
                         HIDDEN_DIM,
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            silu(gate, up, num_active_slots);

            down = buf_2048_2;
            mublasGemmEx(cublas_handle,
                         MUBLAS_OP_T,
                         MUBLAS_OP_N,
                         EMBEDDING_LENGTH, // m
                         num_active_slots, // n
                         HIDDEN_DIM,       // k
                         &down_alpha,
                         weights.mlp_down_proj[layer],
                         MUSA_R_16BF,
                         HIDDEN_DIM,
                         gate,
                         MUSA_R_16BF,
                         HIDDEN_DIM,
                         &down_beta,
                         down,
                         MUSA_R_16BF,
                         EMBEDDING_LENGTH,
                         MUBLAS_COMPUTE_32F,
                         MUBLAS_GEMM_DEFAULT);

            residualAdd(hidden_state, down, num_active_slots);
        }

        rmsNorm(hidden_state, rms_norms, weights.norm, num_active_slots);

        mublasGemmEx(cublas_handle,
                     MUBLAS_OP_T,
                     MUBLAS_OP_N,
                     VOCAB_SIZE,       // m
                     num_active_slots, // n
                     EMBEDDING_LENGTH, // k
                     &embed_alpha,
                     weights.embed_tokens,
                     MUSA_R_16BF,
                     EMBEDDING_LENGTH,
                     rms_norms,
                     MUSA_R_16BF,
                     EMBEDDING_LENGTH,
                     &embed_beta,
                     embed_proj,
                     MUSA_R_16BF,
                     VOCAB_SIZE,
                     MUBLAS_COMPUTE_32F,
                     MUBLAS_GEMM_DEFAULT);

        musaMemcpy(embed_proj_cpu.data(), embed_proj, sizeof(__mt_bfloat16) * num_active_slots * VOCAB_SIZE, musaMemcpyDeviceToHost);

        float max_token = 0.0;
        int max_token_idx = 0;
        for (int slot = 0; slot < num_active_slots; ++slot)
        {
            int active_slot = active_slots[slot];
            max_token = (float)embed_proj_cpu[slot * VOCAB_SIZE]; // TODO: verify if float is good enough in place of nvbf16
            max_token_idx = 0;
            for (int token_idx = 0; token_idx < VOCAB_SIZE; ++token_idx)
            {
                if ((float)embed_proj_cpu[slot * VOCAB_SIZE + token_idx] > max_token)
                {
                    max_token = embed_proj_cpu[slot * VOCAB_SIZE + token_idx];
                    max_token_idx = token_idx;
                }
            }
            // TODO: wrap with #ifdef DEBUG
            std::cout << "Output token: " << (float)max_token << ", token index: " << std::to_string(max_token_idx) << std::endl;
            last_generated_tokens[active_slot] = max_token_idx;
            generated_tokens[active_slot].push_back(max_token_idx);
            current_prompt_len[active_slot]++;

        }
        bool done=true;
        for(int slot=0;slot<B;++slot)done=done && generated_tokens[slot].size()==static_cast<size_t>(O);
        if(done) {tend=Clock::now();break;}
    }
    if(rep>=0)musaProfilerStop();
    for(int slot=0;slot<B;++slot) {assert(generated_tokens[slot].size()==static_cast<size_t>(O));release_slot(slot);}
    int sync=musaDeviceSynchronize();assert(sync==musaSuccess);
    assert(free_blocks.size()==NUM_BLOCKS);
    auto blocks=free_blocks;std::sort(blocks.begin(),blocks.end());for(int i=0;i<NUM_BLOCKS;++i)assert(blocks[i]==i);
    assert(std::all_of(block_table.begin(),block_table.end(),[](int x){return x==-1;}));
    auto ms=[](auto a,auto b){return std::chrono::duration<double,std::milli>(b-a).count();};
    double total=ms(t0,tend),pf=ms(t0,tpre),dec=total-pf;
    std::cout << "BENCH,"<<gi<<","<<L<<","<<O<<","<<B<<","<<rep<<","<<ms(t0,tfirst)<<","<<pf<<","<<dec<<","<<dec/(O-1)<<","<<total<<","<<B*O*1000.0/total<<",CHECK_OK,"<<free_blocks.size()<<","<<sync<<std::endl;
      }
    }
    std::cout << "\nOk bye!\n";
    mublasDestroy(cublas_handle);
    musaDeviceSynchronize();
    musaFree(attention_partials);
    return 0;
}
