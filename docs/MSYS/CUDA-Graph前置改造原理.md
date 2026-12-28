# CUDA/MUSA Graph 前置改造原理

2026-12-28 · MTT S4000 · MUSA 5.2

相关文档：[传输优化与Graph可行性分析](./传输优化与Graph可行性分析.md)、[传输前置改造测试对比](./传输前置改造测试对比.md)、[推理时间线](./inference-timeline.md)。

## 1. 核心原理

CUDA Graph（MUSA 上对应 `musaStreamBeginCapture` / `musaGraphLaunch`）捕获的是**一段录制下来的 GPU 操作 DAG 及每个节点的启动参数**，不是主机 C++ 程序的执行过程。

捕获期间：

- 主机代码只正常运行一次，把 kernel / memcpy / mublas 调用翻译成图节点；
- GPU 只记录这些操作，不实际执行；
- 每个节点记录：kernel 指针、设备内存地址（指针值）、**按值传入的标量参数**、gridDim / blockDim、mublas 矩阵维度与 alpha/beta 等调用参数、节点顺序与拓扑。

重放时：

- 主机代码不再执行，只按录制好的 DAG 重新提交 GPU 节点；
- 节点的指针地址、标量参数值、线程块形状、节点数量全部沿用捕获时的值；
- 但节点通过指针读写的**设备内存内容**可以在两次重放之间改变。

可以用一句话概括：

> **指针地址可以固定、地址里的数据可以变；按值传入的参数、启动形状和拓扑不能变。**

因此，把 decode 做成可重放 Graph 的前提，就是把“每轮都会变化的标量、主机控制流、动态形状”改造成“固定拓扑 + 固定指针 + 设备内存驱动”。这也是 Graph 前置改造的根本原因，而不是 Graph 本身有额外的流程要求。

## 2. 两类状态的区别

| 类型 | 示例 | Graph 重放行为 |
|---|---|---|
| 设备内存内容变化（指针不变） | `block_table_gpu` 的表项、`gpu_seq_lens`、`gpu_last_tokens`、新 token 的 KV cache | 每轮图外异步拷贝更新，图内节点通过固定指针读取最新内容，**可重放** |
| 标量参数变化（按值传递） | `ropeDecode` 的 `position_in_sequence`、`max_seq_len` 分支结果 | 节点里保存的是捕获时的数值，**重放时不会变，结果会错** |
| 启动形状/拓扑变化 | GEMM 的 `n = num_active_slots`、`pagedAttention` 的 `splits` 与是否启动 reduce、host 侧按槽循环次数 | 节点数量和 grid/matrix 维度被冻结，**另一形状无法复用同一张图** |
| 主机计算与控制流 | CPU 读完 logits 后做 argmax、EOS 判断、释放槽位、下一轮调度 | 不进入 Graph；捕获时结果尚未产生，且主机分支不会在重放时重新执行 |

## 3. 当前代码为什么需要这些修改

### 3.1 `ropeDecode` 位置参数需要改为设备端读取

当前 decode 仍然这样调用：

```cpp
for (int slot = 0; slot < num_active_slots; ++slot) {
    int active_slot = active_slots[slot];
    ropeDecode(q_proj + slot * EMBEDDING_LENGTH,
               k_proj_batched_buffer + slot * KV_DIM,
               current_prompt_len[active_slot]);
}
```

见 [main.cpp](../../src/main.cpp#L929-L935)。

`position_in_sequence` 是按值传入 kernel 的标量。假设捕获时 `current_prompt_len` 为 37，图中该节点永久记录参数 37；下一轮重放时即使序列已到 38，kernel 依然使用 37 计算 cos/sin，RoPE 结果错误。

改造方式：

```cpp
// position 从设备数组读取，图中只记录指针
int position = gpu_seq_lens[active_slot_idx] - 1;
```

把逐槽 host 循环改成一次 launch，例如 grid 为 `(2, num_active_slots)`，同时覆盖 Q/K 与所有活跃槽；`gpu_seq_lens` 已通过 pinned async 每轮更新。这样图节点里的指针固定，位置值随设备内存变化，可正确重放。

### 3.2 动态形状需要分桶

Graph 不能改变已录制节点的尺寸和拓扑，因此 decode 中两个动态维度必须分桶：

1. **GEMM 的 `n = num_active_slots`**
   - decode 投影、MLP、logits 等 mublas 调用都以 `num_active_slots` 作为矩阵 `n`；
   - 捕获时 `n` 和对应的底层 kernel grid 已固化，1 槽和 2 槽不能用同一张图；
   - 需要按 `num_active_slots ∈ {1, 2}` 建图。

2. **`pagedAttention` 的分片选择**
   - [kernels.mu](../../src/kernels.mu#L711-L717) 中：`splits = max_seq_len <= 64 ? 1 : 4`；
   - `splits` 决定主 kernel 的 `gridDim.z`，也决定是否继续启动 `pagedAttentionReduceKernel`；
   - 这属于节点拓扑变化，无法用一张图覆盖，因此按 `(num_active_slots, splits)` 分桶，最多 4 张 decode 图；
   - 默认负载 `max_seq_len ≤ 62`，通常只需要 `(1,1)` 和 `(2,1)` 两张。

分桶实现上可按 key 懒捕获：第一次遇到某个 `(num_active_slots, splits)` 组合时录制并实例化，后续复用该 `musaGraphExec_t`。

### 3.3 每轮 D2H、CPU argmax/EOS 先放在图外

当前 decode 末尾：

```cpp
musaMemcpyAsync(embed_proj_cpu, embed_proj, ..., stream);
musaStreamSynchronize(stream);
// CPU 逐 token 比较 VOCAB_SIZE 次，取 argmax
// 判断 EOS、释放槽位、决定下一轮
```

见 [main.cpp](../../src/main.cpp#L1058-L1080)。

这些步骤不能直接捕获进图：

- 捕获时 GPU 只记录不执行，主机拿不到本轮 logits，无法做 argmax 与 EOS 分支；
- `musaStreamSynchronize` 属于主机同步操作，不能出现在捕获区间；
- CPU 的 `for` 循环、`if` 分支属于主机控制流，不会被录制，也不会在重放时重新执行；
- 页锁同步 `musaMemcpy` 在捕获中不会形成动态节点（实测重放仍读旧主机数据），不能用于捕获 D2H。

因此首版 Graph 的合理边界是 **logits GEMM 结束**：

```text
主机：pinned async 更新 tokens/slots/seq_lens/block_table
        ↓（同一显式流，保证顺序）
Graph 重放：embeddingGatherDecode → 24 层 → 最终 rmsNorm → logits GEMM
        ↓
图外：pinned async D2H → musaStreamSynchronize → CPU argmax/EOS/调度
```

后续如果把 argmax 改成 GPU kernel，可把图边界继续向后延伸并只回传 token id；但主机分支和轮次调度仍应留在图外。

### 3.4 已完成的前置条件及其原因

前面的传输改造解决了捕获合法性所需的基础问题：

| 已完成的改造 | 对 Graph 的作用 |
|---|---|
| 创建显式非默认流，并 `mublasSetStream` 绑定 | MUSA 头文件明确 `musaStreamBeginCapture` 不能在 legacy 默认流发起；所有 kernel/mublas 必须在同一可捕获流 |
| 指针数组与主机缓冲常驻分配 | 捕获内调用 `musaMalloc` 会失败（实测返回 900，EndCapture 返回 901）；且设备指针必须在捕获前后保持固定 |
| 同步 `musaMemcpy` 改为 pinned + `musaMemcpyAsync` | 页锁同步拷贝入图不形成动态节点，重放读取旧主机内容会算错；pinned async 既支持图外动态更新，也可作为真正可重放的拷贝节点 |
| `block_table_gpu` 仅在变化时 pinned async 更新 | 图内 scatter/attention 通过固定的 `block_table_gpu` 指针读取最新物理块表，实现“指针固定、内容可变” |
| KV scatter 改为设备端 kernel，从 `block_table_gpu` 取块地址 | 不再由主机计算物理块目标指针并做 D2D 拷贝，节点参数不依赖每轮块分配结果 |
| decode 状态缓冲常驻，由 pinned async 更新 | 图中的 `gpu_last_tokens` / `gpu_active_slots` / `gpu_seq_lens` 指针固定，内容每轮更新 |

### 3.5 Prefill 为什么暂不捕获

prefill 的 prompt 长度可变，会影响大量动态参数：

- `p_ptrs` 中每个头的偏移依赖 `prompt_len * prompt_len`；
- QK/PV 批量化 GEMM 的 `n` 与 attention 相关 grid 依赖 `prompt_len`；
- scatter kernel 的 grid.x 为 `num_tokens = prompt_len`；
- 不同 prompt 长度需要不同拓扑的图，而默认负载只有 4 次 prefill。

因此建议先对 decode 做 Graph，prefill 保持 eager；如果后续需要，再按 prompt 长度分桶或使用 padding/固定长度桶。

## 4. 不修改直接入图的后果汇总

| 未处理项 | 直接捕获会发生的问题 |
|---|---|
| `ropeDecode` 主机标量位置 | 位置被固定为捕获时的值，后续 token 的 RoPE 全部错误 |
| 活跃槽数 1/2 | GEMM 的 `n`、grid 与 host 循环启动次数被冻结，槽数不一致时形状错误或访问脏数据 |
| `pagedAttention` 的 splits 分支 | 捕获的是 1 分片图时无法处理 4 分片序列；反之 reduce 节点拓扑不匹配 |
| CPU argmax/EOS + 流同步 | 捕获时拿不到真实 logits，同步操作非法，主机分支不随重放执行 |
| 页锁同步拷贝 / 捕获内 malloc | 捕获报错（malloc 900/901），或重放使用旧主机内容导致数据陈旧 |

## 5. 结论

CUDA/MUSA Graph 只重放固定的 GPU DAG。前置改造的本质是把“主机每轮重新计算并传入的值、主机条件分支、动态形状”替换为：

1. **固定设备指针 + 每轮更新设备内存内容**（sequence len、位置、block table、tokens、slots）；
2. **固定形状与拓扑的分桶图**（活跃槽数、splits）；
3. **图边界放在主机必须读取结果并做决策的位置**（logits 回传、argmax、EOS）；
4. **显式可捕获流与常驻缓冲**，避开捕获期间的分配、同步和页锁拷贝。

完成 `ropeDecode` 设备端位置化后，即可先捕获 decode 图并进行重放正确性与性能验证；prefill 与 GPU argmax 可在后续迭代中处理。
