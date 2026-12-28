# CPU-GPU 传输优化、Kernel 融合与 Graph 可行性分析

2026-12-27 · MTT S4000 · MUSA 5.2 · SmolLM2-1.7B-Instruct

本文基于 [推理时间线](./inference-timeline.md)（2026-12-22，优化前快照）、当前工作区源码（`src/main.cpp`、`src/kernels.mu`）以及本机独立探针实测整理，回答三个问题：CPU-GPU 传输应如何优化、哪些 kernel 可以融合、是否可以使用 CUDA Graph（MUSA Graph）降低启动开销。

> 说明：时间线中的 kernel 次数与耗时来自优化前运行；当前工作区已包含 RMSNorm/PagedAttention 优化（`31fa409`）和未提交的 prefill PV 批量化改动，部分计数和耗时已变化（例如默认负载 `max_seq_len ≤ 64` 时 `pagedAttentionReduceKernel` 不再启动）。下文保留时间线口径用于定位问题。

## 1. 结论摘要

1. **传输侧最大瓶颈不是带宽，而是每层循环里的同步 24 KiB H2D 拷贝。** 685 次 H2D 中 607 次仅 24 KiB，API 累计 613.301 ms，其中 605.17 ms 发生在硬件拷贝开始前；这 24 KiB 对应 [main.cpp](../../src/main.cpp#L926) 在 decode 每层全量拷贝 `block_table_gpu`（`2 × 24 × 128 × 4 B = 24,576 B`）。
2. **不需要多流。** 单条显式流 + pinned 内存 + `musaMemcpyAsync` 即可消除主机阻塞；当前依赖链基本线性，硬件拷贝累计仅约 2.3 ms（H2D 1.44 ms + D2H 0.89 ms）。多流只在以后做连续批处理/独立预取时才有意义。
3. **Kernel 融合有明确收益项：**
   - `residualAdd + rmsNorm`：每 Prefill/Decode 轮各省约 48 次启动，并少一次 `hidden_state` 整行读写。
   - `causalMask + softmax`：省 24 次启动/Prefill 轮，消除 mask 对 `32×L×L` score 的整张读写。
   - RoPE 合并（prefill q/k 合并、decode 按槽循环合并）。
   - KV scatter 从 `musaMemcpy D2D` 改为设备端 scatter kernel（可进一步与 RoPE 合并）。
   - **prefill 32 个逐头 QK GEMM 改 `mublasGemmBatchedEx`**：对应 trace 中 `gemmex_nn` 3072 次 / 95.419 ms（第 2 热点），每层省 31 次启动。
4. **MUSA Graph 可用且已实测验证：** `mublasGemmEx`、`mublasGemmBatchedEx`、自定义 kernel、pinned `musaMemcpyAsync` 均可被捕获并正确重放（与 eager 逐位一致）。但当前代码直接捕获存在硬阻塞：默认流不可捕获、捕获内 `musaMalloc` 失败、页锁同步 `musaMemcpy` 入图后重放使用旧数据、主机侧存在动态循环/形状分支。
5. **推荐顺序：** 先完成最小传输前置改造（显式流、pinned、常驻分配、block 表更新移出层循环、设备端 scatter），随后即可捕获 decode Graph；GPU argmax 可独立实施（缩小回传），多流当前不需要。

---

## 2. 时间线中与传输、启动相关的基线数据

| 项目 | 数据 | 对应代码 |
|---|---|---|
| H2D 总 API | 685 次，613.301 ms；其中 607 次为 24 KiB；605.17 ms 发生在硬件拷贝前 | [main.cpp](../../src/main.cpp#L926)、[main.cpp](../../src/main.cpp#L569) |
| D2H 总 API | 29 次，143.763 ms；140.03 ms 发生在拷贝前；硬件拷贝累计 0.89 ms | [main.cpp](../../src/main.cpp#L542)、[main.cpp](../../src/main.cpp#L1046) |
| D2D | 2692 次，API 9.448 ms；基线文档 Event 口径合计 329.410 ms（含排队与标记开销） | [main.cpp](../../src/main.cpp#L272-L309)、[main.cpp](../../src/main.cpp#L902-L923) |
| Kernel Launch | 17223 次，累计 161.850 ms，单次中位数 4.08 µs | — |
| 每轮启动数 | Prefill 1923 次/轮（4 轮）；Decode 387 次/轮（25 轮） | 时间线 JSON 逐轮统计 |
| `block_table_gpu` 大小 | `2 × 24 × 128 × 4 B = 24,576 B`（24 KiB） | [main.cpp](../../src/main.cpp#L617-L619) |
| 1 轮 Prefill 组成 | 937 次 NT（现为 7 投影 + 32 PV/层等）、768 次 NN（32 QK/层）、49 rmsNorm、48 rope、48 residual、24 mask、24 softmax、24 silu、1 embedding | 优化前 trace |
| 1 轮 Decode 组成 | 169 次 NT（7 GEMM/层 + logits）、49 rmsNorm、48 ropeDecode（2 槽×24 层）、48 residual、24 pagedAttn、24 reduce、24 silu、1 embeddingDecode | 优化前 trace |

传输来源核对：

- **24 KiB H2D 的来源**：decode 每层循环中 `musaMemcpy(block_table_gpu, block_table.data(), 完整表大小, H2D)`（[main.cpp](../../src/main.cpp#L926)），25 轮 × 24 层 = 600 次，加上 prefill 结束后拷贝（[main.cpp](../../src/main.cpp#L569)）及释放槽位拷贝（[main.cpp](../../src/main.cpp#L634)），与统计的 607 次吻合。页锁/可分页 `musaMemcpy` 同步执行，每次都会等待流中前序 GPU 工作完成，因此主机在每层中途被阻塞约 1 ms。
- **D2H 的来源**：prefill 每次回传整段 `prompt_len × VOCAB_SIZE` logits（默认 prompt 长度 37/34/33/34，约 3.24–3.64 MB/次），decode 每次回传 `num_active_slots × VOCAB_SIZE`（2 槽 196,608 B，1 槽 98,304 B），但主机只用于 argmax 取最后一个/一个 token。
- **D2D 的来源**：prefill 每页每层 2 次拷贝（[main.cpp](../../src/main.cpp#L272-L309)），decode 每槽每层 2 次（[main.cpp](../../src/main.cpp#L902-L923)）；单次仅 4 KiB（decode K/V 各 4096 B）或整页 64 KiB，次数多、单次小，主机提交与流同步开销被放大。

---

## 3. 传输优化的本质：减少频率 + 页锁定异步 + 拷贝改 kernel

这一步不是单纯“调整拷贝位置 + 换页锁定内存”，而是三类工作叠加：

### 3.1 调整传输位置与频率

- **KV 块分配提到层循环外**：在进入 24 层循环前，统一为所有层分配本步所需的物理块，再统一更新 block table；避免层内主机分配与每层全量拷贝。
- **`block_table_gpu` 仅在映射变化时更新**：默认 25 轮中只有当 decode 序列长度跨过 16-token 页边界时才产生新块（约 1/16 的轮次），其余轮次无需拷贝。拷贝从 600+ 次降为个位数。
- **prefill 同理**：目前 prefill 的 block 分配也在层循环内（[main.cpp](../../src/main.cpp#L272-L309)），若 scatter 改为设备端 kernel 读 `block_table_gpu`，同样需要先统一分配并在层循环前更新一次。
- 这一项解决的是 607 次 24 KiB 拷贝造成的 613 ms API 阻塞，核心收益来自**调用次数减少与消除循环内同步点**，不是提升 PCIe 带宽。

### 3.2 传输机制：pinned + 异步 + 显式流

- 分配常驻页锁定主机缓冲（`musaMallocHost`）：block table 镜像、decode 小状态（last tokens / active slots / seq_lens / positions）、argmax 结果等。
- 拷贝改用 `musaMemcpyAsync` 并放到**显式非默认流**；同时创建显式流后要通过 `mublasSetStream` 绑定 mublas handle，所有自定义 kernel 也使用同一流。
- 只换 pinned、继续调用同步 `musaMemcpy` 不够：主机仍会在每层拷贝处等待，流仍会被打断；且 MUSA Graph 捕获中页锁 `musaMemcpy` 不会被动态重放（见第 5 节实测）。
- 注意：decode 每轮末尾仍必须等待 GPU 算完 logits 才能得到下一个 token，这是自回归依赖；页锁定异步不会消除该等待。D2H API 的 140 ms 主要反映等待 GPU 计算完成，pinned 消除的是额外拷贝开销与主机停顿，并为缩小回传和 Graph 捕获创造条件。

### 3.3 把拷贝改成设备端计算 / 缩小跨端数据

| 项目 | 现状 | 改造后 | 收益 |
|---|---|---|---|
| D2D scatter | 每页/每槽每层 2 次 `musaMemcpy D2D`，decode 2 槽时 4 次/层（约 96 次/轮） | 1 个 scatter kernel，从 `block_table_gpu` 读物理块地址（可进一步与 RoPE 合并） | 减少小块拷贝提交与串行开销；地址解析留在设备侧，是入图前提 |
| GPU argmax | prefill 回传 3.2–3.6 MB、decode 回传 196/98 KB 后 CPU 循环比较 49152 次 | GPU argmax kernel，只回传 token id（几字节） | 跨端字节量下降 4–5 个数量级，去掉主机比较循环 |
| 指针数组分配 | 当前工作区在 prefill 内每次 `musaMalloc/musaFree` 3 组指针数组（[main.cpp](../../src/main.cpp#L171-L183)、[main.cpp](../../src/main.cpp#L544-L546)） | 初始化时一次性分配常驻 | 去掉热路径分配/释放 API；也是 Graph 捕获硬性前置（捕获内分配报错） |

**是否需要多流？不需要。** 依赖链基本线性（`block_table 更新 → KV scatter → attention → o_proj → ...`），层内没有独立的可重叠拷贝；硬件拷贝量很小，瓶颈是主机阻塞。显式单流 + 异步已足够让主机始终跑在 GPU 前面。多流仅在以后做连续批处理（请求 A prefill 与请求 B decode 重叠）或独立预取时才有价值，且会增加事件同步和跨流捕获复杂度。

---

## 4. 可融合 Kernel 清单

按收益/风险排序：

| # | 融合项 | 代码位置 | 现状与可节省 | 风险/备注 |
|---|---|---|---|---|
| 1 | **residualAdd + rmsNorm** | Prefill [L412-L414](../../src/main.cpp#L412-L414)、[L505](../../src/main.cpp#L505)+下一层 [L187](../../src/main.cpp#L187)、[L507](../../src/main.cpp#L507)；Decode [L952-L954](../../src/main.cpp#L952-L954)、[L1021](../../src/main.cpp#L1021)+下一层 [L811](../../src/main.cpp#L811)、[L1024](../../src/main.cpp#L1024) | 每轮 49 次 rmsNorm + 48 次 residual → 合并为 49 次，**Prefill/Decode 每轮各省 48 次 launch**，并少一次 `hidden_state` 整行读写 | 融合内核必须先按 BF16 舍入写回残差和到 `hidden_state`，再用该值计算 RMS，保证与拆分执行一致 |
| 2 | **causalMask + softmax** | Prefill [L350-L352](../../src/main.cpp#L350-L352)，[kernels.mu](../../src/kernels.mu#L209-L299) | 省 24 次 launch/Prefill 轮，消除 mask 的 `32×L×L` score 整张读写；优化前两者合计 6.97 ms | 在 softmax 内直接按 `col > row` 视为 `-inf`；需核对全掩盖行与 mask 边界 |
| 3 | **RoPE 合并** | Prefill [L265-L266](../../src/main.cpp#L265-L266)；Decode [L893-L899](../../src/main.cpp#L893-L899) | Prefill 的 q/k 两次 launch 合并（grid 维区分）→ 省 24 次/轮；Decode 当前每槽一次循环 launch（2 槽时 48 次/轮），改为 `grid=(2, num_active_slots)` → 省 24 次/轮 | Decode 位置参数目前是主机标量 `current_prompt_len[active_slot]`，入图需改用设备侧位置数组 |
| 4 | **KV scatter kernel（可与 RoPE 合并）** | Prefill [L272-L309](../../src/main.cpp#L272-L309)；Decode [L902-L923](../../src/main.cpp#L902-L923) | 每次 D2D 拷贝改为 1 个 kernel；decode 2 槽时 4 次/层、prefill 约 6 次/层 | 目标地址由 kernel 从 `block_table_gpu` 读取，避免主机算指针；需先做块分配前置改造 |
| 5 | **QK 逐头 GEMM → batched** | Prefill [L322-L348](../../src/main.cpp#L322-L348) | 32 次 `mublasGemmEx`/层 = 3072 次、95.419 ms（全部 prefill）；当前 GQA 比 1、K/V 维同为 2048，各头 lda/ldb/ldc 一致，可直接 `mublasGemmBatchedEx`；**省 744 次 launch/Prefill 轮** | 探针确认 batched 捕获为 1 个 graph node；应先验证工作区 PV batched 改动的正确性与 trace |
| 6 | **QKV 合并、gate+up 合并** | Prefill [L199-L261](../../src/main.cpp#L199-L261)、[L427-L466](../../src/main.cpp#L427-L466)；Decode 对应 GEMM | Q/K/V 均为 `2048×N×2048`，gate/up 均为 `8192×N×2048`，可 batched 把 3→1、2→1，省 3 次/层（约 72 次/轮） | 设备计算时间基本不变，收益在 launch 与 graph 节点数；需要常驻设备端指针数组 |
| 7 | **PagedAttention main + reduce** | [kernels.mu](../../src/kernels.mu#L456-L656) | 旧实现 600+600 次，reduce 13.782 ms；可用原子计数器让最后完成的 split 直接归并 | 只影响 `max_seq_len > 64` 的 4 分片路径；默认负载 V2 已不走该路径，优先级低 |
| 8 | **embeddingGather 直写 `hidden_state`** | Prefill [L156-L162](../../src/main.cpp#L156-L162) | 去掉 embedding 后的整块 D2D 拷贝到 `hidden_state`；后续还可把 gather 合进首层 rmsNorm | 小改动、低风险 |
| 9 | **可选大改：FlashAttention 式 prefill attention** | Prefill attention 整段 | 把 32 QK GEMM + mask + softmax + 32 PV GEMM（约 66 次 launch/层）合并，并消除 `32×L×L` 中间张量（L=512 时约 16 MB 写+读） | 工程量与数值风险最大，建议放在传输和低风险融合之后 |

不能直接融合的边界：rmsNorm→QKV、silu→down、attention→o_proj 这类跨 mublas GEMM 的算子，除非改用自定义 GEMM/epilogue；当前主要靠 batched 与 Graph 降低启动开销。

---

## 5. MUSA Graph（CUDA Graph）可行性与实测

### 5.1 本机探针实测结果

环境：MTT S4000，MUSA 5.2（`mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22`），独立探针程序，未修改工作区源码。

| 验证项 | 结果 |
|---|---|
| 显式非默认流捕获 `mublasGemmEx` | 成功，捕获为 1 个 node；重放与 eager **0/4096 元素差异**；修改输入后重放仍与 eager **0/4096 差异** |
| 捕获 `mublasGemmBatchedEx` | 成功，捕获为 **1 个 node**；重放与 eager **0/131072 差异** |
| pinned `musaMallocHost` + `musaMemcpyAsync` (H2D/D2H) 入图 | 成功（3 个 node）；修改主机缓冲后重放结果随新值变化（12→21），可动态更新状态 |
| 页锁同步 `musaMemcpy` 入图 | 调用返回成功，但**不会在重放时读取新主机数据**（保持旧值 6，预期 15），相当于被固化/未形成动态节点；用于 block table 会导致 KV 读错 |
| 捕获内 `musaMalloc` | 返回错误 900，随后 `musaStreamEndCapture` 返回 901；不可在捕获内分配 |
| 默认流捕获 | 头文件明确 `musaStreamBeginCapture` 不能在 `musaStreamLegacy` 发起，必须先创建显式流 |

启动开销探针（387 节点，对应 decode 一轮规模）：

| 场景 | Eager | Graph | 说明 |
|---|---:|---:|---|
| 387 个 GEMM + 小内核（168 个真实 BF16 GEMM） | 主机提交 1.074 ms；含同步 15.088 ms | 主机提交 0.026 ms（约 41×）；含同步 14.776 ms（约 2%） | 提交开销显著下降，但 GEMM 计算占主导时端到端增益有限 |
| 387 个纯小 kernel | 提交 0.829 ms；总 1.737 ms | 提交 0.066 ms；总 1.112 ms（约 36%） | launch/dispatch 受限时收益明显 |
| 387 节点图实例化 | — | 约 2.1 ms | 一次性成本，需计入图缓存设计 |

### 5.2 当前代码入图的阻塞点

| 阻塞点 | 现状 | 前置改造 |
|---|---|---|
| 默认流 | 所有 kernel 与 mublas 使用默认流；捕获不能在默认流发起 | 创建显式流，所有 kernel/拷贝使用该流，`mublasSetStream` 绑定 |
| 页锁同步拷贝 | decode 每层 24 KiB block table H2D；每轮 3 次小 H2D；prefill 指针数组拷贝；D2D scatter | 改 pinned + `musaMemcpyAsync`，或设备端 kernel 读 `block_table_gpu`；scatter 改 kernel |
| 捕获内分配 | 当前未提交 prefill 改动每次调用 `musaMalloc/musaFree` 三组指针数组 | 初始化时常驻分配 |
| 主机侧动态控制/形状 | decode 按槽 rope/scatter 循环（[L893-L923](../../src/main.cpp#L893-L923)）；层内 KV 块分配与 block table 主机修改；`ropeDecode` 传标量位置；`pagedAttention` 按 `max_seq_len` 选 1/4 分片（[kernels.mu](../../src/kernels.mu#L652)） | 改成设备侧索引/固定网格；按 `(num_active_slots, splits)` 分桶，默认 `BATCH_SIZE=2` 下最多 4 张 decode 图：`(1,1)/(2,1)/(1,4)/(2,4)` |
| 每轮 D2H + 主机 argmax/EOS | 整份 logits 回传后主机 argmax 并决定继续/EOS/释放槽 | 图覆盖 `embeddingGatherDecode → 24 层 → logits GEMM`（+ 可选 GPU argmax）；argmax 结果经 pinned 小缓冲异步 D2H，控制留在图外 |

### 5.3 为什么不能“先直接上 Graph”

- **会失败或产生错误结果**：默认流不能捕获；捕获内 `musaMalloc` 报错；更隐蔽的是页锁同步 `musaMemcpy` 返回成功但重放使用旧数据——如果把当前逐层 `block_table_gpu` 拷贝捕获进去，新分配物理块后图仍读旧表，KV 会读错。
- **收益会被残留同步点限制**：Graph 不能捕获页锁拷贝，若留在图外仍会逐层打断主机提交；当前最大阻塞正是每层同步 H2D（约 24 ms/轮的主机等待量级），不先清掉它，Graph 节省的约 1 ms/轮提交开销无法充分体现。
- **Graph 不减少设备计算时间**：NT/NN GEMM 占 kernel 计时的 75%，Graph 只优化主机提交与调度间隙。
- 因此顺序不是“等传输全部完成才能上 Graph”，而是先做**最小前置改造**，即可开始捕获 decode 图；GPU argmax 可先留在图外，随后再并入图内。

---

## 6. 建议实施顺序

1. **最小传输前置改造**
   - 显式流 + `mublasSetStream`；所有 kernel/拷贝绑定同一流。
   - 指针数组、pinned 状态缓冲、argmax 缓冲初始化时常驻分配。
   - KV 块分配提到层循环外；`block_table_gpu` 仅在映射变化时更新，改 pinned + `musaMemcpyAsync`；decode 小状态（last tokens / active slots / seq_lens）改 pinned 异步。
   - scatter 改设备端 kernel（从 `block_table_gpu` 读块地址），替代逐层/逐槽 D2D 拷贝；prefill 同理。
2. **低风险融合（可与第 1 步并行验证）**
   - `residualAdd + rmsNorm`、`causalMask + softmax`、prefill RoPE q/k 合并、decode RoPE 槽合并、embeddingGather 直写。
   - 验证工作区已有的 PV batched 改动（token 一致性 + trace），再按同样模式把 prefill QK 32 次逐头 GEMM 改成 `mublasGemmBatchedEx`。
3. **捕获 decode Graph**
   - 按 `(num_active_slots, splits)` 建最多 4 张图；图内使用静态设备侧状态缓冲，重放前通过 pinned 异步拷贝更新状态。
   - 图覆盖到 logits GEMM（可加 GPU argmax）；小结果异步 D2H 后由主机做 EOS/释放/下一轮调度判断。
   - Prefill 长度可变（默认 37/34/33/34），可先保持 eager，或按长度分桶/缓存图。
4. **GPU argmax（独立收益项）**
   - prefill 只对最后 token 求 argmax，decode 对每槽求 argmax，只回传 token id；可先在图外实现，验证后再并入图内。
5. **后续可选**
   - `num_active_slots` 固定后，可考虑 QKV/gate+up 合并为 batched GEMM、PagedAttention reduce 融合（长序列路径）、FlashAttention 式 prefill attention。
   - 多流仅在引入连续批处理/跨请求重叠时再评估。

---

## 7. 正确性与验证边界

- **数值一致性**：`residualAdd + rmsNorm` 融合需保持 BF16 舍入顺序；批量化 GEMM 可能改变库内部算法，需验证 48 个输出 token ID 与打印分数；pinned 异步拷贝/Graph 重放需与 eager 输出对比。
- **时间线口径**：`inference-timeline.md` 为优化前快照，且带采集开销；后续收益必须用无探针端到端测试与新的 MSYS/MCU 采集分别确认，不能直接相减跨运行数字。
- **Graph 探针范围**：仅验证了显式流捕获、`mublasGemmEx`/`mublasGemmBatchedEx`、自定义 kernel、pinned H2D/D2H 节点以及页锁 memcpy/捕获内分配的约束；未覆盖完整引擎捕获与多图切换，需在真实 decode 链路上复测。
