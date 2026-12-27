# MTT S4000：RMSNorm 与 Paged Attention 的 MCU 瓶颈分析

**建议首先优化 Decode 的 RMSNorm 归约路径。** 在这次双 Token 样本里，RMSNorm 只启动了 2 个线程块，每个块仍需完成 2048 个元素的归一化和 12 次块级同步。相比 37 个 Token 的 Prefill，工作量降至约 1/18.5，单次延迟却从 36.62 µs 变为 37.46 µs。减小单个块的归约延迟比单纯追求更高吞吐率更值得先验证。

Paged Attention 的信号不同：MP 计算吞吐率为 73.15%，L1 命中率仅 5.34%。前者提示应检查点积归约和在线 Softmax 的计算依赖，后者提示应检查 KV 数据复用。**现有报告不能证明计算单元或显存带宽已饱和。**

## 1. 样本和原始证据

本报告整理已有的三次 Moore Perf Compute（MCU）采集，没有重新运行或改写原始数据。硬件为 MTT S4000，56 个 MP、28 个 MPX，驱动 5.2.0-server，MCU 1.3.0-85bf41325。模型为 SmolLM2-1.7B-Instruct，使用项目默认推理负载。三个样本均来自 Device 0、Context 1、Stream 0。

|简称|采样位置|日志中的调用编号|原始报告|文本输出|
|---|---|---:|---|---|
|R-P|首个 Prefill RMSNorm|47|[rmsNormKernel_prefill.mcu-rep](./rmsNormKernel_prefill.mcu-rep)|[rmsNormKernel_prefill.log](./rmsNormKernel_prefill.log#L183-L222)|
|R-D|跳过前 98 次匹配，取第一次 Decode RMSNorm|4190|[rmsNormKernel_decode.mcu-rep](./rmsNormKernel_decode.mcu-rep)|[rmsNormKernel_decode.log](./rmsNormKernel_decode.log#L183-L222)|
|A-D|第一次 Decode Paged Attention 主核，不含后续 Reduce|4201|[pagedAttentionKernel_decode.mcu-rep](./pagedAttentionKernel_decode.mcu-rep)|[pagedAttentionKernel_decode.log](./pagedAttentionKernel_decode.log#L183-L222)|

每份报告均命中一个目标启动，内部 `counter_datas` 表各有 252 条记录。**252 是计数器记录数，不是 252 个独立样本。** 本文中的“实测”表示 MCU 输出；“推导”表示根据计数器或源码计算；“待验证”表示还需要控制变量才能确定因果关系。

### 1.1 为什么选这两个 kernel

[完整推理时间线](../../MSYS/inference-timeline.md)使用 MSYS 观察提交顺序，另用同流 MUSA Event 统计各类 kernel 的累计耗时。下表取自该次 Event 运行，分母为 17,223 次启动的计时间隔总和 915.629 ms，不含拷贝。

|Kernel|累计排名|调用数|累计 ms|占比|均值 µs|P50 µs|P95 µs|Prefill / Decode 累计 ms|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|`rmsNormKernel`|3|1421|82.722|9.034%|58.21|54.19|87.12|11.389 / 71.333|
|`pagedAttentionKernel`|4|600|48.999|5.351%|81.67|79.62|94.79|0 / 48.999|
|`pagedAttentionReduceKernel`|8|600|13.782|1.505%|22.97|22.81|23.66|0 / 13.782|

- 两个目标主核合计 **131.721 ms，占 Event 总和约 14.39%**。其中 RMSNorm 约 86.2% 的时间出现在 Decode。
- Attention 主核和单独的 Reduce 加起来是 62.781 ms。调整 KV 分片时必须同时观察这两项，否则可能只是把工作从主核挪到了合并阶段。
- Event 统计跨层、跨轮次、跨形状，还可能包含提交与插桩开销。MCU 用应用重放采集特定启动。不能用本次 21.79 µs 乘以 600 估算 Attention 总耗时，也不能将其与 Event 均值 81.67 µs 的差额解释为优化收益。

## 2. 三份 MCU 报告逐项对比

### 2.1 执行与访存指标

|MCU 指标|R-P：Prefill|R-D：Decode|A-D：Decode|
|---|---:|---:|---:|
|Duration|36.62 µs|37.46 µs|21.79 µs|
|Compute (MP) Throughput|54.52%|18.21%|73.15%|
|L1 Cache Throughput|27.27%|9.13%|36.58%|
|L1 Cache Hit Rate|41.37%|44.32%|5.34%|
|Mem Pipes Busy|1.96%|0.26%|3.70%|
|Elapsed Cycles|58,595|59,934|34,861|
|MP Active Cycles|52,190|52,868|27,756|
|MP Frequency|1.60 GHz|1.60 GHz|1.60 GHz|

### 2.2 启动配置与资源

|MCU 指标|R-P|R-D|A-D|
|---|---:|---:|---:|
|Grid 维度 `(x,y,z)`|`(37,1,1)`|`(2,1,1)`|`(2,32,4)`|
|Grid Size（线程块数量）|37|2|256|
|Block Size（每块线程数）|1024|1024|128|
|总线程数|37,888|2,048|32,768|
|Registers Per Thread|36|36|56|
|Static Shared Memory Per Block|4,116 B|4,116 B|1,076 B|
|Dynamic Shared Memory Per Block|0|0|0|
|Waves Per MP|0.11|0.01|0.10|
|MP / MPX 数量|56 / 28|56 / 28|56 / 28|

### 2.3 指标如何解读

|指标|能回答的问题|不能直接推断的结论|
|---|---|---|
|Duration、Elapsed Cycles|这一启动耗时和经历的周期数；按约 1.60 GHz 可交叉检查数量级|不是整轮 Decode 时间，也不代表主线程的等待时间|
|Compute (MP) Throughput|MCU 报告的计算侧相对吞吐水平|不是全卡活跃 MP 比例，也不是实际 FLOPS 除以理论 BF16 峰值|
|MP Active Cycles|有活动的周期规模|不能将其除以 Elapsed Cycles 当作全卡占用率|
|Waves Per MP|当前网格相对并发容量的规模|0.01 不等于实测 occupancy 为 1%；也不说明剩余容量能被同一请求直接利用|
|L1 Cache Hit Rate|在所统计的 L1 请求中，命中的比例|未命中可能由更低层缓存服务，不等于全部访问显存|
|L1 Cache Throughput、Mem Pipes Busy|L1 通路和访存管线的工作强度|不是显存带宽利用率；管线忙碌率低也不能排除在等数据|
|Registers Per Thread|单线程的寄存器分配规模|仅凭 56 个寄存器不能断定发生溢出或寄存器限制了驻留数|

三份默认报告没有直接给出显存读写带宽、逐类停顿周期或实际驻留 Warp 数。因此下面区分了可直接确认的结构限制和仍需验证的性能原因。

## 3. RMSNorm：为什么处理 2 个 Token 并没有比 37 个更快

### 3.1 一个线程块负责一整行

对应[归一化实现及启动配置](../../../src/kernels.mu#L55-L86)。每个 Token 有 2048 个 BF16 元素。对一行输入 `x` 和权重 `w`，目标计算为：

```text
S = sum(x[j]²), j = 0 ... 2047
r = sqrt(S / 2048 + 1e-5)
y[j] = (x[j] / r) × w[j]
```

调用配置是 `<<<num_tokens, 1024>>>`。线程 `t` 读取第 `t` 和 `t + 1024` 个元素，转为浮点数并生成平方和。1024 个部分和写入共享内存，经过树形归约得到 `S`。线程 0 计算分母，其他线程等结果可见后各写回两个 BF16 输出。

### 3.2 直接证据：横向并行度不足

|推导项|Prefill|Decode|
|---|---:|---:|
|行数 / 线程块数|37|2|
|归一化元素数|75,776|4,096|
|按每块驻留于一个 MP 估算的同时覆盖上限|37 / 56 ≈ 66.07%|2 / 56 ≈ 3.57%|
|单次延迟除以 Token 数|0.99 µs/Token|18.73 µs/Token|

覆盖上限是根据网格形状计算的，不是 MCU 的实测 MP 活跃比例。每 Token 数值是批量摊销成本，不表示一个 Token 独立请求的端到端延迟。

两个样本的每块任务相同，只有块数不同。37 个块和 2 个块都有机会在同一批次并行执行，因此减少 Token 数未必缩短单个块的关键路径。实测延迟相差 0.84 µs，约 2.3%；只有一次采样，不能据此认为 Decode 稳定地比 Prefill 慢。更可靠的观察是：**工作量相差 18.5 倍，延迟仍在同一量级。**

### 3.3 归约与同步成本从哪里来

[归约循环](../../../src/kernels.mu#L61-L79)从步长 1 开始，每轮翻倍。仅 `threadIdx.x % (2 × 步长) == 0` 的线程做加法，其他线程仍须到达块级屏障。

|轮次|步长|每块做加法的线程数|占 1024 个线程的比例|
|---:|---:|---:|---:|
|1|1|512|50%|
|2|2|256|25%|
|3|4|128|12.5%|
|4|8|64|6.25%|
|5|16|32|3.125%|
|6|32|16|1.563%|
|7|64|8|0.781%|
|8|128|4|0.391%|
|9|256|2|0.195%|
|10|512|1|0.098%|

每块执行 1023 次合并加法。源码中有 1 次部分和写入后的同步、10 次循环同步和 1 次分母计算后的同步，共 **12 次块级屏障**。最后几轮只有少量线程贡献加法，但所有线程都需要等到最终缩放因子可用。

这张表描述的是算法参与度，不是硬件利用率。屏障的确切耗时、分支代价以及编译器对取模的优化效果未由默认报告测出。因而可以确认同步次数多，不能声称同步占用了某个确定百分比。

### 3.4 为什么不直接判为显存带宽瓶颈

单行输入、权重、输出各 2048 × 2 B = 4 KiB。若各读写一次，逻辑访问量为 12 KiB/行；Decode 双行约 24 KiB。权重可跨行复用，输入在归约和输出表达式中多次出现，实际加载次数还受寄存器保留、编译优化和缓存影响。逻辑字节数不能视作显存传输字节数。

Decode 的 L1 吞吐率为 9.13%，Mem Pipes Busy 只有 0.26%，网格也只有两个块。第一步更应验证块内归约和延迟，而不是直接按“RMSNorm 算术强度低”将其定义为显存带宽受限。

### 3.5 推荐实验顺序

|优先级|只改变什么|预期解决的问题|验收与风险|
|---|---|---|---|
|P0|先保持 1024 线程，用 Warp 内 Shuffle 归约，再合并各 Warp 的部分和|减少共享内存往返和块级屏障|核查 Warp 宽度、掩码和跨 Warp 可见性；比较同一形状的 P50、P95|
|P0|在新归约上分别测 512、256 线程，每线程处理 4、8 个元素|把更多工作移到线程内，减少跨线程合并|不能只改启动参数；必须覆盖全部 2048 个元素，观察寄存器数是否上升|
|P1|单独测试一次求倒数平方根再乘权重与输入|避免每个元素重复做除法|对比 BF16 输出及高精度参考，注意运算顺序和舍入差异|
|P1|仅在数据依赖允许的位置融合 Residual 与 RMSNorm|减少一次提交以及中间读写|确认残差是否有其他消费者，保留需要的中间值，比较两个原始核的合计时间|
|P1|按 Token 数选择小批量和大批量实现|减少 Decode 延迟而不损害 Prefill 吞吐|在多种行数下测交叉点，不以单个样本固定阈值|

**减少每块线程数不等于增加块数。** 只要映射仍为一行一块，双 Token 仍只有两个块。若要尝试跨块拆分一行，应把额外的部分和写回、跨块合并和二次启动一起计时。对 2048 元素的小行，新增成本可能超过收益。

## 4. Paged Attention：计算依赖与 KV 访问如何区分

### 4.1 从网格还原本次工作分配

[索引和分片代码](../../../src/kernels.mu#L449-L479)将 `blockIdx.x` 映射到活动槽位，`y` 映射到 Query Head，`z` 映射到 KV 分片。样本网格 `(2,32,4)` 对应 2 个活动槽位、每槽 32 个 Query Head、每头 4 个分片，共 256 个线程块。

每块 128 线程，源码按 4 组 32 线程组织。`HEAD_DIM = 64`，每个线程处理维度 `t` 和 `t+32`。每组一次处理两个 Token，4 组的 tile 步长共 8 个 Token。加载首个 tile 后，循环预取下一组 K/V，并等待当前计算完成后复用寄存器。

分片的工作量由有效序列长度决定：

```text
页数 = ceil(序列长度 / 每页 Token 数)
每片页数 = ceil(页数 / 4)
起始页 = 分片编号 × 每片页数
结束页 = min(起始页 + 每片页数, 页数)
```

假设只有两页，则四个分片中最多两个有有效页。其余分片仍有启动和处理部分结果的成本。这是用于解释负载不均的例子，**并非本次样本实测有两页**。本报告没有记录每个槽位的实际序列长度，不能据 256 个块推断 256 个块都承担同样的工作。

### 4.2 点积与在线 Softmax 的依赖链

[点积与累积循环](../../../src/kernels.mu#L521-L555)中，每个有效 Token 先由每线程计算两个维度的乘积和，再经过 5 级 Shuffle 加法，最后广播点积并缩放。随后更新在线 Softmax 状态：

```text
m_new = max(m_old, score)
a = exp(m_old - m_new)
b = exp(score - m_new)
d_new = d_old × a + b
acc_new = acc_old × a + b × V
```

这里 `m` 是当前最大分数，`d` 是归一化分母，`acc` 是未归一化的加权值向量。源码中每次有效更新包含两处 `expf` 调用；这不等于编译后一定执行两条特定硬件指令。

- **同一 Token 内**：后一级 Shuffle 依赖上一级加法，最终分数就绪后才能更新最大值与指数项。
- **相邻 Token 间**：下一步需要前一步的最大值、分母和累积向量。预取下一块 K/V 可以覆盖一部分访存延迟，但不能自动消除这条计算依赖。
- **分片间**：不同分片可以独立工作，之后要合并各自的部分结果。因此增加分片既可能提高并行度，也可能增加空分片和合并开销。

MP 吞吐率 73.15% 是优先检查计算路径的理由，但不能仅凭它判断是 Shuffle、指数运算还是其他算术操作最慢。需要保持 KV 访问模式不变，单独改变归约或状态更新方式才能区分。

### 4.3 L1 命中率 5.34% 意味着什么

[KV 页地址计算和加载](../../../src/kernels.mu#L476-L500)先通过页表得到物理页，再由 KV Head、Token 偏移和线程编号定位 K/V。对同一 Query Head 的一个有效历史 Token，K、V 各有 64 个 BF16 元素，逻辑读取量为 `2 × 64 × 2 = 256 B`，不含 Query、页表和中间结果。

GQA 通过 `q_head_id / GQA_Q_TO_K_RATIO` 将多个 Query Head 映射到同一个 KV Head。当前按 Query Head 分块，多个线程块可能读取相同的 KV 数据。是否会变成重复显存读取，要看缓存层次、并发调度和实际地址分布。

低 L1 命中率可能是流式访问导致的正常现象，也可能说明存在跨头复用机会。Mem Pipes Busy 仅 3.70% 并不能排除少量高延迟访存拖慢依赖链。**需要额外证据才能区分带宽不足、延迟暴露与计算依赖。**

### 4.4 对照实验及判读

|优先级|实验|保持不变的条件|若观察到什么，支持何种判断|
|---|---|---|---|
|P0|对比每 Token 在线更新与 tile 内分组后合并|相同 Q/K/V、序列长度、页映射、分片数|主核更快且访问规模相近，支持状态更新依赖是重要成本|
|P0|将 `TILE_TOKENS` 分别设置为 1、2、4|每次仅调 tile，固定其余布局|较大 tile 若变慢并伴随寄存器增长，检查预取收益是否被资源压力抵消|
|P0|按短、中、长序列分别比较 1、2、4 个 KV 分片|同一批请求与页表，正确调整部分结果布局和合并逻辑|短序列少分片更快，支持空片或合并开销假设；以主核加 Reduce 为准|
|P1|测试同一 KV Head 的多个 Query Head 共同加载 K/V|总有效 Token 和计算结果一致|若读取流量与耗时同时下降，支持 KV 重复加载是重要成本|
|P1|对比连续与打散的物理页布局|逻辑序列与数值完全相同|打散显著变慢时检查页访问局部性；不能仅以 L1 命中率做验收|
|P2|最后单独对比快速指数实现|输入和累积顺序相同|必须同时报告最大误差、长序列稳定性与延迟；不以牺牲精度默认换速度|

分组 Softmax 合并时不能直接相加不同分片的分母和累积向量。应先统一到新最大值，再按指数差重缩放。空片应作为无贡献项处理，避免两个负无穷相减产生 NaN。

## 5. 结论强度与优化优先级

|问题|已确认|仍待验证|建议先做|
|---|---|---|---|
|RMSNorm Decode|2 块、1024 线程/块、12 次源码级屏障；网格覆盖受限|屏障和归约各占多少延迟|保持线程数不变，先替换归约|
|RMSNorm Prefill|37 块，单块工作与 Decode 相同|增大批量后是否转为带宽受限|以 37 行和更大行数做回归|
|Paged Attention Decode|256 块，MP 吞吐 73.15%，存在递推依赖，L1 命中 5.34%|计算、KV 延迟和空片的相对贡献|先按序列长度拆分，再比较分片数与 tile|

**为什么先改 RMSNorm？** 它在原始 Event 统计中耗时更高，归约和网格限制也能直接从源码与启动形状验证。以原有 Event 时间为固定预算，若仅将 Decode RMSNorm 耗时减半，理论上节省 `71.333 / 2 ≈ 35.67 ms`，约为 Event 总和的 3.90%。这是确定实验优先级的假设，不是端到端提速承诺。

## 6. 可复现采集步骤

以下在项目根目录执行。输出进入新的临时目录，不覆盖本目录已有基线。`-k` 按函数名过滤，`-s` 跳过匹配的启动，`-c 1` 采集一个匹配项，`-o` 给出输出前缀。应用重放期间应保持相同输入、调度顺序和设备负载。

```bash
set -eo pipefail
D=$(mktemp -d)
ENGINE=./build/tiny-vllm
MODEL=models/SmolLM2-1.7B-Instruct
mcu --version
mthreads-gmi

mcu -k rmsNormKernel -s 0 -c 1 -o "$D/rmsNormKernel_prefill" \
    "$ENGINE" "$MODEL" 2>&1 | tee "$D/rmsNormKernel_prefill.log"

mcu -k rmsNormKernel -s 98 -c 1 -o "$D/rmsNormKernel_decode" \
    "$ENGINE" "$MODEL" 2>&1 | tee "$D/rmsNormKernel_decode.log"

mcu -k pagedAttentionKernel -s 0 -c 1 -o "$D/pagedAttentionKernel_decode" \
    "$ENGINE" "$MODEL" 2>&1 | tee "$D/pagedAttentionKernel_decode.log"

printf '复测结果目录：%s\n' "$D"
```

**不要把 98 当成固定模型参数。** 本次时间线中首次 Decode 之前有两轮 Prefill，每轮匹配 49 次 RMSNorm。若调整请求、层数、算子融合或调度，先重新统计首次 `embeddingGatherKernelDecode` 前的 RMSNorm 次数，再核对日志中的网格和调用位置。

### 6.1 验证报告有效性

先检查日志是否出现目标函数、预期网格和非空指标。仅有 `Capture finished` 不能保证采集成功。下列只读查询适用于本次 MCU 版本的 SQLite 报告格式，路径默认指向上一步的复测目录。

```bash
python - "$D" <<'PY'
from pathlib import Path
import sqlite3, sys

root = Path(sys.argv[1]).resolve()
for stem in ('rmsNormKernel_prefill', 'rmsNormKernel_decode', 'pagedAttentionKernel_decode'):
    path = root / (stem + '.mcu-rep')
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        names = [row[0] for row in db.execute('SELECT name FROM kernel_info')]
        rows, size = db.execute('SELECT COUNT(*), SUM(length(counter_data)) FROM counter_datas').fetchone()
        assert len(names) == 1 and names[0].split('(')[0] == stem.split('_')[0], names
        assert rows and size, path
        print(stem, names[0], rows, size)
PY
```

本次三份基线的计数器数据长度之和分别为 R-P 71,858 B、R-D 30,505 B、A-D 81,835 B。长度可随输入与工具版本变化，不是性能分数，也不要求复测时逐字节相等。

### 6.2 优化后的验收清单

1. **固定输入。** 记录编译选项、模型、活跃槽位、每槽有效长度、页大小、分片数和设备频率。避免多个 profiler 同时工作。
2. **先验算。** RMSNorm 覆盖全零、小值、大幅值和随机输入；Attention 覆盖单页、跨页边界、尾页不满、空片以及不同序列长度混批。与可信高精度实现比较最大绝对误差、相对误差和 NaN/Inf；接近零的结果不能只看相对误差。
3. **分形状计时。** 至少覆盖本次 2 行和 37 行 RMSNorm；Attention 固定批量后分别测不同序列长度。预热后多次重复，记录样本数、P50、P95 和波动，不能用单次最好结果比较。
4. **用 MCU 解释变化。** 检查是否仍采到目标阶段；对比 Duration、周期、网格、寄存器及缓存指标。先用 `mcu --list-metrics` 核对 `mp_22` 支持项，不假设其他架构的计数器可用。
5. **检查整体收益。** 同样方法重测 Event 累计排名和调用数。融合后按功能区间对比，Attention 同时计入 Reduce。最后关闭 MCU、MSYS 和 Event 探针，复测首 Token 延迟、Decode 每轮延迟与输出吞吐，并核对生成结果。

最终验收以数值正确、目标形状延迟稳定下降且端到端无回退为准。更高的吞吐率或缓存命中率本身不是优化成功的充分条件。
