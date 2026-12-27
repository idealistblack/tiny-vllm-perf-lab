# MTT S4000 推理优化前基线 · 2026-12-22

**当前 MUSA 移植版，非原 CUDA 版。** 四请求独立进程总耗时中位数 **4.105 s**，首条输出后聚合速度 **58.32 token/s**。比较优化前后速度请以无探针结果为准。下方 Event 表用于定位热点，不是硬件指令级耗时。

## 版本和工作区

- `main` / `origin/main` 为 `ef50761`，`musa` HEAD 为 `4cd5735`（Port tiny-vllm to MUSA）。`git diff --stat main HEAD` 涉及 6 个路径：[main.cpp](../src/main.cpp) 改用 MUSA runtime、muBLAS 和 `__mt_bfloat16`；原 CUDA kernel 实现和声明迁至 [kernels.mu](../src/kernels.mu) 和 [kernels.muh](../src/kernels.muh)；[musa_compat.h](../src/musa_compat.h) 替换 CUDA/HIP 兼容头，保留 HIP 条件分支。主要为后端替换，原有连续批处理、分页 KV 和 Split-KV 归约已在基线中。构建、Nsight 脚本未随该提交更新，本次直接用 mcc 编译。
- 采集前唯一已跟踪的未提交修改是 [batching_test_tokens.py](../python/batching_test_tokens.py)（+4/-2）：聊天和批量模式从模板返回值取 `input_ids` 并转为 Python 整数。未重新生成输入。未跟踪目录为 `include_cuda_backup/`、`src_cuda_backup/`、`models/`、`results/`。未使用旧二进制或历史分析报告，也未修改引擎。
- 单卡 MTT S4000，驱动 5.2.0-server，管理工具显示 49152 MiB、PCIe x16，启动前无其他 GPU 进程；程序报告能力 2.2、56 SM。MUSA Toolkit / mcc 5.2.0，muBLAS 1.13.0，Python 3.10.12。
- SmolLM2-1.7B-Instruct，BF16、GEMM FP32 计算，24 层，batch 上限 2。现有 4 条 prompt 长度 37/34/33/34，EOS ID 2。4 次 prefill、25 次批量 decode，共打印 48 个 token（含首 token 和 EOS）。仅核对重复性，未与参考模型验证精度。
- 输入 SHA256：`3056738ebf70d69eb741cc8241b0d1e1f4e2b4ea7855041fd39acbb7fab64667`；权重 SHA256：`f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8`。

## 无探针性能

每次启动新进程，包含初始化、加载、生成、打印、退出，不含 Python 分词；未清空 OS 页缓存。用 Python `time.perf_counter()` 包围 `subprocess.check_output`，先预热一次（4.146 s），再测五次：4.104629、4.188597、4.166942、4.099819、4.100755 s。按中位数折算端到端 **11.69 token/s**。六次及 Event 采集 stdout SHA256 均为 `290944217162d8df680bf4c59f978144142032b0807bbb67a00c95e6b4e6194f`（含设备信息）。

另用 `Popen(stdout=PIPE)` 按行读取 `Output token:`，从创建进程前计时。首条输出为整个进程的 TTFT，不是每请求平均值；首末之间仍有其他请求 prefill、CPU argmax 与输出，不能视为纯 decode。

|轮次|首条输出 s|末条输出 s|47 / 首末间隔 (token/s)|
|---|---:|---:|---:|
|1|3.3622|4.1677|58.35|
|2|3.3156|4.1349|57.36|
|3|3.2776|4.0835|58.32|

## 控制变量 Benchmark：模型已加载，固定输出长度

**对照组：输入 128、每请求输出 64、活跃请求数 1。** 在同一张 S4000 上复用已加载模型，每次只改变一个变量。共 8 组，不是全因子测试。以下不含进程启动、分词和模型加载，不能与上文的 4.105 s 或 58.32 token/s 直接比较。

|改变项|输入 L|输出 O|批量 B|首个 TTFT ms|整批 Prefill ms|Decode ms|TPOT ms|整批总耗时 ms|聚合输出 token/s|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|对照|128|64|1|71.97|71.97|1623.78|25.77|1694.56|37.77|
|输入|32|64|1|52.11|52.11|1609.67|25.55|1663.53|38.47|
|输入|64|64|1|58.30|58.30|1610.11|25.56|1668.41|38.36|
|输入|256|64|1|99.80|99.80|1624.16|25.78|1723.72|37.13|
|输入|512|64|1|185.43|185.43|1650.59|26.20|1834.13|34.89|
|输出|128|32|1|70.80|70.80|794.29|25.62|866.23|36.94|
|输出|128|128|1|72.21|72.21|3247.56|25.57|3315.93|38.60|
|批量|128|64|2|72.21|143.57|1688.36|26.80|1831.93|69.87|

### 如何解读

- **输入变长主要影响首 token**：32 → 512 时，TTFT 从 52.11 增至 185.43 ms（3.56 倍），TPOT 从 25.55 增至 26.20 ms（约 +2.5%）。这只覆盖当前引擎支持的输入长度，不外推到更长上下文。
- **输出变长主要增加 Decode 时间**：输出 32 → 128 时，Decode 从 794.29 增至 3247.56 ms，三档 TPOT 在 25.57–25.77 ms 之间。聚合吞吐略升主要是因为 Prefill 成本被更多输出分摊。
- **批量提高吞吐，但第二条请求等待更久**：B=2 相比 B=1 吞吐提升约 **85%**，整批耗时增加约 8.1%。两个请求同时入队，串行 Prefill 使两个槽位的 TTFT 分别为 **72.21 / 143.57 ms**，之后才合批 Decode。TPOT 只统计合批阶段，不含第一条请求等待第二条 Prefill 的时间。
- **显存**：另一次完整运行中，预热后各组 `mthreads-gmi` 设备已用显存采样峰值均为 **5,480 MiB**（采样间隔为命令耗时加 80 ms，每组 25–95 个样本）。引擎按固定上限预分配缓存，改变活跃数不改变编译容量。计时运行每轮结束的 `musaMemGetInfo` 总量减空闲为 7,752.91 MiB，两个接口口径不同，后者不是进程峰值。采样可能漏掉瞬时峰值。

### 复测条件与计时边界

1. 同上文提交、模型及编译参数。临时复制 [main.cpp](../src/main.cpp)，仅在副本中增加固定长度控制、重复循环和主机计时；用副本替换下方编译命令里的 `src/main.cpp` 并加 `-Isrc`，不挂载 Event 探针。保留原有 kernel、CPU argmax 和逐 token 输出，stdout 接管道。下文原版复测命令仍针对四请求自然 EOS 负载。
2. 使用原 `prompts.json` 第一条 37 个 ID，按 `ids[j] = seed[j % 37]` 截取或循环至 L，同批 B 条内容相同。按 `(L,O,B)` 升序遍历表中组合。编译时 `BATCH_SIZE=2` 不变；只改变同时入队数。忽略 EOS，各槽位从 Prefill 首 token 计数，到 O 个时释放。该合成负载只测速度，不验证回答质量。
3. 在同一进程内每组预热 1 次、正式计时 3 次。每轮重建队列、清空生成记录、恢复空闲块次序；轮末检查每槽位输出数、设备同步状态和全部 KV 块归还。共 32 轮、2,432 个输出，检查通过。表中每列独立取三次中位数，因此阶段之和不一定等于总耗时。对照组总耗时范围 1693.77–1697.83 ms。
4. 用 `steady_clock` 在设备同步后、首个 Prefill 前起表。首个 TTFT 截至第一槽 Prefill 返回；整批 Prefill 截至所有槽位完成首 token。整批总耗时截至最后一个 token 打印后，不计最后的槽位清理和轮末检查。Decode = 总耗时 − 整批 Prefill；TPOT = Decode / (O − 1)，每步每条活跃请求各生成一个 token；聚合输出吞吐 = B × O / 总秒数。

## 拷贝：单次独立 Event 运行

|方向|次数|字节|Event 总 ms|均值 µs|P50 µs|P95 µs|主机 API 总 ms|
|---|---:|---:|---:|---:|---:|---:|---:|
|CPU → GPU|691|3,438,744,760|808.982|1170.740|95.307|105.367|1805.646|
|其中：权重上传|1|3,422,752,768|738.205|738205.438|738205.438|738205.438|—|
|其中：其余 H2D|690|15,991,992|70.776|102.574|95.307|105.223|—|
|GPU → CPU|29|17,891,328|7.774|268.063|185.945|417.291|118.469|
|GPU → GPU|2692|36,347,904|329.410|122.366|120.703|138.857|8.146|

CPU↔GPU Event 合计 **816.756 ms**，扣除权重约 **78.55 ms**。主机列仅计真实 `musaMemcpy` 调用的墙钟时间，可能等待之前排队的计算；Event 是默认流上前后标记间隔，可能包含主机提交空隙、运行时及标记开销，不等于纯 DMA 时间。两列不可相加，亦不据此推算 PCIe 峰值。D2D 不经过主机内存。

## 全部 kernel：同次 Event 运行

按设备符号聚合，去除 C++ 参数；相同符号合并不同形状及阶段。P50 为中位数，P95 取升序零基下标 floor(0.95 × N)。共 **17,223** 次，累计 **922.139 ms**。小样本如 4 次 embedding 的 P95 即最大值。

|kernel|次数|总 ms|均值 µs|P50 µs|P95 µs|
|---|---:|---:|---:|---:|---:|
|gemmex_nt_128_128x64_bf16_epilogue_qy2|7973|600.009|75.255|71.918|201.970|
|gemmex_nn_128_128x64_bf16_epilogue_qy2|3072|94.910|30.895|29.746|41.719|
|rmsNormKernel|1421|81.370|57.263|54.062|86.853|
|pagedAttentionKernel|600|53.157|88.595|88.385|93.291|
|residualKernel|1392|25.847|18.568|17.033|18.144|
|siluKernel|696|20.265|29.116|28.944|29.746|
|ropeKernelDecode|1056|18.227|17.260|17.259|17.815|
|pagedAttentionReduceKernel|600|14.104|23.507|23.225|23.883|
|softmaxKernel|96|5.218|54.357|52.817|59.637|
|ropeKernel_llama3|192|3.821|19.903|19.450|20.222|
|embeddingGatherKernelDecode|25|2.060|82.398|71.794|74.283|
|causalMaskKernel|96|1.794|18.690|17.815|18.000|
|embeddingGatherKernel|4|1.356|338.966|59.277|1182.096|

每次启动在原流记录前后 Event，回传后批量读取。**插桩会改变排队和同步行为**，短 kernel 和小拷贝尤其敏感；累计值不可代入无探针墙钟时间。次数与独立 msys Runtime trace 一致，但并不验证时间戳精度。

## 工具验证与后续优先级

- `nsys`、`ncu` 不在 PATH。NVIDIA Nsight Systems 的 CUDA GPU 时间线与 Nsight Compute 的 NVIDIA 硬件指标不能直接用于 S4000 的 MUSA kernel；通用 CPU 跟踪也不能替代 GPU 采集。
- Moore Perf System `msys` 1.7.1：可录制、导出 JSON。`-t musa` 下 `musaLaunchKernel` 17,223 次、主机累计 170.225 ms，`musaMemcpy` 3,412 次、主机累计 2801.832 ms。与 Event 是不同运行。默认和显式跟踪均警告 mt-perf 硬件事件未按时返回，仅 688 条 H2D 硬件记录，故不使用其 GPU 耗时。
- Moore Perf Compute `mcu` 1.3.0：已安装，单 kernel 实测报 `No mtgpu device found under /dev/`、`MUPTI_ERROR_INVALID_DEVICE`，没有采到计数器。环境可见 `/dev/mtgpu.5`，普通推理正常，沙箱外重试仍失败。建议在宿主机核对设备映射、性能计数器权限和工具与驱动兼容性；当前不能判断实际占用率、带宽饱和度。`mthreads-gmi` 2.4.2 可查设备、显存及利用率。
- **优化验证顺序**：两种 GEMM 合占 kernel Event 时间 75.36%，先按形状拆分，再对比投影合并；[KV 写入和块表](../src/main.cpp#L881-L908) 每层逐槽 D2D、全量 H2D，可试批量 scatter 和仅在映射变化时更新。另测 [prefill](../src/main.cpp#L528) 只取最后位置与 [decode](../src/main.cpp#L1026-L1044) GPU argmax，避免整份 logits 回传。冷启动另看权重加载。以上均为待验证方向，不是已实现收益。

## 复测（仓库根目录）

```bash
D=$(mktemp -d)
M=models/SmolLM2-1.7B-Instruct
mcc -O3 -std=c++17 --cuda-gpu-arch=mp_22 -Iinclude -x musa src/main.cpp src/kernels.mu -L/usr/local/musa/lib -lmublas -lmusart -o "$D/engine"
python - "$D/engine" "$M" <<'PY'
import subprocess, sys, time, hashlib
for i in range(6):
    t = time.perf_counter()
    out = subprocess.check_output(sys.argv[1:])
    print(i, time.perf_counter()-t, out.count(b'Output token:'), hashlib.sha256(out).hexdigest())
for _ in range(3):
    t = time.perf_counter()
    p = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE)
    a = [time.perf_counter()-t for l in p.stdout if l.startswith(b'Output token:')]
    assert p.wait() == 0
    print(a[0], a[-1], (len(a)-1)/(a[-1]-a[0]))
PY
msys profile -t musa -o "$D/full" "$D/engine" "$M"
msys export -o "$D/full" "$D/full.msys-rep"
mcu -c 1 -o "$D/sample" "$D/engine" "$M"
```

将下段保存至上述临时目录的 `probe.cpp`。仅用于当前单主机线程、默认流拷贝工作负载；每批最多 4096 个操作，末尾依赖程序的设备同步。探针进程退出时回收事件。

```cpp
#include <musa_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
using Clock=std::chrono::steady_clock;
void ck(musaError_t r){if(r){fprintf(stderr,"%s\n",musaGetErrorString(r));abort();}}
struct E{musaEvent_t a,b;const void*f;int k;size_t n;double cpu;};
static E q[4096];static int count;
E& start(musaStream_t s,const void*f,int k,size_t n){
    if(count==4096)abort();auto &e=q[count++];
    if(!e.a){ck(musaEventCreate(&e.a));ck(musaEventCreate(&e.b));}
    e.f=f;e.k=k;e.n=n;ck(musaEventRecord(e.a,s));return e;
}
void drain(){
    for(int i=0;i<count;i++){
        auto&e=q[i];float ms;ck(musaEventSynchronize(e.b));
        ck(musaEventElapsedTime(&ms,e.a,e.b));const char*name="copy";
        if(e.f)ck(musaFuncGetName(&name,e.f));
        fprintf(stderr,"%d %zu %.6f %.3f %s\n",e.k,e.n,ms*1000,e.cpu,name);
    }
    count=0;
}
extern "C" musaError_t musaLaunchKernel(const void*f,dim3 g,dim3 b,void**args,size_t m,musaStream_t s){
    static auto fn=(musaError_t(*)(const void*,dim3,dim3,void**,size_t,musaStream_t))dlsym(RTLD_NEXT,"musaLaunchKernel");
    auto &e=start(s,f,0,0);ck(fn(f,g,b,args,m,s));ck(musaEventRecord(e.b,s));return musaSuccess;
}
extern "C" musaError_t musaMemcpy(void*d,const void*src,size_t n,musaMemcpyKind k){
    static auto fn=(decltype(&musaMemcpy))dlsym(RTLD_NEXT,"musaMemcpy");
    auto&e=start(0,nullptr,k,n);auto t=Clock::now();ck(fn(d,src,n,k));
    e.cpu=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
    ck(musaEventRecord(e.b,0));if(k==musaMemcpyDeviceToHost)drain();return musaSuccess;
}
extern "C" musaError_t musaDeviceSynchronize(){
    static auto fn=(decltype(&musaDeviceSynchronize))dlsym(RTLD_NEXT,"musaDeviceSynchronize");
    ck(fn());drain();return musaSuccess;
}
```

```bash
g++ -O2 -shared -fPIC -I/usr/local/musa/include "$D/probe.cpp" -L/usr/local/musa/lib -lmusart -ldl -o "$D/p.so"
LD_PRELOAD="$D/p.so" "$D/engine" "$M" 2>"$D/data" | sha256sum
python - "$D/data" <<'PY'
import collections, statistics as s, sys
groups = collections.defaultdict(list)
for line in open(sys.argv[1]):
    k,n,t,h,f = line.split()
    key = f if k=='0' else {'1':'H2D','2':'D2H','3':'D2D'}[k]
    row = int(n),float(t),float(h)
    groups[key].append(row)
    if k=='1': groups['权重' if int(n)>10**9 else '其余'].append(row)
for k,rows in groups.items():
    n,t,h = zip(*rows)
    print(k,len(t),sum(n),sum(t)/1000,s.mean(t),s.median(t),sorted(t)[int(.95*len(t))],sum(h)/1000 if rows[0][0] else '-')
PY
```
