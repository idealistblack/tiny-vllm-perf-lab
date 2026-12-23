# MTT S4000 基线问答：模型、引擎、数据流与 mcu

对应 [baseline.md](baseline.md) 的四请求测试。下文描述实际运行的 MUSA 版本，不是 CUDA 备份或系统中安装的其他推理框架。

## 1. 模型是什么？有多大？

模型为 **SmolLM2-1.7B-Instruct**。从本地 [config.json](../models/SmolLM2-1.7B-Instruct/config.json) 和 [model.safetensors](../models/SmolLM2-1.7B-Instruct/model.safetensors) 文件头核对：

|口径|实测或配置值|
|---|---|
|架构|LlamaForCausalLM，24 层，隐藏维度 2048，32 个查询头、32 个 KV 头，词表 49,152|
|参数量|218 个 BF16 张量，按各张量形状乘积求和为 **1,711,376,384** 个参数，约 17.11 亿；输入嵌入和输出投影共享权重|
|纯权重|每个 BF16 占 2 字节，共 3,422,752,768 字节，与基线单次权重上传量一致|
|权重文件|含文件头共 3,422,777,952 字节，即 **3.423 GB / 3.188 GiB**|

文件大小不是推理峰值显存。运行时还需要 KV Cache、中间张量、运行库等空间。配置中的最大位置数为 8192，但当前引擎限制输入最多 512 token，单序列总长上限 2048 token。

## 2. 推理引擎是哪一种、哪个版本？

**本仓库自行实现的 tiny-vllm 单卡、离线、自回归推理引擎，版本以 `musa` 分支提交 `4cd5735` 为准。** 该提交从 `main` 的 `ef50761` 移植到 MUSA。`git describe --always --tags` 返回提交号，没有对应的发布版号。工作区另有未提交的 Python 分词结果提取改动，不改变 C++ 引擎版本。

基线用 mcc 5.2.0 直接编译 [main.cpp](../src/main.cpp) 和 [kernels.mu](../src/kernels.mu)，链接 MUSA Runtime 与 muBLAS 1.13.0。不是通过官方 Python vLLM、Transformers 的 `generate()` 或在线服务执行。工具链版本不是引擎版本。

CPU 维护请求队列和两个槽位，逐个做 Prefill，之后将活跃序列合批 Decode；槽位释放后可补入新请求。GPU 用 muBLAS 做矩阵乘法，用自定义 kernel 做归一化、RoPE 和分页注意力等。Decode 使用分页 KV Cache 与 Split-KV 归约，CPU 用贪心 argmax 选词。

## 3. 输入从哪里来？长度是否递增？数据放在哪里？

### 输入来源与长度

基线直接读取本地 [prompts.json](../models/SmolLM2-1.7B-Instruct/prompts.json)，**没有在计时中运行分词脚本**。文件 SHA256 与基线记录一致。按 [batching_test_tokens.py](../python/batching_test_tokens.py#L76-L110) 非聊天分支在内存中重新编码，四条 token ID 序列都与文件逐项一致。它们是脚本写死的英文示例，不是随机样本、线上请求或外部评测集。

|入队顺序|原始用户文本|应用模板后输入 token 数|
|---:|---|---:|
|1|What is 2+2?|37|
|2|Name a color.|34|
|3|Say hello.|33|
|4|Capital of France?|34|

本地 `AutoTokenizer` 用 `apply_chat_template(tokenize=True, add_generation_prompt=True)` 加入默认系统消息、角色标记和助手回答前缀，再提取整数 `input_ids`。停止 ID 优先取生成配置，实际为 `[2]`。因此表中长度不只是英文问题本身的长度。

**请求间没有递增**：37 → 34 → 33 → 34，共 138 个输入 token。**请求内上下文会增长**：Prefill 产生第一个输出，之后每轮 Decode 为每条仍活跃的序列处理一个新 token，直到 EOS 或长度上限。基线共 4 次 Prefill、25 轮批量 Decode、48 个输出 token（含 EOS），不是每个请求生成 48 个。此结果只描述短输入，不代表长上下文表现。

### CPU 与 GPU 如何分工？

|阶段|CPU / 主机内存|GPU / 显存|
|---|---|---|
|加载|从磁盘读取权重和 token ID，构建请求队列|接收权重，分配 KV Cache 和计算缓冲区|
|Prefill|将当前输入 ID 上传；维护物理块分配|完成 embedding、各层计算和 KV 写入，产生各位置 logits|
|Decode|上传上一 token、活跃槽位、序列长度和块表|读取已有 KV，计算新位置并把 K/V 从临时区复制到缓存；这是设备内拷贝|
|选词|接收 logits、执行 argmax、判断 EOS、回收槽位|Prefill 回传所有输入位置的 logits；Decode 每个活跃槽位回传一行 logits|

例如一行 logits 为 49,152 × 2 = 98,304 字节。基线回传总量为 `(138 个输入位置 + 44 个 Decode 输出位置) × 98,304 = 17,891,328` 字节，与实测 D2H 一致。四个首 token 已由 Prefill 产生，不再重复计入 Decode。

代码位置：[main.cpp](../src/main.cpp#L554-L619)（加载与队列）、[main.cpp](../src/main.cpp#L528-L551)（Prefill 回传）、[main.cpp](../src/main.cpp#L744-L788)（调度与上传）、[main.cpp](../src/main.cpp#L881-L908)（KV 与块表）、[main.cpp](../src/main.cpp#L1026-L1055)（选词）。

## 4. 有用 CUDA Stream 吗？

**当前路径不用 CUDA Stream API；使用 MUSA 隐式默认流，没有显式多流调度。**

- [kernels.mu](../src/kernels.mu#L633-L634) 中两个注意力 kernel 都以 `<<<grid, block>>>` 启动，未指定第四个流参数；其他自定义 kernel 也是如此。
- [main.cpp](../src/main.cpp#L577-L585) 创建 muBLAS 句柄，没有调用 `mublasSetStream`。当前引擎未显式创建 `musaStream_t`，数据搬运使用 `musaMemcpy` 而非 `musaMemcpyAsync`。
- Batch Size 2 指两个请求可一起计算，不是两个流。未显式安排多流传输与计算重叠，也不意味着每次 kernel 启动都阻塞 CPU。基线探针接收原有流参数做计时，并未为引擎增加工作流。

## 5. 为什么 mcu 没有采到 kernel？

**直接原因是 Moore Perf Compute 1.3.0 在初始化性能采集上下文时没有识别到可用的目标设备。底层设备识别失败的具体原因尚未证实。** 这与普通 MUSA 推理能够在 S4000 上正常运行并不矛盾。

基线运行 `mcu -c 1` 时依次出现：

```text
No mtgpu device found under /dev/
profiler_target_->initContext(ctx_cfg) failed with error MUPTI_ERROR_INVALID_DEVICE
No kernels were profiled.
```

|问题|证据与判断|
|---|---|
|是否因为引擎没有启动 kernel？|否。无 mcu 时推理完成，msys Runtime 记录 17,223 次启动。mcu 报错位置是采集上下文初始化，不是 kernel 名称过滤。|
|是否只是命令沙箱限制？|基线在沙箱外重试仍得到相同错误，不能仅归因于命令沙箱。沙箱外重试也不等于已在物理宿主机验证。|
|是否有设备编号映射问题？|当前可见 `/dev/mtgpu.5`、`/dev/dri/card6`、`/dev/dri/renderD133`，没有 `/dev/mtgpu.0`。mthreads-gmi 的逻辑卡号 0 不等于设备节点后缀 0。mcu 注入库含 `/dev/mtgpu.0` 字符串，但随附 MUPTI 库也含 `/dev/mtgpu.[0-9]*`。编号差异值得先查，不能据此断言工具只找 0 号节点。|
|是否为权限或版本问题？|尚无明确拒绝访问或驱动不兼容证据。节点可见、可读写不保证可以使用性能计数器。|

**如何进一步区分**：在同一环境对厂商最小 MUSA 示例执行 `mcu -c 1`，并在同一物理卡的宿主机对照。若只有当前环境失败，优先核对设备映射及性能采集授权；若两侧均失败，核对 mcu、MUPTI、驱动 5.2.0-server 与 S4000 支持组合。若系统允许，可跟踪采集进程的文件访问，区分节点不存在（`ENOENT`）和访问被拒（`EACCES`/`EPERM`）。不要只凭编号差异重命名或替换设备节点。

基线中的 Kernel 耗时来自 MUSA Event，调用次数由 msys Runtime 交叉核对，并非 mcu 硬件计数器结果，不能据此推断实际占用率或带宽饱和度。
