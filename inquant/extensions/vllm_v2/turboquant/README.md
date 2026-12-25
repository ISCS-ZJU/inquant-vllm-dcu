# 32K TurboQuant 端到端对照

[run_32k.py](run_32k.py) 对一款本地模型依次启动独立进程，比较 InQuant_DCU、vLLM TurboQuant 4-bit NC（TQ4）、TurboQuant 3-bit NC（TQ3）和原生 BF16。主对照为 TQ4。参数来自 [runtime.json](runtime.json)，沿用各方法选定的设置，复测过程中不重新选参。所有命令从仓库根目录执行。

## 先在 CPU 上查看计划

```bash
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B --round h1 --dry-run
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen2.5-72B-Instruct --dry-run
```

`--dry-run` 只使用 Python 标准库，向标准输出写入 JSON，不加载权重、不检查设备，也不创建输出目录。`jobs` 依次列出每个独立进程使用的参数。对 TQ 路径，通用计时脚本的解析器以 `--mode bf16` 初始化。[arm.py](arm.py) 在创建引擎前用 `kv_cache_dtype` 指定具体 TQ 格式，同时传入 `splits`。模型权重和计算类型始终是 BF16。

## 在已安装的 DCU 环境运行

使用本地海光 DCU 环境，需有适用于目标硬件的 DTK、PyTorch、Triton、vLLM、vllm_hcu 和 Transformers。先按[仓库说明](../../../../README.md)安装本项目。确保当前进程可见所需的独占卡组。进程内的逻辑卡号从 0 开始，单机 TP 通信使用回环接口，子进程设置 `OMP_NUM_THREADS=2`。程序保留原有设备可见性和驱动库路径，不为用户选择物理卡号。

本地检查点目录应包含对应 [SHA-256 清单](checksums/) 列出的文件。每次实测自动先运行 [verify_runtime.py](verify_runtime.py)，核对安装、源文件、模型、后端文件和运行环境。模型文件较大，校验和加载都可能耗时，均在计时范围之外。临时目录需能创建并加载插件副本。如默认临时目录不可执行，可将 `TMPDIR` 指向本地允许加载共享库的目录。

```bash
# 单模型单轮，4 个进程，8 次预热和 20 次正式计时
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B \
  --weights models/Qwen3-8B --output outputs/qwen3-8b-h1 --round h1

# 完整的四轮复测，16 个进程，32 次预热和 80 次正式计时
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B \
  --weights models/Qwen3-8B --output outputs/qwen3-8b-all
```

每次使用新的输出目录。下表给出可用的 `--model` 名称和每卡预算。V 组宽、解码 tile、每批封存页数适用于 InQuant_DCU。分区数是 TQ 解码的 KV splits。

| 模型 | TP | KV 池 GiB/卡 | V 组宽 | tile / 封存页数 | TQ4 / TQ3 分区数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 1 | 3 | 64 | 32 / 512 | 128 / 128 |
| Qwen3-8B | 1 | 5 | 64 | 64 / 512 | 128 / 128 |
| Qwen3-14B | 2 | 3 | 32 | 16 / 512 | 128 / 128 |
| Qwen2.5-32B-Instruct | 2 | 5 | 64 | 32 / 256 | 128 / 64 |
| Qwen3-32B | 2 | 5 | 64 | 32 / 256 | 128 / 128 |
| Qwen2.5-72B-Instruct | 4 | 5 | 64 | 32 / 256 | 128 / 128 |

## 负载与执行顺序

每次请求是固定长度的合成口令检索。[run_validation.py](../scripts/run_validation.py) 把五位数口令插入重复文本约三分之一处，填满 32,640 个输入 token。Qwen3 使用检查点自带模板并关闭思考。温度为 0，忽略 EOS，生成 128 个 token，总长度 32,768。每路先对本轮前两个输入各预热一次，再从首个输入开始正式计时 5 次。

| 轮次 | 五次计时的口令 | 方法顺序 |
| --- | --- | --- |
| h1 | 28471、96135、35708、71624、53089 | BF16 → InQuant_DCU → TQ4 → TQ3 |
| h2 | 同 h1 | TQ3 → TQ4 → InQuant_DCU → BF16 |
| o1 | 87264、31957、87264、31957、87264 | BF16 → InQuant_DCU → TQ4 → TQ3 |
| o2 | 同 o1 | TQ3 → TQ4 → InQuant_DCU → BF16 |

四路均使用 DCU Worker、Runner V2、eager、单活动请求、64 token 物理块，关闭前缀缓存、分块预填充和异步调度。同一模型的四路复用相同权重、逻辑卡组、输入和每卡池预算，各自重新分配 KV 池。InQuant_DCU 走自适应借槽 K4/V2 融合路径。两种 TQ 开启范数校正，首尾各两层保留原生 BF16。

[verify_runtime.py](verify_runtime.py) 在临时目录中组合仓库共用模块和[本实验的算子](ops/)，只供 InQuant_DCU 计时进程和它的 Worker 使用。算子涵盖 K 重建、融合编码、压缩页读写和解码尾页更新。配置和源码摘要见 [runtime.json](runtime.json)。计时使用仓库的 [run_validation.py](../scripts/run_validation.py)，无需重新安装插件。

[turboquant.py](turboquant.py) 在运行期间创建 `vllm_hcu` 临时副本，仅在该副本中增加显式 TQ 缓存类型的后端分派。仅 TQ 子进程和其 Worker 优先加载副本。程序核对原文件和副本的 SHA-256，保留已安装包、vLLM TQ 存储与解码实现。每个 rank 检查实际缓存形状、类型和后端。[benchmark_worker.py](benchmark_worker.py) 在预热时记录首次解码内核的网格、工作区和参数，调用前即恢复原启动函数。

## 读取结果

- `plan.json` 记录本次模型、参数、计划顺序和检查点清单摘要。
- 每个进程有独立日志和原始 JSON，例如 `h1-iq.log`、`h1-iq.json`。JSON 保留预热与正式请求、输入哈希、输出 token、逐次流式交付时间、Worker 报告和逐卡分配器快照。
- `summary.json` 只在所有指定轮次通过校验后生成。校验包含输入哈希一致、口令正确、相同方法的重复输入生成一致、每次恰好交付 128 个单 token 更新及时间严格递增。失败时命令返回非零状态，可查看已写入的日志和原始结果。

`rounds` 中的 `median_e2e_s` 取 5 次正式计时的中位数。从向引擎提交已分词输入计时，直到收到最后一个 token，包含调度、预填充、缓存处理和解码。模型加载、分词、预热和显存快照 RPC 都在计时外。`median_ttft_s` 是首 token 耗时中位数，`median_tpot_s` 是每次请求首末 token 时间差除以 127 后的中位数。该测试衡量单请求延迟。

逐卡显存分三项，单位均为字节。`active_kv_bytes_per_rank` 计入 32,767 个实际写入缓存的 token，最后一个生成 token 尚未作为下一步输入。`pool_reserved_bytes_per_rank` 是实际预留池，可能低于预算。`peak_allocated_bytes_per_rank` 是各卡在 5 次计时请求中的最大分配峰值，包含模型和缓存池。

`comparisons.tq4.latency_change_pct` 逐轮记录 `(InQuant_DCU 中位秒数 / TQ4 中位秒数 − 1) × 100%`，负值表示 InQuant_DCU 更快。`mean_change_pct` 是所选轮次的等权平均值。TQ3 的计算方法相同。六款模型的汇总与原始计时见[实验数据与复算](evidence/README.md)。
