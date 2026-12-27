# 32K TurboQuant 端到端对照

[run_32k.py](run_32k.py) 在同一款模型上分别运行 BF16、InQuant_DCU、TurboQuant 4-bit NC（TQ4）和 TurboQuant 3-bit NC（TQ3）。首页采用 TQ4 作为端到端耗时对照。脚本读取 [runtime.json](runtime.json) 中选定的参数，运行期间保持配置不变。所有命令均在仓库根目录执行。

## 先在 CPU 上查看计划

```bash
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B --round h1 --dry-run
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen2.5-72B-Instruct --dry-run
```

`--dry-run` 只需 Python 标准库。命令先检查 [runtime.json](runtime.json) 是否列全 15 个必需模块和 6 份基准脚本，并核对这 6 份脚本的 SHA-256，再将运行计划以 JSON 输出到终端，不加载模型、不检查 DCU，也不创建输出目录。查看 `jobs` 时，TQ4 和 TQ3 的 `--mode bf16` 用于初始化通用计时参数。[arm.py](arm.py) 在创建引擎前通过 `kv_cache_dtype` 指定实际的 KV 缓存格式，并设置解码分区数。四种方法的模型权重和计算类型均为 BF16。

## 在海光 DCU 上运行

按[安装说明](../../../../README.md#安装和检查)准备海光环境和本项目，确保已安装 Transformers。运行前为进程指定可独占使用的卡组。逻辑卡号从 0 开始，单机张量并行（TP）通信使用回环接口。子进程设置 `OMP_NUM_THREADS=2`，沿用当前环境的可见设备和驱动库路径。

请将 `--weights` 指向本地模型目录，目录中的文件应与相应模型的 [SHA-256 清单](checksums/) 一致。运行前，[verify_runtime.py](verify_runtime.py) 会核对环境、模型文件、相关模块和后端。校验与模型加载时间不计入端到端耗时。若默认临时目录不允许加载共享库，可将 `TMPDIR` 指向允许加载的目录。

```bash
# 单轮运行四种方法，共预热 8 次、计时 20 次
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B \
  --weights models/Qwen3-8B --output outputs/qwen3-8b-h1 --round h1

# 四轮运行四种方法，共预热 32 次、计时 80 次
python inquant/extensions/vllm_v2/turboquant/run_32k.py --model Qwen3-8B \
  --weights models/Qwen3-8B --output outputs/qwen3-8b-all
```

每次运行请指定新的输出目录。下表第一列为 `--model` 的取值。V 组宽、解码 tile 和每批封存页数适用于 InQuant_DCU。TQ4 和 TQ3 的分区数对应解码时的 KV splits。

| 模型 | TP | 每卡 KV 池预算（GiB） | V 组宽 | 解码 tile / 每批封存页数 | TQ4 / TQ3 分区数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 1 | 3 | 64 | 32 / 512 | 128 / 128 |
| Qwen2.5-32B-Instruct | 2 | 5 | 64 | 32 / 256 | 128 / 64 |
| Qwen2.5-72B-Instruct | 4 | 5 | 64 | 32 / 256 | 128 / 128 |
| Qwen3-8B | 1 | 5 | 64 | 64 / 512 | 128 / 128 |
| Qwen3-14B | 2 | 3 | 32 | 16 / 512 | 128 / 128 |
| Qwen3-32B | 2 | 5 | 64 | 32 / 256 | 128 / 128 |

## 负载与执行顺序

[run_validation.py](../scripts/run_validation.py) 在重复文本约三分之一处插入五位数口令，构造 32,640 个 token 的输入。Qwen3 使用模型自带的对话模板并关闭思考模式。采样温度为 0，忽略 EOS，固定生成 128 个 token，总长度为 32,768 个 token。每轮每种方法先用前两条输入各预热 1 次，再从首条输入开始计时 5 次。

| 轮次 | 五次计时的口令 | 方法顺序 |
| --- | --- | --- |
| h1 | 28471、96135、35708、71624、53089 | BF16 → InQuant_DCU → TQ4 → TQ3 |
| h2 | 同 h1 | TQ3 → TQ4 → InQuant_DCU → BF16 |
| o1 | 87264、31957、87264、31957、87264 | BF16 → InQuant_DCU → TQ4 → TQ3 |
| o2 | 同 o1 | TQ3 → TQ4 → InQuant_DCU → BF16 |

四种方法均使用海光 DCU Worker、vLLM Model Runner V2 和 eager 模式，每页 64 个 token，每次只处理一个请求。关闭前缀缓存、分块预填充和异步调度。同一模型使用相同的 BF16 权重、卡组、输入和每卡 KV 池预算，各方法独立分配 KV 池。

## 海光后端与缓存格式

**InQuant_DCU** 使用安装包中的 [K4/V2 算子](../../../src/inquant/paged_kv/)和[分页注意力](../src/inquant_vllm_v2/paged_attention.py)。开启 `--share-adaptive-k` 且使用 Triton 选择通道时，编码与重建误差计算合并执行。融合解码在同一次内核调用中更新尾页。常规运行和四轮计时共用这些模块，无需设置额外的算子开关。

运行前，脚本对照 [runtime.json](runtime.json) 核对通用计时脚本、安装包中的算子与插件，以及四路基准的启动、引擎配置、探针、后端选择、汇总和预检脚本。每个子进程在加载模型前再次核对这些文件。如果文件不匹配，请确认各脚本来自同一次检出，并从该目录重新安装项目。下方输出中的 `iq` 表示 InQuant_DCU。

**TurboQuant** 在首尾各两层保留 BF16 KV，其余层使用 TQ4 或 TQ3，并对 K 启用范数校正（NC）。[turboquant.py](turboquant.py) 为 TurboQuant 进程及其 Worker 创建 `vllm_hcu` 临时副本。副本只对指定 TurboQuant 缓存格式的层显式选择 vLLM 的 TurboQuant 后端，沿用 vLLM 的缓存写入与解码算子，无需修改已安装的插件。

程序核对插件原文件和临时副本的 SHA-256，并在各卡检查实际的缓存形状、数据类型和后端。[benchmark_worker.py](benchmark_worker.py) 在预热阶段记录首次解码的内核参数，正式计时前恢复原启动函数。

## 读取本地运行结果

- `plan.json` 记录本次模型、参数、计划顺序和检查点清单摘要。计划、各方法的结果和 `summary.json` 使用同一 `benchmark_sha256` 标识四路基准程序与设置。该摘要按 [runtime.json](runtime.json) 的完整内容计算，键名排序并去掉 JSON 分隔符旁的空格。每份结果另用 `build_sha256` 标识 `run_validation.py`、已安装的 InQuant 模块、模型配置和分词器。
- 每轮每种方法在指定输出目录中生成一份日志和一份 JSON，例如 `h1-iq.log` 和 `h1-iq.json`。JSON 包括预热与计时请求、输入摘要、输出 token、逐个 token 的返回时间、Worker 报告和各卡显存分配记录。
- 主进程核对每份 JSON 与日志中记录的 SHA-256、运行环境、构建信息和判答规则。它会用指定的检查点重建输入，按 [runtime.json](runtime.json) 中的摘要逐题核验，并检查 Qwen3 实际使用的对话模板。每个输出 token ID 都须有对应词条。口令取首个结束符之前的文本重新判定。
- 主进程按计划核对轮次、方法顺序、输出路径和预热时的内核启动记录。同一次运行中，每条预热和正式请求的 128 个到达时间戳组成一条序列。主进程跨方法、跨轮次逐条查重，发现整条序列完全相同时，报告两次请求的位置并停止汇总。相同的输出或相近的耗时可以通过检查。InQuant_DCU 的每卡每层在 2 次预热和 5 次计时中应累计新增 7 次预填充和 889 次解码。
- 多卡运行时，主进程逐卡核对通信探针、设备分配、归约结果和本地 KV 头数。主进程按每层的实际布局与写入长度重算有效 KV 占用，再逐块核对存储所含的层、各层的局部偏移和步长，以及页数、页宽和对齐填充对应的分配大小。不同存储可以使用相同的局部偏移。每卡预留字节数按实际分配合计。InQuant_DCU 的零号页不可用于存放请求数据。逐卡分配峰值须不低于请求开始和结束时的分配量，且等于开始时的分配量加上本次峰值增量。
- `summary.json` 在所选轮次全部通过检查后生成。检查项还包括同一方法对重复输入的输出是否一致、每次请求是否依次返回 128 个 token、时间戳是否严格递增，以及吞吐量是否与输出长度和实测耗时一致。若命令返回非零状态，可查看本次输出目录中的日志。

下表列出 `summary.json` 中的主要指标。每轮的时间指标均取 5 次计时请求的中位数。[计时范围](../DCU_DELIVERY_SUMMARY.md#32k-端到端耗时)

| 字段 | 含义 |
| --- | --- |
| `median_e2e_s` | 每条请求从提交输入到收到最后一个 token 的耗时（秒） |
| `median_ttft_s` | 从提交输入到收到首个 token 的耗时（秒） |
| `median_tpot_s` | 对每条请求，将首末 token 的返回时间差除以 127，再取中位数（秒） |
| `active_kv_bytes_per_rank` | 每卡有效 KV 占用（字节）。最后一个生成 token 尚未作为下一步输入，因此共写入 32,767 个 token |
| `pool_reserved_bytes_per_rank` | 每卡实际预留的 KV 池大小（字节），可能低于预算 |
| `peak_allocated_bytes_per_rank` | 每卡在 5 次计时请求中的最大显存分配量（字节），包括模型和缓存池 |

`comparisons.tq4.latency_change_pct` 按轮记录 `(InQuant_DCU 中位耗时 / TQ4 中位耗时 − 1) × 100%`，负值表示 InQuant_DCU 更快。`mean_change_pct` 是所选轮次的等权平均值。TQ3 的计算方法相同。[六款模型的实测数据与复算方法](evidence/README.md)
