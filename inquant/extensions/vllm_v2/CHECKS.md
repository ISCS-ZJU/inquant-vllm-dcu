# 专项检查与回归测试

按需要选择检查项。按[快速开始](../../../README.md#快速开始)安装后，可以直接运行实验。下列检查适用于部署排错、修改算子或核对实验结果。

| 场景 | 建议入口 |
| --- | --- |
| 更换海光环境，模型加载或生成失败 | [环境和单卡生成](#环境和单卡生成) |
| 修改缓存分配、写页或融合解码 | [缓存与算子](#缓存与算子) |
| 切换到两张或四张卡 | [张量并行](#张量并行) |
| 对照三种解码方式或运行消融 | [组合检查](#组合检查) |
| 生成了 JSON，但没有得到比较表 | [结果核对](#结果核对) |
| 在开发机上验证改动 | [CPU 回归测试](#cpu-回归测试) |

## 环境和单卡生成

海光实测环境为 Ubuntu 22.04.5 LTS、Python 3.12.12、DTK 26.10、OpenDAS vLLM 0.28.1、Transformers 5.23.0 和 tokenizers 0.23.3。驱动和计算框架的完整构建号见[实测环境](runtime-lock.json)。若同时设置 `HIP_VISIBLE_DEVICES` 和 `CUDA_VISIBLE_DEVICES`，两者的设备列表及顺序应一致。

在仓库根目录使用 Bash，沿用快速开始中的环境变量。以下单卡示例使用 Qwen2.5-7B-Instruct，请先[下载并核验权重](REPRODUCE.md#下载并核验模型)。先设置脚本路径、输出目录和模型目录。

```bash
checks=inquant/extensions/vllm_v2/scripts
out=outputs/dcu/checks
model=models/Qwen2.5-7B-Instruct
mkdir -p "$out"
```

环境检查运行海光诊断工具和缓存页分配测试。若还需排查生成问题，`smoke` 阶段会分别运行 BF16 和参考解码，核对模型、启动参数、结果及日志摘要。

```bash
python "$checks/run_dcu_audit.py" --phase preflight --output "$out"
python "$checks/run_dcu_audit.py" --phase smoke --model "$model" --output "$out"
```

## 缓存与算子

以下三项相互独立，分别检查 Worker 的缓存页分配与回收、Triton 写页与融合解码、V 量化。

```bash
python "$checks/check_allocator.py" --output "$out/allocator.json"
python "$checks/check_operators.py" --output "$out/operators.json"
python "$checks/check_value_packing.py" --output "$out/value-packing.json"
```

- 排查页表时，可在单次运行前设置 `INQUANT_V2_AUDIT_PAGES=1`。它会检查活动页是否重复、越界或改变已封存页的映射。该项会触发设备同步，正式计时前请用 `unset INQUANT_V2_AUDIT_PAGES` 关闭。
- 给 `check_operators.py` 加 `--check-cancellation`，可额外测试 64 token 页尚未封存时的两组 BF16 抵消输入。报告列出 CPU FP32、设备原生 SDPA 和融合解码结果。融合输出超过 FP32 对照容差时，脚本返回非零状态。
- 验收整份算子报告时，运行 `python "$checks/run_dcu_audit.py" --phase operators --output "$out"`。脚本按本次页大小、解码分块和输入用例核对报告，同时检查海光环境、数值容差及错误记录。缺项、重复项、未知项或必测项失败都会导致验收失败。

## 张量并行

[多卡检查](scripts/check_tensor_parallel.py)支持 TP2 和 TP4，每卡预留 512 MiB。以下示例使用两张卡运行 Qwen2.5-32B-Instruct 的 BF16 检查。两个 32B 模型双卡检查 BF16 时，输入设为 3,967 个 token，给额外生成的 32 个 token 留出空间。

```bash
python "$checks/check_tensor_parallel.py" --model models/Qwen2.5-32B-Instruct \
  --tensor-parallel-size 2 --mode bf16 --prompt-lengths 3967 --output "$out/tp2.json"
```

脚本核对各卡的设备分配和通信归约。每个请求只接受一条终态响应，编号和完整输入必须与提交时一致，输出序列只能有一条。

## 组合检查

[组合检查脚本](scripts/run_dcu_audit.py)的 `benchmark` 阶段面向 Qwen2.5-7B-Instruct 单卡，每卡 KV 池为 3 GiB。复测首页耗时列请按 [32K 四路计时指南](turboquant/README.md#在海光-dcu-上运行)运行。只比较 BF16 与 InQuant_DCU 时，可用 [32K 两路配对测试](../../../README.md#运行-32k-配对测试)。

```bash
python "$checks/run_dcu_audit.py" --phase benchmark --model "$model" --output "$out"
```

脚本先比较 BF16、reference 和 InQuant_DCU，再单独运行 uniform 消融。每组使用 255、4,095 和 32,703 三种输入长度，各测两个口令，每次生成 32 个 token。三组正式对照共 18 次计时请求，uniform 的 6 次另计。脚本逐组核对启动参数、输出路径、模型、构建和实际请求。可加 `--dry-run` 查看计划。

默认情况下，uniform 答错也会导致失败。仅作诊断时，给组合检查加 `--uniform-diagnostic`。单独用 `run_validation.py` 运行 uniform 或 uniform-fused 时可加 `--diagnostic-only`。诊断结果不参与正式比较。

## 结果核对

单独运行 [run_validation.py](scripts/run_validation.py) 并计划使用 [compare_validation.py](scripts/compare_validation.py) 比较结果时，请按[配对示例](../../../README.md#运行-32k-配对测试)保存同目录、同名的 JSON 和 `.log` 文件。日志应包含标准输出和标准错误。等生成进程正常退出后再运行比较脚本。模型目录移动后，可用 `--model` 指定同一检查点的新路径。

遇到非零退出或缺少比较表时，先查看对应日志。以下检查由脚本自动完成。

- **口令判答。** 定长生成只用首个结束符之前的文本判答。没有结束符时检查整段输出。去除首尾空白后须与口令完全相同。正式测试中的预热、计时或性能分析请求答错时，脚本保留 JSON 并以非零状态退出。比较脚本核对 JSON 的 SHA-256，用本地分词器重建输入，逐个验证输出 token ID 并重新判答。
- **引擎退出。** 离线引擎默认给工作进程 60 秒退出，显式超时值优先。上限只用于清理进程，不影响请求排空。关闭成功后，析构函数再次调用关闭方法不会重复释放资源。组合检查和 TurboQuant 脚本会核对完整日志。缺少关闭起止标记或 `MPClient: complete`、出现强制终止或 `AsyncLLM` 析构异常时，即使子进程返回 0 也会判定失败。
- **缓存布局。** 预热前，Worker 检查每张卡上各层实际访问的字节范围。不同起点的切片也可能重叠。交错排列且互不覆盖的页面可以共用存储。报告记录层归属和相对偏移，省略设备地址。比较脚本复核偏移、步长与存储分配大小，重复覆盖的存储范围只计一次。
- **KV 占用。** 脚本按模型配置、每卡布局和实际写入长度复算有效 KV 字节与活动页容量。最后一个生成 token 尚未写入，写入长度等于输入和输出 token 数之和减 1。各压缩层的 KV 峰值须覆盖最长请求，且不超过扣除零号页后的容量。脚本还会核对各卡的解码模式和工作区。TurboQuant 32K 比较需保留预热启动日志，以便核对量化位宽、内核参数和各层缓存布局。
- **执行次数与计时。** 每条请求预填充一次，首个 token 来自预填充，其余每个 token 各需一次解码。脚本按卡、按层核对压缩缓存的调用增量。计数包含预热、计时和单独采样请求，耗时只统计正式计时请求。两个请求若共用完全相同的多点时间戳序列，比较脚本会列出来源和请求编号并停止汇总。

## CPU 回归测试

使用独立的 CPU 环境，在仓库根目录运行以下命令。测试覆盖参考计算、参数和数据校验，缺少加速卡时会跳过依赖设备的用例。

```bash
python3.12 -m venv .venv-test
.venv-test/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv-test/bin/python -m pip install -e "inquant[test]" -e inquant/extensions/vllm_v2
.venv-test/bin/python -m pip check
.venv-test/bin/python -m pytest inquant/tests inquant/extensions/vllm_v2/tests inquant/extensions/vllm_v2/turboquant/test_protocol.py -q
```

Linux CI 另用 `inquant[triton-check]` 离线编译 Triton 内核，并通过 CPU 解释器测试归约。海光内核的编译和执行仍需配套的 DCU 环境。
