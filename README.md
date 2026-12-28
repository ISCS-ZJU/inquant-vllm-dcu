# InQuant_DCU

InQuant_DCU 通过海光插件接入 vLLM Model Runner V2，在海光 BW gfx936 上压缩 KV 缓存。模型权重保持 BF16，历史 KV 采用 K4/V2 量化。vLLM 统一分配和回收缓存页。实验覆盖六款 Qwen2.5 和 Qwen3 稠密模型。

预填充（prefill）阶段先用 BF16 的 K 和 V 计算因果注意力，再压缩并封存完整的缓存页。解码（decode）阶段同时读取压缩的历史页和两部分保留为 BF16 的内容，即开头的 4 个 token（sink tokens）与末尾尚未封页的 token。

- **K 的自适应借槽**为每个通道分配一个 4-bit 槽。每个 KV 头在每页中选择 8 或 16 对通道。每对中的显著通道使用 8-bit 量化码，高 4 位写入自己的槽，低 4 位写入配对通道借出的槽。解码时拼回 8-bit 量化码，用采样均值近似恢复借出槽位的通道。其余通道使用 4-bit 量化。
- **V 的分组量化**对每个 token 使用 2-bit 分组仿射量化。Qwen3-14B 每组 32 个通道，其余五款模型每组 64 个通道。

英伟达 GPU 的实现和实验结果见 [ISCS-ZJU/InQuant](https://github.com/ISCS-ZJU/InQuant)。

## 安装和检查

在海光 DCU 上运行时，请先安装驱动、DTK、配套的 PyTorch 与 Triton、OpenDAS vLLM 和海光插件。安装命令使用 `--no-deps`，保留海光环境中的软件包。实测环境为 Ubuntu 22.04.5 LTS、Python 3.12.12、DTK 26.10、OpenDAS vLLM 0.28.1、Transformers 5.23.0 和 tokenizers 0.23.3。驱动及计算框架的完整版本号见[运行环境](inquant/extensions/vllm_v2/runtime-lock.json)。以下命令均在仓库根目录执行。

**请将推理与评测依赖分开安装。** DCU 推理环境只装下面两个本地包。CPU 测试、题目准备和判分另建虚拟环境。SnapKV 使用独立的 Transformers 环境。请勿在 vLLM 环境中安装这些额外依赖，它们会要求 Transformers 4.53.3。[环境和精度复现步骤](inquant/extensions/vllm_v2/QUALITY.md)

```bash
python -m pip install --no-deps -e inquant -e inquant/extensions/vllm_v2
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops,inquant_v2
checks=inquant/extensions/vllm_v2/scripts
python "$checks/check_allocator.py" --output outputs/dcu/allocator.json
python "$checks/check_operators.py" --output outputs/dcu/operators.json
python "$checks/check_value_packing.py" --output outputs/dcu/value-packing.json
```

这些命令检查海光 Worker 的缓存页分配与回收、Triton 写页、融合解码和 V 量化。多卡部署还可运行[双卡和四卡张量并行检查](inquant/extensions/vllm_v2/scripts/check_tensor_parallel.py)或[组合检查](inquant/extensions/vllm_v2/scripts/run_dcu_audit.py)。

组合检查的 `smoke` 阶段要求 BF16 和参考解码各自产生与日志摘要、模型和启动参数一致的结果。验收海光算子时，请运行 `python "$checks/run_dcu_audit.py" --phase operators --output outputs/dcu`。该命令按本次选择的页大小、解码分块和输入用例核对报告，同时检查海光运行环境、数值容差和错误记录。缺项、重复项、未知项或必测项失败都会导致检查失败。若同时设置 `HIP_VISIBLE_DEVICES` 和 `CUDA_VISIBLE_DEVICES`，请保证两者的设备列表及顺序一致。

排查页表问题时，可设置 `INQUANT_V2_AUDIT_PAGES=1`，检查活动页是否重复、越界或改变已封存页的映射。该检查会触发设备同步，正式计时请关闭。组合检查的 `benchmark` 阶段按 Qwen2.5-7B-Instruct 单卡配置，每卡 KV 池为 3 GiB。其他模型请按下文设置各自的 KV 池预算。张量并行检查每卡预留 512 MiB，两个 32B 模型用双卡检查 BF16 时，请指定 `--prompt-lengths 3967`，以容纳额外生成的 32 个 token。复测表中 32K 结果请使用下方相应的命令。

口令测试保留定长输出，判答只取首个结束符之前的文本，去除首尾空白后须与口令完全相同。若没有结束符，则检查整段输出。预热、计时或性能分析请求答错时，脚本保留 JSON 并以非零状态退出。

组合检查先比较 BF16、reference 和 InQuant_DCU 三组，再单独运行 uniform 消融。每组使用 255、4,095 和 32,703 三种输入长度，各测两个口令，每次生成 32 个 token。脚本逐组核对启动参数、输出路径、模型、构建和实际请求。三组正式对照共 18 次请求，uniform 的 6 次另计。默认情况下 uniform 答错也会导致失败。仅作诊断时可给 `run_dcu_audit.py` 加 `--uniform-diagnostic`，单跑 uniform 或 uniform-fused 可给 `run_validation.py` 加 `--diagnostic-only`。诊断结果不参与正式比较。

给 `check_operators.py` 加 `--check-cancellation` 可额外检查 64 token 页尚未封存时的两组 BF16 抵消输入。报告列出 CPU FP32、设备原生 SDPA 和融合解码的结果。融合输出仍按原有 FP32 对照容差验收，超限时脚本返回非零状态。

离线引擎默认最多等待 60 秒让工作进程退出，显式传入的超时值优先。这个上限仅用于进程清理，保持原有的请求排空策略。关闭调用成功返回后，析构函数再次调用关闭方法不会重复释放资源。组合检查和 TurboQuant 32K 启动脚本还会在子进程退出后核对完整日志。缺少关闭起止标记或 `MPClient: complete`、出现强制终止或 `AsyncLLM` 析构异常时，即使子进程返回 0 也会判定失败。

单独运行时，请等生成进程正常退出，再运行 `compare_validation.py`。每个 JSON 文件都要有同目录、同名的 `.log` 文件，包含标准输出和标准错误。比较脚本核对退出标记和 JSON 文件的 SHA-256，再用本地分词器重建输入，检查每个输出 token ID 是否有对应词条，并按上述口令规则重新判答。若模型目录已移动，可传入 `--model` 指定同一检查点的新路径。

预热前，Worker 按设备检查每组缓存中各层实际访问的字节。即使两个存储切片的起点不同，只要读写范围重叠，检查就会失败。交错排列且互不覆盖的页面可以共用存储，重叠的存储范围只计量一次。报告记录层归属和相对偏移，不包含设备地址。输出表格前，比较脚本复核各层的偏移、步长和每块存储的分配大小，再按模型配置、各卡的缓存布局和实际写入长度逐条复算有效 KV 占用与活动页容量。最后一个生成的 token 尚未写入缓存，因此写入长度为输入和输出 token 数之和减 1。脚本还会核对各卡的解码模式与工作区。比较 32K TurboQuant 结果时，需保留日志中的预热启动记录，用于核对量化位宽、内核参数和各层缓存布局。多卡结果还要通过设备分配和通信归约检查。任一项不符时，脚本以非零状态退出，不输出比较表。

使用压缩缓存时，脚本会核对每卡每层的预填充和解码调用增量。每条请求应有一次预填充，生成的首个 token 来自预填充，其余每个 token 各需一次解码。计数包含预热、正式计时和单独采样的请求，耗时统计仅使用正式计时请求。各压缩层的 KV 峰值须覆盖最长请求，且不超过扣除零号页后的容量。比较脚本逐条核对具有多个时间点的请求。如果两条请求的整条时间戳序列完全相同，脚本会列出对应的来源和请求编号并停止汇总。

CPU 回归测试覆盖参考计算、参数和数据校验。无加速卡时，依赖设备的用例会跳过。Linux CI 另用 `inquant[triton-check]` 离线编译 Triton 内核并通过 CPU 解释器测试归约。海光内核的编译和执行仍需在配套环境中验证。

```bash
python3.12 -m venv .venv-test
.venv-test/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
.venv-test/bin/python -m pip install -e "inquant[test]" -e inquant/extensions/vllm_v2
.venv-test/bin/python -m pip check
.venv-test/bin/python -m pytest inquant/tests inquant/extensions/vllm_v2/tests inquant/extensions/vllm_v2/turboquant/test_protocol.py -q
```

## 运行 32K 配对测试

以下示例在单张海光 DCU 上比较 BF16 与 InQuant_DCU。将 `model` 指向本地的 Qwen2.5-7B-Instruct 权重目录。两种方法使用相同的输入，均生成 128 个 token，每卡 KV 池预算为 3 GiB，各预热 2 次、计时 5 次。复测第二轮时，交换两条运行命令的顺序，并更换输出文件名。

```bash
checks=inquant/extensions/vllm_v2/scripts
model=/path/to/Qwen2.5-7B-Instruct
mkdir -p outputs/dcu
export VLLM_LOGGING_LEVEL=INFO
common=(--model "$model" --prompt-lengths 32640 --decode-tokens 128
        --max-model-len 32768 --block-size 64 --kv-cache-memory-bytes 3221225472
        --keys 87264 31957 --warmups-per-length 2 --repetitions 5)
python "$checks/run_validation.py" --mode bf16 --output outputs/dcu/bf16.json "${common[@]}" \
    > outputs/dcu/bf16.log 2>&1
python "$checks/run_validation.py" --mode InQuant_DCU --donor triton --donor-policy min_error \
    --borrow-pairs adaptive --adaptive-k-writer triton --value-backend triton \
    --tile 32 --seal-batch-pages 128 --output outputs/dcu/InQuant_DCU.json "${common[@]}" \
    > outputs/dcu/InQuant_DCU.log 2>&1
python "$checks/compare_validation.py" outputs/dcu/bf16.json outputs/dcu/InQuant_DCU.json
```

多卡运行用 `--tensor-parallel-size` 指定并行度，KV 池预算按卡设置。复现 Qwen3-14B 时用 `--value-group-size 32`。六款模型的固定提交、下载命令与校验方法见[模型下载与验证](inquant/MODELS.md)。

复测[结果表](#实验结果)中的 **TurboQuant 端到端耗时**时，在同一环境执行下方命令。两个入口都使用安装包内的 InQuant_DCU 算子。四轮计时按模型设置解码和封页参数，并用 `--share-adaptive-k` 与 `--check-k-by-layer` 启用共享 K 统计和逐层检查。以 Qwen2.5-7B 为例，上方配对测试每批封存 128 页，四轮计时每批封存 512 页。每次运行请指定新的输出目录。详见[运行参数与算子检查](inquant/extensions/vllm_v2/turboquant/README.md)。

```bash
python inquant/extensions/vllm_v2/turboquant/run_32k.py \
  --model Qwen2.5-7B-Instruct --weights "$model" --output outputs/dcu/turboquant-7b
```

## 实验结果

精度三列按 **BF16 / InQuant_DCU / TurboQuant 4-bit NC** 排列。KV 节省列依次给出 InQuant_DCU 相对 **BF16 / SnapKV / TurboQuant 4-bit NC** 的节省比例。最后一列为 32K 单请求的端到端耗时变化，负值表示 InQuant_DCU 更快。

| 模型 | GSM8K | MATH-500 | 32K RULER | 32K KV 节省 | 端到端耗时变化（对 TurboQuant 4-bit NC） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 91.89% / 91.36% / 90.90% | 76.60% / 76.80% / 75.00% | 96.60% / 94.92% / 96.24% | 76.99% / 54.15% / 37.33% | −24.64% |
| Qwen2.5-32B | 95.83% / 95.07% / 95.60% | 81.80% / 81.20% / 82.40% | 99.58% / 99.56% / 99.56% | 76.99% / 54.15% / 25.25% | −18.74% |
| Qwen2.5-72B | 95.38% / 95.30% / 95.45% | 84.60% / 83.80% / 82.60% | 100.00% / 100.00% / 100.00% | 76.99% / 54.15% / 22.94% | −18.99% |
| Qwen3-8B | 93.63% / 92.65% / 93.40% | 81.20% / 80.80% / 78.40% | 99.58% / 99.34% / 99.36% | 76.99% / 54.15% / 33.06% | −29.12% |
| Qwen3-14B | 95.30% / 94.92% / 95.00% | 84.60% / 82.80% / 82.40% | 100.00% / 100.00% / 100.00% | 75.43% / 51.05% / 26.77% | −19.40% |
| Qwen3-32B | 95.15% / 95.30% / 95.07% | 85.20% / 84.80% / 86.20% | 99.96% / 99.96% / 99.94% | 76.99% / 54.15% / 25.25% | −27.72% |

- **GSM8K** 共 1,319 题，**MATH-500** 共 500 题，均报告正确率。以 Qwen2.5-7B 的 BF16 结果为例，GSM8K 答对 1,212 题（91.89%），MATH-500 答对 383 题（76.60%）。GSM8K 按[统一判分规则](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md#精度评测)提取最终答案，忽略推理步骤中的 Markdown 标题。
- **32K RULER** 仅评测多键检索（NIAH，`niah_multikey_1`）和变量追踪（VT，`vt`），每项 500 题。每题按命中参考答案的比例计分，两项任务的平均分各占 50%。
- **[TurboQuant](https://arxiv.org/abs/2504.19874)** 用于量化 KV 缓存。主表采用 vLLM 的 [`turboquant_4bit_nc`](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/quantization/turboquant/config/)。首尾各两层保留 BF16，其余层的 K 和 V 均量化为 4 位。NC 表示范数校正（Norm Correction），用于减小 K 向量量化后的长度偏差。[实验明细](inquant/extensions/vllm_v2/turboquant/evidence/README.md)还列出 3-bit NC 的结果和 RULER 分项成绩。
- **32K KV 节省**按 `(1 − InQuant_DCU 有效 KV 字节数 / 对照方法有效 KV 字节数) × 100%` 计算。字节数取生成结束时各卡的[有效 KV 占用](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md#32k-有效-kv-占用)之和。[各方法的 KV 占用与计算示例](inquant/extensions/vllm_v2/turboquant/evidence/README.md#32k-kv-占用)
- **[SnapKV](https://arxiv.org/abs/2404.14469)** 根据输入末尾观察窗口的注意力分数保留 50% 的预填充 token，按实际保留的 K/V 张量统计字节。本实验使用 Transformers 4.53.3 和 KVPress 0.2.0 运行 SnapKV，使用 vLLM 运行 InQuant_DCU。为避免把框架差异计入耗时对比，SnapKV 仅参与 KV 空间比较。
- **32K 端到端耗时**使用合成口令检索请求，输入 32,640 个 token，忽略 EOS 并固定生成 128 个 token。该结果只描述定长单请求。对每轮的两组耗时中位数计算相对变化，先对四轮、再对六款模型等权平均。InQuant_DCU 相对 TurboQuant 4-bit NC 的耗时平均降低 **23.10%**。[逐轮耗时与计算方法](inquant/extensions/vllm_v2/turboquant/evidence/README.md#端到端耗时变化)
- 在同一组四轮测试中，InQuant_DCU 相对 **BF16** 的耗时平均降低 **0.34%**。在另行固定参数的[两轮 BF16 测试](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#与-bf16-的两轮计时)中，各模型每轮的耗时增加 3.60% 至 9.12%。两组测试的参数和输入安排见[实验设置](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md#32k-端到端耗时)。

## 复现评测与复算数据

[实验设置与指标说明](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md)列出各项测试的输入、对照方法及统计范围。

- **精度评测**按[题集准备、海光生成和配对判分](inquant/extensions/vllm_v2/QUALITY.md)复测 BF16 与 InQuant_DCU。GSM8K 与 MATH-500 使用指定的原始 JSONL，RULER 使用固定任务和种子。四种方法均可从仓库中的逐题结果复算精度。
- **SnapKV 空间测试**按[同题输入、定长生成与逐层核对](inquant/SNAPKV.md)复现。两道题各输入 32,640 个 token，固定生成 128 个 token。
- **LongBench** 的[逐题结果](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench)涵盖 Qwen3-8B、Qwen3-14B 和 Qwen3-32B，每款模型各测 16 道 Qasper 和 16 道 MuSiQue 题目。[run_longqa.py](inquant/extensions/vllm_v2/scripts/run_longqa.py) 的 `prepare` 和 `summary` 用于独立的 NarrativeQA 与 Qasper 测试。

以下命令仅需 Python 3.10 或更高版本的标准库，依次复算 [BF16 配对测试与 SnapKV 节省比例](inquant/extensions/vllm_v2/evidence/EVIDENCE.md)、[四种方法的逐题得分汇总](inquant/extensions/vllm_v2/turboquant/evidence/README.md#六款模型精度对比)和[四轮端到端耗时](inquant/extensions/vllm_v2/turboquant/evidence/README.md#复算端到端耗时)。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py --check
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify_quality.py --check-tables
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify.py --details
```

项目使用 [MIT 许可证](LICENSE)。数据集及外部依赖的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
