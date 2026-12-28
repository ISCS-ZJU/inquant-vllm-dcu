# InQuant_DCU

InQuant_DCU 通过海光插件接入 vLLM Model Runner V2，在海光 BW gfx936 上压缩 KV 缓存。模型权重保持 BF16，历史 KV 采用 K4/V2 量化。vLLM 统一分配和回收缓存页。实验覆盖六款 Qwen2.5 和 Qwen3 稠密模型。

预填充（prefill）阶段先用 BF16 的 K 和 V 计算因果注意力，再压缩并封存完整的缓存页。解码（decode）阶段同时读取压缩的历史页和两部分保留为 BF16 的内容，即开头的 4 个 token（sink tokens）与末尾尚未封页的 token。

- **K 的自适应借槽**为每个通道分配一个 4-bit 槽。每个 KV 头在每页中选择 8 或 16 对通道。每对中的显著通道使用 8-bit 量化码，高 4 位写入自己的槽，低 4 位写入配对通道借出的槽。解码时拼回 8-bit 量化码，用采样均值近似恢复借出槽位的通道。其余通道使用 4-bit 量化。
- **V 的分组量化**对每个 token 使用 2-bit 分组仿射量化。Qwen3-14B 每组 32 个通道，其余五款模型每组 64 个通道。

英伟达 GPU 的实现和实验结果见 [ISCS-ZJU/InQuant](https://github.com/ISCS-ZJU/InQuant)。

## 快速开始

单卡试跑需要一张海光 BW（gfx936）和 [Qwen2.5-7B-Instruct 权重](inquant/MODELS.md)。只想[复算公开结果](#复现评测与复算数据)时，用 Python 3.10 或更高版本即可。

要从原题生成回答、重测 32K 耗时和 KV 占用，请看[完整复现指南](inquant/extensions/vllm_v2/REPRODUCE.md)。

**安装插件**

在配好驱动、DTK、PyTorch、Triton、OpenDAS vLLM 和海光插件的环境中，从仓库根目录执行以下命令。实测使用 [DTK 26.10 和 OpenDAS vLLM 0.28.1](inquant/extensions/vllm_v2/runtime-lock.json)。

```bash
python -m pip install --no-deps -e inquant -e inquant/extensions/vllm_v2
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops,inquant_v2
```

`--no-deps` 保留海光环境中的依赖。[精度准备与判分](inquant/extensions/vllm_v2/QUALITY.md)、[SnapKV](inquant/SNAPKV.md) 和 CPU 测试请使用独立环境。

**单卡试跑（可选）**

将 `model` 指向本地权重目录。脚本自动生成口令检索题，预热一次，再测试一次。

```bash
model=models/Qwen2.5-7B-Instruct
python inquant/extensions/vllm_v2/scripts/run_validation.py \
  --model "$model" --mode InQuant_DCU --prompt-lengths 255 --repetitions 1 \
  --borrow-pairs adaptive --donor triton --adaptive-k-writer triton --value-backend triton \
  --kv-cache-memory-bytes 3221225472 --output outputs/dcu/quickstart.json
```

在 `outputs/dcu/quickstart.json` 中，`requests[0].correct` 为 `true` 表示口令命中。可用 `--prompt-lengths` 和 `--decode-tokens` 调整输入和输出长度。

[32K 配对测试](#运行-32k-配对测试) · [TurboQuant 四路对照](inquant/extensions/vllm_v2/turboquant/README.md#在海光-dcu-上运行) · [专项检查与回归测试](inquant/extensions/vllm_v2/CHECKS.md)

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

- **精度评测**按[题集准备、海光生成和配对判分](inquant/extensions/vllm_v2/QUALITY.md)复测 BF16、InQuant_DCU、TurboQuant 4-bit NC 和 3-bit NC。四种方法共用同一份输入和判分规则。
- **SnapKV 空间测试**按[同题输入、定长生成与逐层核对](inquant/SNAPKV.md)复现。两道题各输入 32,640 个 token，固定生成 128 个 token。
- **LongBench** 的[逐题结果](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench)涵盖 Qwen3-8B、Qwen3-14B 和 Qwen3-32B，每款模型各测 16 道 Qasper 和 16 道 MuSiQue 题目。[run_longqa.py](inquant/extensions/vllm_v2/scripts/run_longqa.py) 的 `prepare` 和 `summary` 用于独立的 NarrativeQA 与 Qasper 测试。

以下命令仅需 Python 3.10 或更高版本的标准库，依次复算 [BF16 配对测试与 SnapKV 节省比例](inquant/extensions/vllm_v2/evidence/EVIDENCE.md)、[四种方法的逐题得分汇总](inquant/extensions/vllm_v2/turboquant/evidence/README.md#六款模型精度对比)和[四轮端到端耗时](inquant/extensions/vllm_v2/turboquant/evidence/README.md#复算端到端耗时)。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py --check
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify_quality.py --check-tables
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify.py --details
```

项目使用 [MIT 许可证](LICENSE)。数据集及外部依赖的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
