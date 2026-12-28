# InQuant_DCU

InQuant_DCU 通过海光插件接入 vLLM Model Runner V2，在海光 BW（gfx936）上以 K4/V2 压缩 KV 缓存，模型权重保持 BF16。

在六款 Qwen2.5 和 Qwen3 稠密模型的 32K 单请求测试中，InQuant_DCU 的**有效 KV 占用比 BF16 低 75.43% 至 76.99%**。这个比例按各卡有效 KV 字节数之和计算，整卡显存峰值另计。

[查看实验结果](#实验结果) · [单卡试跑](#快速开始) · [用 Python 复算](#复现评测与复算数据) · [完整复现指南](inquant/extensions/vllm_v2/REPRODUCE.md)

<details>
<summary>K4/V2 如何压缩缓存</summary>

vLLM 统一分配和回收缓存页。预填充（prefill）阶段先用 BF16 的 K 和 V 计算因果注意力，再压缩并封存完整的缓存页。解码（decode）阶段同时读取压缩的历史页和两部分保留为 BF16 的内容，即开头的 4 个 token（sink tokens）与末尾尚未封页的 token。

- **K 的自适应借槽**为每个通道分配一个 4-bit 槽。每个 KV 头在每页中选择 8 或 16 对通道。每对中的显著通道使用 8-bit 量化码，高 4 位写入自己的槽，低 4 位写入配对通道借出的槽。解码时拼回 8-bit 量化码，用采样均值近似恢复借出槽位的通道。其余通道使用 4-bit 量化。
- **V 的分组量化**对每个 token 使用 2-bit 分组仿射量化。Qwen3-14B 每组 32 个通道，其余五款模型每组 64 个通道。

</details>

## 快速开始

单卡试跑需要一张海光 BW。请先[下载并核验 Qwen2.5-7B-Instruct 权重](inquant/extensions/vllm_v2/REPRODUCE.md#下载并核验模型)，以下示例使用同一目录 `models/Qwen2.5-7B-Instruct`。

**安装插件**

在已配置驱动、DTK、PyTorch、Triton、OpenDAS vLLM 和海光插件的环境中，从仓库根目录用 Bash 执行以下命令。[实测环境](inquant/extensions/vllm_v2/runtime-lock.json)使用 DTK 26.10 和 OpenDAS vLLM 0.28.1。`--no-deps` 用于保留海光环境中的依赖。

```bash
python -m pip install --no-deps -e inquant -e inquant/extensions/vllm_v2
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops,inquant_v2
```

**运行一条请求**

将 `model` 指向本地权重目录。脚本自动生成一道口令检索题，预热一次，再测试一次。

```bash
model=models/Qwen2.5-7B-Instruct
python inquant/extensions/vllm_v2/scripts/run_validation.py \
  --model "$model" --mode InQuant_DCU --prompt-lengths 255 --repetitions 1 \
  --borrow-pairs adaptive --donor triton --adaptive-k-writer triton --value-backend triton \
  --kv-cache-memory-bytes 3221225472 --output outputs/dcu/quickstart.json
```

命令正常退出且 `outputs/dcu/quickstart.json` 中的 `requests[0].correct` 为 `true`，表示口令命中。部署排错和 CPU 测试见[专项检查与回归测试](inquant/extensions/vllm_v2/CHECKS.md)。

## 实验结果

- 精度三列按 **BF16 / InQuant_DCU / TurboQuant 4-bit NC** 排列。
- KV 节省列依次给出 InQuant_DCU 相对 **BF16 / SnapKV / TurboQuant 4-bit NC** 的节省比例。
- 最后一列是 InQuant_DCU 相对 TurboQuant 4-bit NC 的 32K 单请求耗时变化，取四轮平均。负值表示 InQuant_DCU 更快。

| 模型 | GSM8K | MATH-500 | 32K RULER | 32K KV 节省 | 端到端耗时变化（对 TurboQuant 4-bit NC） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 91.89% / 91.36% / 90.90% | 76.60% / 76.80% / 75.00% | 96.60% / 94.92% / 96.24% | 76.99% / 54.15% / 37.33% | −24.64% |
| Qwen2.5-32B | 95.83% / 95.07% / 95.60% | 81.80% / 81.20% / 82.40% | 99.58% / 99.56% / 99.56% | 76.99% / 54.15% / 25.25% | −18.74% |
| Qwen2.5-72B | 95.38% / 95.30% / 95.45% | 84.60% / 83.80% / 82.60% | 100.00% / 100.00% / 100.00% | 76.99% / 54.15% / 22.94% | −18.99% |
| Qwen3-8B | 93.63% / 92.65% / 93.40% | 81.20% / 80.80% / 78.40% | 99.58% / 99.34% / 99.36% | 76.99% / 54.15% / 33.06% | −29.12% |
| Qwen3-14B | 95.30% / 94.92% / 95.00% | 84.60% / 82.80% / 82.40% | 100.00% / 100.00% / 100.00% | 75.43% / 51.05% / 26.77% | −19.40% |
| Qwen3-32B | 95.15% / 95.30% / 95.07% | 85.20% / 84.80% / 86.20% | 99.96% / 99.96% / 99.94% | 76.99% / 54.15% / 25.25% | −27.72% |

**端到端时延**

端到端耗时测试在32K定长单请求负载下进行。计时使用合成口令检索请求，每次输入 32,640 个 token，忽略 EOS 并固定生成 128 个 token。每轮先用两种方法的耗时中位数计算相对变化，再对四轮、六款模型依次等权平均。InQuant_DCU 相对 TurboQuant 4-bit NC 的耗时平均降低 **23.10%**。

在同一组四轮测试中，InQuant_DCU 相对 **BF16** 的耗时平均降低 **0.34%**。在另行固定参数的[两轮 BF16 测试](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#与-bf16-的两轮计时)中，各模型每轮的耗时增加 3.60% 至 9.12%。

**精度与空间**

- GSM8K 共 1,319 题，MATH-500 共 500 题，报告正确率。32K RULER 只测多键检索和变量追踪，每项 500 题。每题按命中参考答案的比例计分，两项任务等权。
- 有效 KV 占用取生成结束时各卡的有效 KV 字节数之和。节省比例按 `(1 − InQuant_DCU 有效字节数 / 对照有效字节数) × 100%` 计算。SnapKV 在本实验中保留 50% 的预填充 token，仅参与空间比较。算法见 [SnapKV 论文](https://arxiv.org/abs/2404.14469)。
- 主表使用 vLLM 的 [`turboquant_4bit_nc`](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/quantization/turboquant/config/)，首尾各两层保留 BF16。NC 表示范数校正。算法背景见 [TurboQuant 论文](https://arxiv.org/abs/2504.19874)。

[实验设置与指标](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md) · [四种方法的实验明细](inquant/extensions/vllm_v2/turboquant/evidence/README.md) · [LongBench 补充结果](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench)

## 复现评测与复算数据

**只核对公开数字**

在仓库根目录使用 Python 3.10 或更高版本的标准库即可，无需权重或 DCU。三条命令依次复算 BF16 配对结果与 SnapKV 节省比例，核对四种方法的逐题得分与文档表格，输出四轮耗时明细。它们读取已发布的数据，不会重新生成回答或判题。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py --check
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify_quality.py --check-tables
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify.py --details
```

**在自己的设备上重测**

| 想做什么 | 从哪里开始 |
| --- | --- |
| 从原题生成四种方法的回答并判分 | [精度评测](inquant/extensions/vllm_v2/QUALITY.md) |
| 查看主表耗时测试的模型参数与轮次 | [32K 四路计时指南](inquant/extensions/vllm_v2/turboquant/README.md#在海光-dcu-上运行) |
| 重测相对 SnapKV 的空间节省 | [SnapKV 空间测试](inquant/SNAPKV.md) |
| 只比较 BF16 与 InQuant_DCU | [32K 两路配对测试](#运行-32k-配对测试) |

请为 CPU 测试、题目准备与判分、SnapKV 空间测试使用独立于 DCU 推理栈的环境。

### 复测主表耗时（四路）

在快速开始的推理环境中，用以下命令测试 BF16、InQuant_DCU、TurboQuant 4-bit NC 和 3-bit NC。每轮运行全部四种方法，共四轮。每次运行请指定尚未创建的输出目录。

```bash
model=models/Qwen2.5-7B-Instruct
python inquant/extensions/vllm_v2/turboquant/run_32k.py \
  --model Qwen2.5-7B-Instruct --weights "$model" --output outputs/dcu/turboquant-7b
```

## 运行 32K 配对测试

此示例只比较 BF16 与 InQuant_DCU。Qwen2.5-7B 的两路测试每批封存 128 页，主表四路计时每批封存 512 页。两组测试的参数和用途不同。

沿用快速开始的推理环境。两种方法使用相同的输入，均生成 128 个 token，每卡 KV 池预算为 3 GiB，各预热 2 次、计时 5 次。复测第二轮时，交换两条运行命令的顺序，并更换输出文件名。

```bash
checks=inquant/extensions/vllm_v2/scripts
model=models/Qwen2.5-7B-Instruct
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

多卡运行用 `--tensor-parallel-size` 指定并行度，KV 池预算按卡设置。复现 Qwen3-14B 时用 `--value-group-size 32`。

---

英伟达 GPU 的实现和实验结果见 [ISCS-ZJU/InQuant](https://github.com/ISCS-ZJU/InQuant)。

项目使用 [MIT 许可证](LICENSE)。数据集及外部依赖的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
