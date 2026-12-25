# InQuant_DCU

InQuant_DCU 是面向海光 BW gfx936 的 KV 缓存压缩实现，通过海光插件接入 vLLM Model Runner V2。模型权重保持 BF16，历史 KV 用 K4/V2 压缩，压缩页由 vLLM 统一分配和回收。实测覆盖六款稠密 Qwen2.5 和 Qwen3 模型，使用 eager、单活动请求、64-token 页和 128 维 attention head。

Prefill 先用 BF16 K/V 计算当前请求的因果 attention，再把完整页压缩封存。Decode 每步读取压缩的历史页，并与 BF16 保留的前四个 sink token 和尚未封页的尾部一起计算。

K 为每个通道分配一个 4-bit 槽。每页的每个 KV head 自适应选择 8 或 16 对通道进行借槽。每对中的显著通道用 8-bit 量化码存储，高 4 位写入自己的槽，低 4 位写入配对通道借出的槽。解码时拼回显著通道的 8-bit 码，用采样均值近似恢复被借槽通道。其余 K 通道用 4-bit 量化。V 使用逐 token 的 2-bit 分组仿射量化，组宽通常为 64，Qwen3-14B 的实测组宽为 32。

英伟达 GPU 的实现与实验见独立仓库 [InQuant-open-source](https://github.com/ISCS-ZJU/InQuant-open-source)。

## 安装和检查

在已经装好海光驱动、DTK、PyTorch、Triton、OpenDAS vLLM 及海光插件的环境中安装。实测环境使用 Ubuntu 22.04、Python 3.12、DTK 26.10 和 OpenDAS vLLM 0.28.1。完整版本和源码提交见[环境锁](inquant/extensions/vllm_v2/runtime-lock.json)。以下命令在本仓库根目录运行。

```bash
python -m pip install --no-deps -e inquant -e inquant/extensions/vllm_v2
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops,inquant_v2
checks=inquant/extensions/vllm_v2/scripts
python "$checks/check_allocator.py" --output outputs/dcu/allocator.json
python "$checks/check_operators.py" --output outputs/dcu/operators.json
python "$checks/check_value_packing.py" --output outputs/dcu/value-packing.json
```

这些检查覆盖海光 Worker 的页分配与回收、Triton 写页、融合解码和 V 量化。张量并行另有双卡、四卡检查。离线检查 vLLM wheel 的接口时，可给 `check_allocator.py` 加 `--inspect-runtime /path/to/opendas-vllm.whl`。[张量并行检查](inquant/extensions/vllm_v2/scripts/check_tensor_parallel.py) · [组合检查入口](inquant/extensions/vllm_v2/scripts/run_dcu_audit.py)

可以在独立 Python 环境运行 CPU 回归测试。

```bash
python -m pip install -e "inquant[test]" -e inquant/extensions/vllm_v2
python -m pytest inquant/tests inquant/extensions/vllm_v2/tests -q
```

## 运行 32K 配对测试

以下示例在一张海光卡运行 Qwen2.5-7B-Instruct。将 `model` 指向已下载的本地权重目录。对照组和 InQuant_DCU 使用相同的输入、输出长度和 3 GiB KV 池。每路预热两次，计时五次。正式复现时再交换两路顺序跑第二轮，并给结果文件另取文件名。

```bash
checks=inquant/extensions/vllm_v2/scripts
model=/path/to/Qwen2.5-7B-Instruct
common=(--model "$model" --prompt-lengths 32640 --decode-tokens 128
        --max-model-len 32768 --block-size 64 --kv-cache-memory-bytes 3221225472
        --keys 87264 31957 --warmups-per-length 2 --repetitions 5)
python "$checks/run_validation.py" --mode bf16 --output outputs/dcu/bf16.json "${common[@]}"
python "$checks/run_validation.py" --mode InQuant_DCU --donor triton --donor-policy min_error \
    --borrow-pairs adaptive --adaptive-k-writer triton --value-backend triton \
    --tile 32 --seal-batch-pages 128 --output outputs/dcu/InQuant_DCU.json "${common[@]}"
python "$checks/compare_validation.py" outputs/dcu/bf16.json outputs/dcu/InQuant_DCU.json
```

多卡运行用 `--tensor-parallel-size` 指定并行度，KV 池预算按卡设置。复现 Qwen3-14B 时用 `--value-group-size 32`。需要下载权重时，先安装 `inquant[download]`，再用下载脚本的 `--repo`、`--revision`、`--destination` 和 `--manifest` 选定检查点并记录文件指纹。[模型下载脚本](inquant/scripts/download_model.py)

同一环境下可运行 32K TurboQuant 端到端对照。脚本按模型设置张量并行度、每卡 KV 池和各方法的参数，依次运行四轮。每次复测使用新的输出目录。[运行参数与逐轮顺序](inquant/extensions/vllm_v2/turboquant/README.md)

```bash
python inquant/extensions/vllm_v2/turboquant/run_32k.py \
  --model Qwen2.5-7B-Instruct --weights "$model" --output outputs/dcu/turboquant-7b
```

## 实验结果

精度三列按 **BF16 / InQuant_DCU / TurboQuant 4-bit NC** 的顺序列出。KV 节省列依次给出 InQuant_DCU 相对 **BF16 / SnapKV / TurboQuant 4-bit NC** 节省的空间比例。

| 模型 | GSM8K | MATH-500 | 32K RULER | 32K KV 节省 | 端到端耗时变化（对 TurboQuant 4-bit NC） |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 91.89% / 91.36% / 90.83% | 76.60% / 76.80% / 75.00% | 96.60% / 94.92% / 96.24% | 76.99% / 54.15% / 37.33% | −24.64% |
| Qwen2.5-32B | 95.83% / 95.07% / 95.60% | 81.80% / 81.20% / 82.40% | 99.58% / 99.56% / 99.56% | 76.99% / 54.15% / 25.25% | −18.74% |
| Qwen2.5-72B | 95.38% / 95.07% / 95.30% | 84.60% / 83.80% / 82.60% | 100.00% / 100.00% / 100.00% | 76.99% / 54.15% / 22.94% | −18.99% |
| Qwen3-8B | 91.96% / 90.22% / 91.66% | 81.20% / 80.80% / 78.40% | 99.58% / 99.34% / 99.36% | 76.99% / 54.15% / 33.06% | −29.12% |
| Qwen3-14B | 93.78% / 93.40% / 92.95% | 84.60% / 82.80% / 82.40% | 100.00% / 100.00% / 100.00% | 75.43% / 51.05% / 26.77% | −19.40% |
| Qwen3-32B | 93.40% / 93.86% / 93.18% | 85.20% / 84.80% / 86.20% | 99.96% / 99.96% / 99.94% | 76.99% / 54.15% / 25.25% | −27.72% |

- **GSM8K** 共 1,319 题，**MATH-500** 共 500 题，均报告正确率。以 Qwen2.5-7B 的 BF16 结果为例，GSM8K 的 91.89% 对应答对 1,212 题，MATH-500 的 76.60% 对应答对 383 题。
- **32K RULER** 仅包含多键检索（NIAH，`niah_multikey_1`）和变量追踪（VT，`vt`）。每题按找回的参考答案比例计分，两个任务的平均分各占 50%。
- **[TurboQuant](https://arxiv.org/abs/2504.19874)** 是一种在线向量量化方法。本实验使用 vLLM 的 [`turboquant_4bit_nc`](https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/quantization/turboquant/config/) 压缩 KV 缓存。首尾各两层保留 BF16，其余层的 K 和 V 均量化为 4 位，并对 K 启用范数校正（NC）。3-bit NC 的精度、KV 占用、端到端耗时及 NIAH 和 VT 分项成绩见[实验明细](inquant/extensions/vllm_v2/turboquant/evidence/README.md)。
- **32K KV 节省**按 `(1 − InQuant_DCU 有效 KV 字节数 / 对照方法有效 KV 字节数) × 100%` 计算。生成结束时汇总各卡的有效 KV 字节，不计空闲缓存池和模型权重。InQuant_DCU 计入压缩 K/V、页元数据和保留的 BF16 K/V。[各方法的 KV 占用与计算示例](inquant/extensions/vllm_v2/turboquant/evidence/README.md#32k-kv-占用)
- **[SnapKV](https://arxiv.org/abs/2404.14469)** 根据输入末尾观察窗口的注意力保留 50% 的 prefill token，按实际保留的 K/V 张量统计字节。SnapKV（Transformers 4.53.3、KVPress 0.2.0）与 InQuant_DCU（vLLM）在同一海光环境下使用相同的 32K 请求和输出长度。[实测脚本](inquant/scripts/run_eval.py)
- **32K 端到端耗时**从向 vLLM 提交 32,640 个输入 token 算起，到收到第 128 个生成 token 为止，包括调度、prefill、KV 缓存处理和 decode。同一模型使用相同的 BF16 权重、卡组和每卡 KV 池预算。各方法选参后固定配置，每轮预热 2 次、计时 5 次，取中位数。表中列出 InQuant_DCU 相对 TurboQuant 4-bit NC 的四轮平均耗时变化，负值表示 InQuant_DCU 更快。六款模型等权平均，耗时降低 **23.10%**。[逐轮耗时与计算方法](inquant/extensions/vllm_v2/turboquant/evidence/README.md#端到端耗时变化)

## 复现评测与复算数据

- **GSM8K、MATH-500 和 RULER**。先冻结题目和分词器。用生成脚本准备 RULER 输入，按题号对齐各方法的结果后计分。MATH-500 使用 `math-verify==0.8.0`。[题目冻结](inquant/extensions/vllm_v2/scripts/prepare_quality.py) · [RULER 输入生成](inquant/scripts/prepare_benchmarks.py) · [执行评测](inquant/extensions/vllm_v2/scripts/run_quality.py) · [配对结果](inquant/extensions/vllm_v2/scripts/compare_quality.py)
- **SnapKV**。在海光环境安装 `inquant[hf,press]`，用 `run_eval.py` 的 `--compression-ratio 0.5` 跑同一组预先分词的 32K 请求并记录有效 KV 字节。[SnapKV 运行脚本](inquant/scripts/run_eval.py)
- **LongBench**。仓库保留 Qwen3-8B、14B、32B 各 32 题的 Qasper 和 MuSiQue 配对结果。使用原实验的冻结输入可调用 `run` 重放。脚本的 `prepare` 和 `summary` 子命令适用于另行准备的 NarrativeQA 和 Qasper 配对实验。[运行脚本](inquant/extensions/vllm_v2/scripts/run_longqa.py) · [逐题证据与汇总](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench)

使用 Python 3.10 或更高版本运行以下脚本。`recompute_delivery.py` 复算 BF16 和 InQuant_DCU 的精度、32K 测试结果以及相对 SnapKV 的 KV 节省比例。`verify.py` 复算 InQuant_DCU 相对 TurboQuant 的端到端耗时变化。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify.py
```

项目使用 [MIT 许可证](LICENSE)。数据集及外部依赖的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
