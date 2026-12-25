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

精度按 **BF16／InQuant_DCU** 展示。GSM8K 和 MATH-500 每格第一行是答对数，第二行是正确率。精度和 KV 空间采用 InQuant_DCU 交付配置。

| 模型 | GSM8K | MATH-500 | 32K RULER | KV 节省（对 SnapKV） | 端到端耗时变化（对 BF16） | 端到端耗时变化（对 TurboQuant 4-bit NC） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | 1,212／1,205<br>91.89%／91.36% | 383／384<br>76.60%／76.80% | 96.60%／94.92% | 54.15% | −0.68% | −24.64% |
| Qwen2.5-32B | 1,264／1,254<br>95.83%／95.07% | 409／406<br>81.80%／81.20% | 99.58%／99.56% | 54.15% | +1.33% | −18.74% |
| Qwen2.5-72B | 1,258／1,254<br>95.38%／95.07% | 423／419<br>84.60%／83.80% | 100.00%／100.00% | 54.15% | −0.13% | −18.99% |
| Qwen3-8B | 1,213／1,190<br>91.96%／90.22% | 406／404<br>81.20%／80.80% | 99.58%／99.34% | 54.15% | +6.48% | −29.12% |
| Qwen3-14B | 1,237／1,232<br>93.78%／93.40% | 423／414<br>84.60%／82.80% | 100.00%／100.00% | 51.05% | +1.18% | −19.40% |
| Qwen3-32B | 1,232／1,238<br>93.40%／93.86% | 426／424<br>85.20%／84.80% | 99.96%／99.96% | 54.15% | −0.69% | −27.72% |

六款模型在 BF16 对照组和 InQuant_DCU 交付配置下均通过 32K 固定输入测试，读入 32,640 个 token、生成 128 个 token 并命中检索答案。

- **精度**。GSM8K 测 1,319 题，MATH-500 测 500 题。32K RULER 测多键检索和变量追踪，各 500 题，按参考答案的命中比例计分，两项等权。
- **SnapKV 空间对照**。SnapKV 根据 prompt 尾部观察窗口的注意力筛选要保留的 token。实验在同一海光环境分别运行 Transformers 4.53.3 上的 KVPress 0.2.0 SnapKV 和 vLLM 上的 InQuant_DCU。SnapKV 保留 50% 的 prefill token，两路使用相同的 32K 请求和输出长度。生成结束时，SnapKV 按实际保留的 K/V 张量计字节，InQuant_DCU 按压缩 K/V、页元数据和 BF16 保留部分计字节。多卡汇总各卡的有效 KV 字节。[SnapKV 论文](https://arxiv.org/abs/2404.14469) · [实测脚本](inquant/scripts/run_eval.py)
- **端到端计时**。从请求提交给 vLLM 到收到最后一个生成 token，包含调度、prefill 和 decode。BF16 对照列报告各模型的最佳诊断配置相对同批 BF16 的中位耗时变化，负值表示更快。固定交付配置的两轮耗时也保留在证据中。[各列详细口径](inquant/extensions/vllm_v2/DCU_DELIVERY_SUMMARY.md) · [两轮正式计时与候选补测](inquant/extensions/vllm_v2/evidence/EVIDENCE.md)
- **TurboQuant 端到端对照**。同一模型使用相同的 BF16 权重、卡组、32K 输入输出负载和每卡 KV 池预算。vLLM TurboQuant 开启范数校正，首尾各两层保留 BF16。各方法分别选参后固定配置，按两组输入各跑正反两轮。每轮每路预热两次、计时五次，取中位耗时。表中列出 InQuant_DCU 相对 TurboQuant 4-bit NC 的四轮平均耗时变化，负值表示更快。六款模型等权平均，端到端耗时降低 **23.10%**。[逐轮耗时与 3-bit NC 补充对照](inquant/extensions/vllm_v2/turboquant/evidence/README.md)

## 复现评测与复算数据

- **GSM8K、MATH-500 和 RULER**。先冻结题目和分词器。RULER 的输入用生成脚本准备，两路使用同一份冻结输入，最后按题号对齐计分。MATH-500 使用 `math-verify==0.8.0`。[题目冻结](inquant/extensions/vllm_v2/scripts/prepare_quality.py) · [RULER 输入生成](inquant/scripts/prepare_benchmarks.py) · [执行评测](inquant/extensions/vllm_v2/scripts/run_quality.py) · [配对结果](inquant/extensions/vllm_v2/scripts/compare_quality.py)
- **SnapKV**。在海光环境安装 `inquant[hf,press]`，用 `run_eval.py` 的 `--compression-ratio 0.5` 跑同一组预先分词的 32K 请求并记录有效 KV 字节。[SnapKV 运行脚本](inquant/scripts/run_eval.py)
- **LongBench**。仓库保留 Qwen3-8B、14B、32B 各 32 题的 Qasper 和 MuSiQue 配对结果。使用原实验的冻结输入可调用 `run` 重放。脚本的 `prepare` 和 `summary` 子命令适用于另行准备的 NarrativeQA 和 Qasper 配对实验。[运行脚本](inquant/extensions/vllm_v2/scripts/run_longqa.py) · [逐题证据与汇总](inquant/extensions/vllm_v2/evidence/EVIDENCE.md#longbench)

使用 Python 3.10 或更高版本即可从仓库数据复算正式结果与候选耗时。

```bash
python -B inquant/extensions/vllm_v2/scripts/recompute_delivery.py
python -B inquant/extensions/vllm_v2/turboquant/evidence/verify.py
```

项目使用 [MIT 许可证](LICENSE)。数据集及外部依赖的来源见[第三方声明](THIRD_PARTY_NOTICES.md)。
