# SnapKV 32K 空间测试

用两道相同的口令题比较 SnapKV 和 InQuant_DCU 在生成结束时的**全卡有效 KV 字节数**。下面的命令运行 SnapKV，并与[逐题记录](extensions/vllm_v2/evidence/measurements.json)中的 InQuant_DCU 字节数配对。两者分别使用 Transformers 和 vLLM，结果仅用于空间对比。

## 准备环境和模型

在独立的 Transformers 环境中安装与海光 DTK 配套的 PyTorch，再从仓库根目录执行以下 Bash 命令。SnapKV 使用 Transformers 4.53.3 和 KVPress 0.2.0。请先[下载模型](MODELS.md)，将 `weights` 指向完整的本地权重目录，按表选择 `model` 和实际分配的卡号 `cards`。

| `model` | SnapKV 卡数 | `cards` 示例 |
| --- | ---: | --- |
| Qwen2.5-7B-Instruct | 1 | `0` |
| Qwen3-8B | 1 | `0` |
| Qwen3-14B | 1 | `0` |
| Qwen2.5-32B-Instruct | 2 | `0,1` |
| Qwen3-32B | 2 | `0,1` |
| Qwen2.5-72B-Instruct | 4 | `0,1,2,3` |

```bash
set -euo pipefail
python -m pip install -e "inquant[hf,press]"
model=Qwen2.5-7B-Instruct
weights="/models/$model"
cards=0
export HIP_VISIBLE_DEVICES="$cards" CUDA_VISIBLE_DEVICES="$cards"
out="outputs/snapkv/$model"
mkdir -p "$out"
python inquant/extensions/vllm_v2/turboquant/verify_runtime.py \
  --model "$model" --weights "$weights"
```

## 生成输入、运行和核对

[输入生成器](scripts/snapkv_32k.py)调用 [32K 口令模板](extensions/vllm_v2/scripts/run_validation.py)，依次生成 `87264` 和 `31957` 两题。Qwen3 关闭思考。每题输入 32,640 个 token，生成器逐题核对[输入 token 的 SHA-256](extensions/vllm_v2/turboquant/runtime.json)。[定长配置](configs/snapkv_32k.json)使用 BF16 和 SDPA，去除预填充 token 的 50%，不预热，每题单独运行一次。即使提前遇到 EOS，也生成满 128 个 token。

```bash
python inquant/scripts/snapkv_32k.py prepare \
  --model "$model" --weights "$weights" --output "$out/inputs.jsonl"

shard=()
case "$model" in
  *32B*|*72B*) shard=(--shard-snapkv) ;;
esac
python inquant/scripts/run_eval.py \
  --config inquant/configs/snapkv_32k.json --model "$weights" \
  --data "$out/inputs.jsonl" --output "$out/results.jsonl" "${shard[@]}"

python inquant/scripts/snapkv_32k.py check \
  --model "$model" --records "$out/results.jsonl"
```

首次执行时使用新的输出目录。若运行中断，保留输入文件，给 `run_eval.py` 加 `--resume` 再执行运行和核对命令。续跑会先检查已有记录的配置、题目、生成长度和各层缓存。

## 如何读结果

每层预填充保留 16,320 行。最后生成的 token 尚未作为输入写入缓存，所以每层最终有 `16,320 + 128 − 1 = 16,447` 行。检查程序核对两题的输入摘要、定长输出、压缩状态、逐层形状和字节数，并列出每张逻辑卡上的有效字节数。

- SnapKV 每层最终有效字节数为 `16,447 × KV 头数 × 128 × 2（K、V）× 2（BF16 字节数）`。所有层求和得到 `snapkv_effective_bytes`。
- `inquant_savings_pct` 为 `(1 − published_inquant_effective_bytes / snapkv_effective_bytes) × 100`。Qwen3-14B 的 SnapKV 使用单卡，InQuant_DCU 使用两卡张量并行，比较时均合计全卡数据。预留池、工作区和整卡显存峰值另计。

KVPress 0.2.0 在 SDPA 未返回注意力权重时用 `q_proj` 重算评分查询，省略了 Qwen3 的 `q_norm`。这可能影响保留哪些位置，固定预算下的保留行数不变。
