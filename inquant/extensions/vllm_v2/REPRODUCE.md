# 复现六款模型的评测

以下 Bash 命令均在仓库根目录执行。按目标选择入口。

| 目标 | 需要的资源 | 操作 |
| --- | --- | --- |
| 核对首页数字 | Python 3.10 或更高版本 | [复算公开结果](#复算公开结果) |
| 重新生成回答并判分 | CPU、海光 DCU、模型权重 | [准备模型和环境](#重新测量前的准备) → [四种方法的精度评测](#从原题生成回答并判分) |
| 重测耗时和 KV 节省 | 海光 DCU、模型权重 | [准备模型和环境](#重新测量前的准备) → [32K 四路测试](#重新测量-32k-端到端耗时) → [空间对照与汇总](#汇总-kv-占用与六模型耗时) |

## 复算公开结果

以下命令依次复算 BF16 配对结果与 SnapKV 节省比例，核对四种方法的逐题得分与文档表格，检查有效 KV 字节数并输出四轮耗时明细。它们读取仓库中的数据，不加载模型，也不重新判题。

```bash
ext=inquant/extensions/vllm_v2
python -B "$ext/scripts/recompute_delivery.py" --check
python -B "$ext/turboquant/evidence/verify_quality.py" --check-tables
python -B "$ext/turboquant/evidence/verify.py" --details
```

三条命令均应正常退出。每款模型、每种方法有 2,819 条逐题得分，六款模型共 480 条正式计时请求。[首页结果表](../../../README.md#实验结果)中的 TurboQuant 采用 4-bit NC（TQ4）。[四种方法的实验明细](turboquant/evidence/README.md)还列出 3-bit NC（TQ3）、RULER 分项和每轮耗时变化。

## 重新测量前的准备

每次选择下表中的一款模型。复现全部结果时，对六款模型分别完成各项测试，最后统一汇总。TP 为 vLLM 张量并行度，预算为**每卡** KV 池上限。精度三项依次为 GSM8K、MATH-500、RULER。最后一列是 Transformers 运行 SnapKV 的用卡数。以 Qwen3-8B 为例，GSM8K 需要两卡、每卡 3 GiB，MATH-500 用单卡 3 GiB，RULER 和 32K 耗时测试用单卡 5 GiB。

| 模型名 `name` | 精度 TP | 精度预算（GiB） | 32K 计时 TP | 计时预算（GiB） | InQuant_DCU 的 V 组宽 | SnapKV 卡数 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-7B-Instruct | 1 / 1 / 1 | 3 / 3 / 3 | 1 | 3 | 64 | 1 |
| Qwen2.5-32B-Instruct | 2 / 2 / 2 | 5 / 5 / 5 | 2 | 5 | 64 | 2 |
| Qwen2.5-72B-Instruct | 4 / 4 / 4 | 5 / 5 / 5 | 4 | 5 | 64 | 4 |
| Qwen3-8B | 2 / 1 / 1 | 3 / 3 / 5 | 1 | 5 | 64 | 1 |
| Qwen3-14B | 2 / 2 / 2 | 3 / 3 / 3 | 2 | 3 | 32 | 1 |
| Qwen3-32B | 2 / 2 / 2 | 5 / 5 / 5 | 2 | 5 | 64 | 2 |

### 下载并核验模型

按[模型下载与验证](../../MODELS.md)创建下载环境 `.venv-download`。下载脚本按模型名选择固定提交。切换模型时修改 `name`，换终端时重新设置 `name`、`model` 和 `ext`。已有完整权重时，可跳过下载，直接核对文件清单。

```bash
set -euo pipefail
name=Qwen2.5-7B-Instruct
model="$PWD/models/$name"
ext="$PWD/inquant/extensions/vllm_v2"
.venv-download/bin/python inquant/scripts/download_model.py \
  --repo "Qwen/$name" --destination "$model" --manifest "results/$name.json"
(cd "$model" && sha256sum --strict -c "$ext/turboquant/checksums/$name.sha256")
```

### 选择环境

| 用途 | 安装与检查 |
| --- | --- |
| 准备题目和判分 | [CPU 环境](QUALITY.md#环境与输入)，使用 Python 3.12、Transformers 4.53.3 和 math-verify 0.8.0。RULER 另装 `benchmarks` 依赖。 |
| 生成回答和四路计时 | 海光 BW gfx936，使用[实测环境](runtime-lock.json)和 Transformers 5.23.0。精度评测按 [DCU 校验与生成](QUALITY.md#dcu-校验与生成)安装两个本地包并核对源码。仅测 32K 时也可按[快速开始](../../../README.md#快速开始)安装。 |
| SnapKV 空间测试 | [独立的海光 PyTorch 环境](../../SNAPKV.md#准备环境和模型)，使用 Transformers 4.53.3 和 KVPress 0.2.0。 |

请保留 vLLM 环境中的海光配套依赖。若同时设置 `HIP_VISIBLE_DEVICES` 和 `CUDA_VISIBLE_DEVICES`，两者应包含相同的卡并保持相同顺序。按精度指南启动前需核验源码和权重，32K 四路脚本会自动预检。部署排错见[专项检查与回归测试](CHECKS.md)。

## 从原题生成回答并判分

按[精度评测](QUALITY.md)使用同一 Git 提交或同一份源码 ZIP 准备 CPU 和 DCU 环境。默认工作目录为 `work="$PWD/outputs/quality/$name"`。同一模型、同一任务的四种方法共用 `$work/$task.json`，各自保存 SQLite 进度和结果 JSON。跨机器运行时，原样复制准备文件到 DCU，生成后将四份结果 JSON 带回 CPU。

1. **CPU 准备数学题。** 下载[固定提交中的原始 JSONL](QUALITY.md#gsm8k-和-math-500)，校验 SHA-256。用 `prepare_quality.py` 生成 `gsm8k.json`（1,319 题）和 `math500.json`（500 题）。Qwen2.5-7B-Instruct 显式指定 `--max-model-len 32768`，其他模型沿用默认的 4,096。这个参数设置上下文上限，每题的生成预算保持不变。
2. **CPU 准备 RULER。** 按 [RULER 命令](QUALITY.md#ruler)使用随机种子 743、上下文预算 32,768，生成 `niah_multikey_1` 和 `vt` 各 500 题。Qwen3 加 `--non-thinking`。保留 JSONL 和清单，再生成 `ruler.json`。
3. **DCU 生成回答。** 依次设置 `task=gsm8k`、`task=math500`、`task=ruler`，按上表调整 TP、每卡预算和 V 组宽。对同一输入运行 [run_quality.py](scripts/run_quality.py) 的 `bf16`、`InQuant_DCU`、`turboquant_4bit_nc` 和 `turboquant_3bit_nc` 四种模式。精度评测遇到结束符即停。[TurboQuant](turboquant/README.md#海光后端与缓存格式) 在首尾各两层保留 BF16 KV，其余层使用 4-bit 或 3-bit 量化，对 K 启用范数校正（NC）。Qwen2.5-32B 的 TQ3 使用 64 个解码分区，其余使用 128 个。
4. **CPU 配对判分。** 按[判分命令](QUALITY.md#cpu-配对判分)分别比较 BF16 和三个候选方法。每个任务得到三份 `$work/$task/paired-$mode.json`。完整评测应有 `execution_verified=true`、`request_identity_verified=true`、`diagnostic_partial=false`，且 `paired_examples` 与该任务题数一致。

### 读取配对结果

核对同一任务三份报告的 `prepared_sha256` 与 BF16 分数是否一致。按下表读取 `groups` 中的 `native_score`（BF16）和 `candidate_score`（候选方法），乘以 100 得到百分数。[逐项判分规则](DCU_DELIVERY_SUMMARY.md#精度评测)

| 任务目录 | 分组键 | 完整配对题数 |
| --- | --- | ---: |
| `gsm8k` | `gsm8k` | 1,319 |
| `math500` | `math500` | 500 |
| `ruler` | `32768/task_macro`，NIAH 和 VT 各占一半 | 1,000 |

## 重新测量 32K 端到端耗时

在 vLLM 环境中为同一模型独占表中指定的卡组。第一条命令可在 CPU 上查看计划。第二条命令从[配置清单](turboquant/runtime.json)读取该模型的参数，执行全部四轮。请为每次测量使用尚未创建的输出目录。

```bash
python "$ext/turboquant/run_32k.py" --model "$name" --dry-run
python "$ext/turboquant/run_32k.py" --model "$name" --weights "$model" \
  --output "$PWD/outputs/32k/$name"
```

每条合成口令请求输入 32,640 个 token，忽略 EOS，固定生成 128 个 token。从提交已分词输入计时，直到收到最后一个 token。每轮每种方法预热 2 次、计时 5 次。[四轮顺序与参数](turboquant/README.md#负载与执行顺序)覆盖两组口令和正反两种运行顺序。每个模型共 80 条计时请求。首页的 BF16 与 InQuant_DCU 两路配对示例可单独运行，四路耗时对照使用这里的 `run_32k.py`。

检查 `outputs/32k/$name/summary.json`。每轮取各方法 5 次耗时的中位数 `median_e2e_s`，按 `(InQuant_DCU 中位数 / 同轮对照中位数 − 1) × 100%` 计算变化。负值表示耗时降低。`comparisons.tq4.mean_change_pct` 是对 TQ4 的四轮等权平均，TQ3 同理。

## 汇总 KV 占用与六模型耗时

对每种方法，将 `summary.json` 中的 `active_kv_bytes_per_rank` 逐卡求和。最后一个生成 token 尚未写入缓存，因此 vLLM 共缓存 32,767 个 token。有效 KV 节省比例为 `(1 − InQuant_DCU 总字节数 / 对照总字节数) × 100%`。预留池字节数和整卡分配峰值另计。

SnapKV 只比较空间。在独立环境中按 [SnapKV 同题测试](../../SNAPKV.md#生成输入运行和核对)运行 `87264` 和 `31957` 两题，逐层核对预填充后 16,320 行、结束时 16,447 行。该指南用 `model` 表示模型名、`weights` 表示权重路径。检查命令输出的 `inquant_savings_pct` 使用公开的 InQuant_DCU 字节数。比较本地实测时，分母用 SnapKV 每题的 `snapkv_effective_bytes`，分子用同一模型 `o1`、`o2` 轮的 InQuant_DCU 全卡有效字节数。Qwen3-14B 需将 InQuant_DCU 两卡合计后再与 SnapKV 单卡比较。

六款模型完成四轮后，在仓库根目录运行下列命令，列出四种方法的全卡有效字节数、KV 节省比例和耗时变化。六模型等权平均使用未舍入数据。

```bash
python - <<'PY'
import json
from pathlib import Path
from statistics import fmean

models = json.loads(Path("inquant/extensions/vllm_v2/turboquant/runtime.json").read_bytes())["models"]
changes = {"bf16": [], "tq4": [], "tq3": []}
for name, cfg in models.items():
    report = json.loads((Path("outputs/32k") / name / "summary.json").read_bytes())
    rounds = report["rounds"]
    if report["model"] != name or set(rounds) != {"h1", "h2", "o1", "o2"}:
        raise ValueError(f"请检查模型和轮次 {name}")
    totals = {}
    for method in ("bf16", "iq", "tq4", "tq3"):
        ranks = [row[method]["active_kv_bytes_per_rank"] for row in rounds.values()]
        sizes = {sum(values) for values in ranks}
        if len(sizes) != 1 or any(len(values) != cfg["tp"] for values in ranks):
            raise ValueError(f"各轮有效 KV 字节数不同 {name} {method}")
        totals[method] = sizes.pop()
    print(name, totals)
    for method, values in changes.items():
        saving = 100 * (1 - totals["iq"] / totals[method])
        change = 100 * fmean(row["iq"]["median_e2e_s"] / row[method]["median_e2e_s"] - 1
                             for row in rounds.values())
        values.append(change)
        print(method, f"KV 节省 {saving:.2f}%，耗时变化 {change:+.2f}%")
for method, values in changes.items():
    print("六模型平均", method, f"{fmean(values):+.2f}%")
PY
```

输出中的 `iq` 代表 InQuant_DCU。将字节数除以 `1024²` 得到 MiB，可与[各方法的 KV 占用](turboquant/evidence/README.md#32k-kv-占用)比较。按公开的[逐轮耗时](turboquant/evidence/README.md#端到端耗时变化)计算，相对 TQ4 和 TQ3 的六模型平均耗时变化分别为 −23.10% 和 −24.49%，适用范围为上述定长单请求。

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 模型或输入摘要不匹配 | 核对模型名、文件清单和实际加载的模板。数学题保留下载原件的字节和换行。RULER 使用同一分词器、种子和任务顺序。 |
| 插件或脚本摘要不匹配 | 从同一次检出重新安装两个本地包，在当前推理环境重跑 `verify_runtime.py --dcu`。 |
| 精度报告标为部分评测 | 检查是否用了 `--limit`、任务是否齐全、三份配对报告的题数与输入摘要是否一致。续跑需保留同一输入和参数。 |
| 四轮未生成汇总 | 先看输出目录的 `plan.json` 和失败轮次对应的日志，例如 `h1-iq.log`。按[逐项检查说明](turboquant/README.md#读取本地运行结果)核对设备、缓存分配和输出长度，再换新目录运行。 |
