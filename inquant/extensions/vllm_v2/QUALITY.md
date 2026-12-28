# 从题集到配对判分

[公开逐题结果](turboquant/evidence/README.md)可复算 BF16、InQuant_DCU、TurboQuant 4-bit NC 和 3-bit NC 四种方法的精度。以下命令从原题生成 BF16 和 InQuant_DCU 的回答。质量生成入口另支持 `uniform` 诊断，未提供 TQ4 和 TQ3 的完整精度生成流程。[`run_32k.py`](turboquant/run_32k.py)用于定长计时。

## 环境与输入

在仓库根目录使用 Bash。CPU 与 DCU 可以在不同机器上运行。使用同一提交，按[模型下载与验证](../../MODELS.md)准备相同的检查点。示例使用 Qwen2.5-7B-Instruct。各段在同一工作目录下执行，换机器时重新设置这些变量，并复制所需文件。每次新评测使用空的工作目录。

```bash
set -euo pipefail
name=Qwen2.5-7B-Instruct
model="$PWD/models/$name"
work="$PWD/outputs/quality/$name"
ext="$PWD/inquant/extensions/vllm_v2"
checks="$ext/scripts"
mkdir -p "$work"
```

- **CPU 准备与判分**使用 Python 3.12、Transformers 4.53.3 和 math-verify 0.8.0。下面的虚拟环境也可运行[单元测试](../../../README.md#安装和检查)。
- **DCU 生成**使用[实测运行栈](runtime-lock.json)及镜像中的 Transformers 5.23.0 和 tokenizers 0.23.3。保留海光配套的 torch、Triton、vLLM 和 vLLM HCU 插件。只安装两个本地包，不安装 `test`、`quality`、`benchmarks`、`hf` 或 `press`。
- **[SnapKV](../../SNAPKV.md)** 使用独立的海光 PyTorch 环境，安装 `inquant[hf,press]`。该环境只做空间对比。

```bash
python3.12 -m venv .venv-quality
cpu="$PWD/.venv-quality/bin/python"
"$cpu" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1
"$cpu" -m pip install -e "inquant[quality,test]" -e "$ext"
"$cpu" -m pip check
"$cpu" -m pip freeze > "$work/cpu.txt"
```

## GSM8K 和 MATH-500

直接保存下列固定提交中的测试集原件。[`prepare_quality.py`](scripts/prepare_quality.py)按原始字节核对 SHA-256，重新序列化、转换换行或用通用 HF 脚本 `prepare_data.py` 导出都会影响校验。

```bash
(
  cd "$work"
  curl -fL --retry 3 -o gsm8k.jsonl https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl
  curl -fL --retry 3 -o math500.jsonl https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/2343f79f3640c0f795bbf4e3234396cfe9266d0f/test.jsonl
  sha256sum --strict -c - <<'SUMS'
3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14  gsm8k.jsonl
35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132  math500.jsonl
SUMS
)
for task in gsm8k math500; do
  "$cpu" "$checks/prepare_quality.py" --dataset "$task" --data "$work/$task.jsonl" \
    --model "$model" --output "$work/$task.json"
done
```

全量分别为 1,319 和 500 题。先试跑三题时，给准备命令加 `--limit 3`，另存为 `gsm8k-3.json`，下文设置 `task=gsm8k-3`。此时配对报告的 `diagnostic_partial` 为真。

## RULER

只做数学题可跳过本节。下面的命令在 CPU 环境生成 32K 的 NIAH 和 VT，各 500 题。首次准备需联网获取上游代码与语料。保存生成的 JSONL 和同目录的 `.manifest.json`。Qwen3 使用 `--non-thinking`，两族模型都使用本地分词器。

```bash
"$cpu" -m pip install -e "inquant[quality,benchmarks]" numpy==2.0.1
"$cpu" -m pip check
"$cpu" -m pip freeze > "$work/cpu-ruler.txt"
ruler="$work/RULER"
export GIT_LFS_SKIP_SMUDGE=1
git clone --no-checkout https://github.com/NVIDIA/RULER.git "$ruler"
git -C "$ruler" checkout --detach c3f5e3b4f87f97e048793bb510a3a6b19a46bf3a
args=(--cache-dir "$work/corpus" --ruler-repo "$ruler" --tasks niah_multikey_1 vt)
template=()
if [[ "$name" == Qwen3-* ]]; then template=(--non-thinking); fi
"$cpu" inquant/scripts/prepare_benchmarks.py fetch-ruler "${args[@]}"
"$cpu" inquant/scripts/prepare_benchmarks.py ruler "${args[@]}" \
  --model "$model" --local-files-only "${template[@]}" --lengths 32768 \
  --samples-per-task 500 --seed 743 --output "$work/ruler.jsonl"
"$cpu" "$checks/prepare_quality.py" --dataset ruler_v1 --data "$work/ruler.jsonl" \
  --model "$model" --output "$work/ruler.json"
```

脚本会核对固定任务的题序、提示、参考答案与输出预算。若上游语料变化导致不匹配，请检查清单和生成环境。请在 CPU 环境完成两步准备。DCU 读取准备文件时，若 Transformers 省略了特殊符号表的 `additional_special_tokens` 项，脚本会根据已校验的配置文件重建该项，核对实际特殊符号及 ID 后再比较完整指纹。

## DCU 校验与生成

在干净的 Git 检出目录执行。将 CPU 生成的 `$task.json` 原样放入 `$work`。在启动前设置 `PLACEMENT`，记录实际节点及所分配物理卡的标识和顺序。按调度环境限制可见设备。两种方法使用相同设备和参数。

| 模型 | TP（GSM8K / MATH-500 / RULER） | 每卡 KV 预算（GiB，按同一顺序） | V 分组 |
| --- | --- | --- | ---: |
| Qwen2.5-7B-Instruct | 1 / 1 / 1 | 3 / 3 / 3 | 64 |
| Qwen2.5-32B-Instruct | 2 / 2 / 2 | 5 / 5 / 5 | 64 |
| Qwen2.5-72B-Instruct | 4 / 4 / 4 | 5 / 5 / 5 | 64 |
| Qwen3-8B | 2 / 1 / 1 | 3 / 3 / 5 | 64 |
| Qwen3-14B | 2 / 2 / 2 | 3 / 3 / 3 | 32 |
| Qwen3-32B | 2 / 2 / 2 | 5 / 5 / 5 | 64 |

下面先记录提交和源码包摘要，再装包、检查运行环境和模型目录。每次修改源码后重新构建安装。安装前后，计算框架和分词器的版本应保持一致。

实测海光镜像在安装项目包之前即有两项依赖声明不匹配。OpenTelemetry OTLP exporter 要求 SDK 兼容 1.45.2，镜像安装 1.40.0。vLLM 要求 apache-tvm-ffi 0.1.10，镜像安装 0.1.11。下例保留两次 `pip check` 输出，只允许已知的镜像差异，并拒绝新增冲突。若镜像有其他冲突，请先核对配套发行包。

```bash
set -euo pipefail
test -z "$(git status --porcelain --untracked-files=normal)"
git rev-parse HEAD > "$work/commit.txt"
git archive --format=tar HEAD > "$work/source.tar"
source_sha=$(sha256sum "$work/source.tar" | cut -d' ' -f1)
check_env() {
  local report=$1
  if ! python -m pip check > "$report"; then
    cat "$report"
    test -s "$report"
    awk '
      /^opentelemetry-exporter-otlp-common 0[.]66b2 has requirement opentelemetry-sdk~=1[.]45[.]2, but you have opentelemetry-sdk 1[.]40[.]0[.]$/ {next}
      /^vllm 0[.]28[.]1[+]dtk2610[.]torch2110[.]2610191943[.]g29071f has requirement apache-tvm-ffi==0[.]1[.]10, but you have apache-tvm-ffi 0[.]1[.]11[.]$/ {next}
      {exit 1}
    ' "$report"
  fi
}
check_env "$work/check-before.txt"
python -m pip freeze > "$work/before.txt"
mkdir "$work/wheels"
python -m pip wheel --no-deps --no-build-isolation -w "$work/wheels" inquant "$ext"
sha256sum "$work/wheels/"*.whl > "$work/wheels.sha256"
python -m pip install --no-deps --force-reinstall "$work/wheels/"*.whl
check_env "$work/check-after.txt"
diff -u "$work/check-before.txt" "$work/check-after.txt"
python -m pip freeze > "$work/after.txt"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=hcu,hcu_model,hcu_ops,inquant_v2
export PYTHONPATH="$checks${PYTHONPATH:+:$PYTHONPATH}"
manifest="$ext/turboquant/checksums/$name.sha256"
python "$ext/turboquant/verify_runtime.py" --dcu --model "$name" --weights "$model"
```

最后一步会检查清单自身的摘要、逐个计算模型文件哈希并核对口令输入。也可以在模型目录用 `(cd "$model" && sha256sum --strict -c "$manifest")` 单独检查文件。`run_quality.py` 只记录传入的清单和源码摘要，启动前必须完成上述核验。请使用仓库的 `.sha256` 文件，下载脚本生成的 JSON 用于记录下载情况。

```bash
task=gsm8k
tp=1
gib=3
group=64
run="$work/$task"
mkdir -p "$run"
for mode in bf16 InQuant_DCU; do
  python "$checks/run_quality.py" --model "$model" --prepared "$work/$task.json" \
    --mode "$mode" --placement "${PLACEMENT:?set PLACEMENT to the node and assigned devices}" \
    --weights-manifest "$manifest" --source-sha256 "$source_sha" \
    --tensor-parallel-size "$tp" --value-group-size "$group" \
    --kv-cache-memory-bytes "$((gib * 1024**3))" \
    --shard "$run/$mode.sqlite" --output "$run/$mode.json"
done
```

切换到 `math500` 或 `ruler` 时按表调整 `tp`、`gib` 和 `group`。同一方法中断后用相同的输入与参数续跑，两个方法各自使用独立的 SQLite 文件。

## CPU 配对判分

将两份结果 JSON 带回 CPU 环境，保留同一份准备文件，并使用同一模型的分词器。若换了机器，在 CPU 上设置 `cpu`、`task`、`work`、`model` 和 `checks`。

```bash
"$cpu" "$checks/compare_quality.py" --model "$model" --prepared "$work/$task.json" \
  --native "$work/$task/bf16.json" --candidate "$work/$task/InQuant_DCU.json" \
  --output "$work/$task/paired.json"
```

按[评分规则](DCU_DELIVERY_SUMMARY.md#精度评测)核对 `grading`、`grading_module_sha256`、`execution_verified`、`request_identity_verified` 和 `diagnostic_partial`。完整评测应有全部题目、执行和响应归属核验通过、无诊断标记。复算公开表格及自动验收使用[首页的三条复算命令](../../../README.md#复现评测与复算数据)，其中 `recompute_delivery.py --check` 会同时检查主组、核心组及 72B。
