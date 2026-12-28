# 从题集到配对判分

本页以同一份输入分别生成 BF16、InQuant_DCU、TurboQuant 4-bit NC（TQ4）和 3-bit NC（TQ3）的回答，再将后三种方法逐一与 BF16 配对判分。只需核对[公开精度结果](turboquant/evidence/README.md#六款模型精度对比)或重测 32K 耗时时，见[完整复现指南](REPRODUCE.md)。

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

- **CPU 准备与判分**使用 Python 3.12、Transformers 4.53.3 和 math-verify 0.8.0。下面的虚拟环境也可运行[单元测试](CHECKS.md#cpu-回归测试)。
- **DCU 生成**使用[实测环境](runtime-lock.json)及镜像中的 Transformers 5.23.0 和 tokenizers 0.23.3。保留海光配套的 torch、Triton、vLLM 和 vLLM HCU 插件。只安装两个本地包，不安装 `test`、`quality`、`benchmarks`、`hf` 或 `press`。
- **[SnapKV 空间测试](../../SNAPKV.md)** 使用独立的海光 PyTorch 环境，安装 `inquant[hf,press]`。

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
length=()
if [[ "$name" == Qwen2.5-7B-Instruct ]]; then length=(--max-model-len 32768); fi
for task in gsm8k math500; do
  "$cpu" "$checks/prepare_quality.py" --dataset "$task" --data "$work/$task.jsonl" \
    --model "$model" "${length[@]}" --output "$work/$task.json"
done
```

GSM8K 共 1,319 题，MATH-500 共 500 题。Qwen2.5-7B-Instruct 的上下文上限设为 32,768，其他模型默认 4,096。两套数学题每题最多生成 2,048 个 token。准备脚本自动关闭 Qwen3 的思考模式。

先试跑 GSM8K 三题时，给该任务的准备命令加 `--limit 3`，将输出改为 `"$work/gsm8k-3.json"`，下文设置 `task=gsm8k-3`。此时配对报告的 `diagnostic_partial` 为真。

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

将 CPU 生成的 `$task.json` 原样放入 `$work`。在启动前设置 `PLACEMENT`，记录实际节点及所分配物理卡的标识和顺序。例如，节点名为 `node01` 且只使用物理卡 2 时，设置 `PLACEMENT=node01:2`。该变量只做记录，可见设备仍需按调度环境设置。同一模型、同一任务的四种方法使用相同的设备、TP 和每卡 KV 预算。表中的 V 分组仅适用于 InQuant_DCU。

| 模型 | TP（GSM8K / MATH-500 / RULER） | 每卡 KV 预算（GiB，按同一顺序） | V 分组 |
| --- | --- | --- | ---: |
| Qwen2.5-7B-Instruct | 1 / 1 / 1 | 3 / 3 / 3 | 64 |
| Qwen2.5-32B-Instruct | 2 / 2 / 2 | 5 / 5 / 5 | 64 |
| Qwen2.5-72B-Instruct | 4 / 4 / 4 | 5 / 5 / 5 | 64 |
| Qwen3-8B | 2 / 1 / 1 | 3 / 3 / 5 | 64 |
| Qwen3-14B | 2 / 2 / 2 | 3 / 3 / 3 | 32 |
| Qwen3-32B | 2 / 2 / 2 | 5 / 5 / 5 | 64 |

下面从干净的 Git 检出目录记录提交和源码摘要，再装包、检查运行环境和模型目录。若使用下载的源码 ZIP，请从同一份原始 ZIP 解压到空目录，在运行命令前将 `SOURCE_ZIP` 设为该文件的绝对路径。每次修改源码后重新构建安装。安装前后，计算框架和分词器的版本应保持一致。

实测海光镜像在安装项目包之前即有两项依赖声明不匹配。OpenTelemetry OTLP exporter 要求 SDK 兼容 1.45.2，镜像安装 1.40.0。vLLM 要求 apache-tvm-ffi 0.1.10，镜像安装 0.1.11。下例保留两次 `pip check` 输出，只允许已知的镜像差异，并拒绝新增冲突。若镜像有其他冲突，请先核对配套发行包。

```bash
set -euo pipefail
if [[ -n "${SOURCE_ZIP:-}" ]]; then
  sha256sum "$SOURCE_ZIP" > "$work/source.sha256"
else
  test -z "$(git status --porcelain --untracked-files=normal)"
  git rev-parse HEAD > "$work/commit.txt"
  git archive --format=tar HEAD | sha256sum > "$work/source.sha256"
fi
source_sha=$(cut -d' ' -f1 "$work/source.sha256")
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
for mode in bf16 InQuant_DCU turboquant_4bit_nc turboquant_3bit_nc; do
  python "$checks/run_quality.py" --model "$model" --prepared "$work/$task.json" \
    --mode "$mode" --placement "${PLACEMENT:?set PLACEMENT to the node and assigned devices}" \
    --weights-manifest "$manifest" --source-sha256 "$source_sha" \
    --tensor-parallel-size "$tp" --value-group-size "$group" \
    --kv-cache-memory-bytes "$((gib * 1024**3))" \
    --shard "$run/$mode.sqlite" --output "$run/$mode.json"
done
```

切换到 `math500` 或 `ruler` 时，按表调整 `tp`、`gib` 和 `group`，再执行生成循环。同一推理环境中只需安装一次。每种方法独立保存 SQLite 进度。中断后保持输入、设备和参数不变，重复执行即可跳过已核验的连续批次。

四种方法均使用贪心解码，遇到结束符（包括 `<|im_end|>` 和 `<|endoftext|>`）或达到该题生成上限时停止。TQ4 和 TQ3 复用 [32K 实验的海光后端与缓存格式](turboquant/README.md#海光后端与缓存格式)，在独立进程中加载临时插件目录。脚本自动选择解码分区数，Qwen2.5-32B 的 TQ3 使用 64，其余使用 128。

## CPU 配对判分

将四份结果 JSON 带回 CPU 环境，保留同一份准备文件，并使用同一模型的分词器。若换了机器，在 CPU 上重新设置 `cpu`、`task`、`work`、`model` 和 `checks`。

```bash
run="$work/$task"
for mode in InQuant_DCU turboquant_4bit_nc turboquant_3bit_nc; do
  "$cpu" "$checks/compare_quality.py" --model "$model" --prepared "$work/$task.json" \
    --native "$run/bf16.json" --candidate "$run/$mode.json" \
    --output "$run/paired-$mode.json"
done
```

每个任务生成三份配对报告。InQuant_DCU 的 `candidate_mode` 为 `fused`，TQ4 和 TQ3 分别为 `turboquant_4bit_nc`、`turboquant_3bit_nc`。按[评分规则](DCU_DELIVERY_SUMMARY.md#精度评测)核对 `grading` 与 `grading_module_sha256`。完整评测要求 `execution_verified` 和 `request_identity_verified` 均为真，`diagnostic_partial` 为假。各任务的题数和得分字段见[读取配对结果](REPRODUCE.md#读取配对结果)。

复算公开表格及自动验收使用[首页的三条复算命令](../../../README.md#复现评测与复算数据)，其中 `recompute_delivery.py --check` 会同时检查主组、核心组及 72B。
