"""Freeze V2 quality inputs from the official math splits or prepared RULER JSONL."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from inquant.benchmarks import RULER_REVISION, RULER_TASKS, tokenizer_fingerprint
from inquant.evaluation import EXPECTED_SIZES, fingerprint, gsm_number

from run_validation import require_mapped_tokens, token_vocabulary, tokenizer_identity, write_result


MATH_SOURCES = {
    "gsm8k": ("3101c7d5072418e28b9008a6636bde82a006892c",
              "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "math500": ("2343f79f3640c0f795bbf4e3234396cfe9266d0f",
                "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
}
MATH_PROMPT_SUFFIX = r"Solve the problem. Explain the key steps briefly, then put your final answer in \boxed{...}."
MATH_SEED = 741
MATH_OUTPUT_LIMIT = 2048
# fingerprint([fingerprint(case) for case in select_math(dataset, official_bytes)[0]])
# covers the ordered IDs, questions and targets independently of the prepared file.
MATH_INVENTORY = {
    "gsm8k": "906a929e0c13f724d78b29711168ae25213bf11c77e26ad9ba70e7ec08465459",
    "math500": "7204323a82a229cae4801df3c5759adee3ab26943a44ebcdbb5a080c48c4e726",
}
MODEL_INPUT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
OPTIONAL_TOKENIZER_FILES = ("vocab.json", "merges.txt")


def digest(payload):
    return sha256(payload).hexdigest()


def model_input_hashes(model):
    names = MODEL_INPUT_FILES + tuple(name for name in OPTIONAL_TOKENIZER_FILES if (model / name).is_file())
    return {name: digest((model / name).read_bytes()) for name in names}


def jsonl(payload):
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def math_source(dataset):
    revision, expected_hash = MATH_SOURCES[dataset]
    return {"revision": revision, "raw_sha256": expected_hash, "split": "test",
            "official_rows": EXPECTED_SIZES[dataset], "selection_seed": MATH_SEED,
            "prompt_suffix": MATH_PROMPT_SUFFIX}


def select_math(dataset, payload, limit=None):
    source = math_source(dataset)
    rows = jsonl(payload)
    if digest(payload) != source["raw_sha256"] or len(rows) != source["official_rows"]:
        raise ValueError(f"Unexpected official {dataset} test split")
    if limit is not None and not 0 < limit <= len(rows):
        raise ValueError("Diagnostic sample count is outside the official split")
    cases = []
    for line, row in enumerate(rows, 1):
        if dataset == "gsm8k":
            answer = row["answer"].rsplit("####", 1)
            if len(answer) != 2 or gsm_number(answer[1], gold=True) is None:
                raise ValueError(f"Unparseable official GSM8K target at line {line}")
            case = {"id": str(line), "question": row["question"], "answer": answer[1].strip()}
        else:
            case = {"id": row["unique_id"], "question": row["problem"], "answer": row["answer"],
                    "subject": row["subject"], "level": row["level"]}
        cases.append(case)
    if len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Duplicate math case IDs")
    order = lambda row: digest(f"{MATH_SEED}/{dataset}/{row['id']}".encode())
    cases.sort(key=order)
    if limit is not None and limit < len(cases):
        # Keep the remainder's fingerprints so a diagnostic prefix can be
        # checked against the same full inventory without the raw split.
        source["unselected_sha256"] = [fingerprint(case) for case in cases[limit:]]
    return cases[:limit], source


def math_input_ids(tokenizer, model_type, question):
    content = question + "\n\n" + MATH_PROMPT_SUFFIX
    options = {"enable_thinking": False} if model_type == "qwen3" else {}
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, **options)
    if model_type == "qwen3" and not prompt.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Expected the locked non-thinking Qwen3 prompt")
    return tokenizer.encode(prompt, add_special_tokens=False)


def prepare_math(dataset, payload, tokenizer, model_type, limit):
    cases, source = select_math(dataset, payload, limit)
    samples = []
    for case in cases:
        ids = math_input_ids(tokenizer, model_type, case["question"])
        samples.append({**case, "input_ids": ids, "max_new_tokens": MATH_OUTPUT_LIMIT})
    return samples, source, len(samples) == source["official_rows"]


def prepare_ruler(path, tokenizer, model_type):
    payload = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
    tok_hash = tokenizer_fingerprint(tokenizer)
    rows = jsonl(payload)
    if (not rows or manifest["revision"] != RULER_REVISION or manifest["jsonl_sha256"] != digest(payload)
            or manifest["n_samples"] != len(rows) or manifest["tokenizer_fingerprint"] != tok_hash
            or model_type == "qwen3" and not manifest.get("non_thinking", False)):
        raise ValueError("RULER input, tokenizer, revision or Qwen3 template does not match the manifest")
    expected = {(int(n), task) for n in manifest["context_budgets"] for task in manifest["tasks"]}
    counts = dict.fromkeys(expected, 0)
    samples = []
    for row in rows:
        length, task = row["context_budget"], row["task"]
        if (row["dataset"] != "ruler_v1" or row["dataset_fingerprint"] != manifest["dataset_fingerprint"]
                or row["tokenizer_fingerprint"] != tok_hash or (length, task) not in expected or task not in RULER_TASKS
                or row["benchmark_source"] != {"repo": "NVIDIA/RULER", "revision": RULER_REVISION}
                or not row["id"].startswith(f"{length}/{task}/")
                or not isinstance(row["answer"], list) or not row["answer"]
                or any(not isinstance(item, str) or not item for item in row["answer"])):
            raise ValueError(f"Unexpected RULER row: {row['id']}")
        counts[length, task] += 1
        samples.append({key: row[key] for key in ("id", "task", "context_budget", "input_ids", "answer", "max_new_tokens")})
    if any(n != manifest["samples_per_task"] for n in counts.values()):
        raise ValueError("RULER task/length sample matrix is incomplete")
    return samples, manifest, False


def validate_prepared(prepared):
    dataset, samples, max_len = (prepared[k] for k in ("dataset", "samples", "max_model_len"))
    if (dataset not in (*MATH_SOURCES, "ruler_v1") or not samples or type(max_len) is not int or max_len < 2
            or len({row["id"] for row in samples}) != len(samples)):
        raise ValueError("Invalid frozen case inventory")
    full = dataset in MATH_SOURCES and len(samples) == EXPECTED_SIZES[dataset]
    if prepared.get("full_math_test_split") is not full:
        raise ValueError("Incorrect full math test split flag")
    if dataset in MATH_SOURCES:
        source = dict(prepared.get("source", {}))
        remaining = source.pop("unselected_sha256", [])
        fields = ("id", "question", "answer") + (("subject", "level") if dataset == "math500" else ())
        if (source != math_source(dataset) or not isinstance(remaining, list)
                or len(samples) + len(remaining) != EXPECTED_SIZES[dataset]
                or any(row.get("max_new_tokens") != MATH_OUTPUT_LIMIT for row in samples)):
            raise ValueError(f"Unexpected {dataset} source, coverage or generation budget")
        identities = [fingerprint({key: row.get(key) for key in fields}) for row in samples]
        if fingerprint(identities + remaining) != MATH_INVENTORY[dataset]:
            raise ValueError(f"Unexpected {dataset} case IDs, order, questions or targets")
    for row in samples:
        ids = row["input_ids"]
        cap = row["max_new_tokens"]
        if (not ids or any(type(token) is not int or token < 0 for token in ids)
                or type(cap) is not int or cap < 1 or len(ids) + cap > min(max_len, row.get("context_budget", max_len))
                or row["prompt_sha256"] != fingerprint(ids)):
            raise ValueError(f"Invalid frozen prompt or context budget: {row['id']}")
    return full


def quality_tokenizer(prepared, model=None):
    """Check the checkpoint and replay prepared prompts without loading model weights."""
    from transformers import AutoTokenizer

    model = Path(model or prepared.get("model_path") or prepared["model"])
    if not model.is_dir():
        raise ValueError("Specify --model pointing to the prepared checkpoint's tokenizer files")
    if model_input_hashes(model) != prepared["model_input_sha256"]:
        raise ValueError("The model's tokenization files or config changed")
    model_type = json.loads((model / "config.json").read_bytes())["model_type"]
    if (model_type not in ("qwen2", "qwen3") or prepared["model_type"] != model_type
            or prepared.get("temperature") != 0 or prepared.get("enable_thinking") is not False):
        raise ValueError("Unexpected quality model or generation settings")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    identity = tokenizer_identity(model, tokenizer)
    recorded = prepared.get("tokenizer_identity")
    if recorded is not None and any(recorded[k] != identity[k] for k in ("files", "chat_template_sha256")):
        raise ValueError("The prepared tokenizer or active chat template changed")
    if prepared["dataset"] == "ruler_v1" and prepared["source"]["tokenizer_fingerprint"] != tokenizer_fingerprint(tokenizer):
        raise ValueError("Unexpected RULER tokenizer")
    vocabulary = token_vocabulary(tokenizer)
    for row in prepared["samples"]:
        require_mapped_tokens(row["input_ids"], vocabulary)
        if (prepared["dataset"] in MATH_SOURCES
                and math_input_ids(tokenizer, model_type, row["question"]) != row["input_ids"]):
            raise ValueError(f"Prepared math prompt differs from checkpoint replay: {row['id']}")
    return tokenizer, vocabulary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=(*MATH_SOURCES, "ruler_v1"), required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-id", help="Stable model name in the result metadata")
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--limit", type=int, help="Math diagnostic subset size. The default uses the complete test split.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("The frozen output already exists")
    if args.dataset == "ruler_v1" and args.limit is not None:
        parser.error("Choose the RULER sample count at dataset generation")
    from transformers import AutoTokenizer

    hashes = model_input_hashes(args.model)
    model_type = json.loads((args.model / "config.json").read_bytes())["model_type"]
    if model_type not in ("qwen2", "qwen3"):
        parser.error("Use a supported dense Qwen2 or Qwen3 checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    if args.dataset == "ruler_v1":
        samples, source, full_math = prepare_ruler(args.data, tokenizer, model_type)
        max_len = max(source["context_budgets"])
    else:
        samples, source, full_math = prepare_math(args.dataset, args.data.read_bytes(), tokenizer, model_type, args.limit)
        max_len = 4096
    for row in samples:
        row["prompt_sha256"] = fingerprint(row["input_ids"])
    prepared = {"schema": 1, "dataset": args.dataset, "model": args.model_id or args.model.name,
                "model_path": str(args.model.resolve()), "tokenizer_identity": tokenizer_identity(args.model, tokenizer),
                "model_type": model_type, "model_input_sha256": hashes, "source": source,
                "max_model_len": max_len if args.max_model_len is None else args.max_model_len,
                "temperature": 0, "enable_thinking": False, "full_math_test_split": full_math, "samples": samples}
    validate_prepared(prepared)
    write_result(args.output, prepared)
    print(f"V2_PREPARED {args.dataset} {len(samples)} {digest(args.output.read_bytes())}")


if __name__ == "__main__":
    main()
