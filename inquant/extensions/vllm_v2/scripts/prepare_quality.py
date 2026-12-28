"""Freeze V2 quality inputs from the official math splits or prepared RULER JSONL."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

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
# Ordered ruler_inventory() fingerprints derived from the two 32K source
# JSONL files. The projection excludes local model paths and generator metadata.
RULER_INVENTORY = {
    "qwen2": "4b214b709f949a265493f33ac308296d1129199ff6aaace534f45150c46e31ec",
    "qwen3": "21430184c720da2403afb8aac01c9c2222d1d06d4e6a45ebfc923382b47d72c0",
}
# JSONL SHA-256 -> original source manifest fingerprint. A diagnostic sample
# cannot reuse the original JSONL digest with a shortened declaration.
RULER_MANIFESTS = {
    "bf013881db3a4b9249b93510e5197e67282ebaceff4c1c48a815c69493a081bb":
        "fb852a20826ed24fcdf33c165aae2e57dd6108035d8bf8c3945afbba2fdcc862",
    "b22b2bef556c190c39792c7a7ae6e5a7e75870cb0d993135e432e7eaa71b5422":
        "94ec077f34930f3cf0345af4006d4df8dd5aabb66bdbb1fd0274100ad26306aa",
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


def ruler_inventory(samples):
    return fingerprint([[row["id"], row["task"], row["context_budget"], row["answer"],
                         row["max_new_tokens"], row["prompt_sha256"]] for row in samples])


def published_ruler(source):
    return (source["tasks"] == ["niah_multikey_1", "vt"] and source["context_budgets"] == [32768]
            and source["samples_per_task"] == 500 and source["seed"] == 743)


def validate_ruler(samples, source, model_type):
    if not isinstance(source, dict):
        raise ValueError("Missing RULER source manifest")
    tasks, lengths = source.get("tasks"), source.get("context_budgets")
    count = source.get("samples_per_task")
    if (model_type not in RULER_INVENTORY or source.get("revision") != RULER_REVISION
            or any(not isinstance(source.get(k), str) or not re.fullmatch("[0-9a-f]{64}", source[k])
                   for k in ("jsonl_sha256", "dataset_fingerprint", "tokenizer_fingerprint"))
            or model_type == "qwen3" and source.get("non_thinking") is not True
            or not isinstance(tasks, list) or not tasks or any(t not in RULER_TASKS for t in tasks)
            or len(set(tasks)) != len(tasks) or not isinstance(lengths, list) or not lengths
            or any(type(n) is not int or n <= 0 for n in lengths) or len(set(lengths)) != len(lengths)
            or type(count) is not int or count < 1 or type(source.get("seed")) is not int
            or type(source.get("n_samples")) is not int or source["n_samples"] != len(samples)
            or len(samples) != count * len(lengths) * len(tasks)):
        raise ValueError("Invalid RULER source or incomplete task/length sample matrix")
    for i, row in enumerate(samples):
        length_index, task_index = divmod(i // count, len(tasks))
        length, task = lengths[length_index], tasks[task_index]
        answers = row.get("answer")
        if (row.get("context_budget") != length or row.get("task") != task
                or not isinstance(row["id"], str) or not row["id"].startswith(f"{length}/{task}/")
                or not isinstance(answers, list) or not answers
                or any(not isinstance(answer, str) or not answer for answer in answers)):
            raise ValueError(f"Invalid RULER sample at slot {i}")
    inventory = ruler_inventory(samples)
    if published_ruler(source) and inventory != RULER_INVENTORY[model_type]:
        raise ValueError("Unexpected 32K RULER case order, targets, prompts or generation budgets")
    manifest = dict(source)
    receipt = manifest.pop("inventory_sha256", None)
    original = RULER_MANIFESTS.get(manifest["jsonl_sha256"])
    if original is not None and fingerprint(manifest) != original:
        raise ValueError("Unexpected manifest for the original 32K RULER source")
    if original is None and receipt is None:
        raise ValueError("Missing RULER source inventory. Prepare the JSONL again.")
    if receipt is not None and receipt != fingerprint([manifest, inventory]):
        raise ValueError("Prepared RULER samples differ from the source inventory")


def prepare_ruler(path, tokenizer, model_type):
    payload = path.read_bytes()
    manifest = json.loads(path.with_suffix(".manifest.json").read_bytes())
    tok_hash = tokenizer_fingerprint(tokenizer)
    rows = jsonl(payload)
    if (not rows or manifest["revision"] != RULER_REVISION or manifest["jsonl_sha256"] != digest(payload)
            or manifest["n_samples"] != len(rows) or manifest["tokenizer_fingerprint"] != tok_hash
            or model_type == "qwen3" and not manifest.get("non_thinking", False)):
        raise ValueError("RULER input, tokenizer, revision or Qwen3 template does not match the manifest")
    samples = []
    for row in rows:
        if (row["dataset"] != "ruler_v1" or row["dataset_fingerprint"] != manifest["dataset_fingerprint"]
                or row["tokenizer_fingerprint"] != tok_hash
                or row["benchmark_source"] != {"repo": "NVIDIA/RULER", "revision": RULER_REVISION}):
            raise ValueError(f"Unexpected RULER row: {row['id']}")
        sample = {key: row[key] for key in ("id", "task", "context_budget", "input_ids", "answer", "max_new_tokens")}
        sample["prompt_sha256"] = fingerprint(row["input_ids"])
        samples.append(sample)
    manifest["inventory_sha256"] = fingerprint([manifest, ruler_inventory(samples)])
    validate_ruler(samples, manifest, model_type)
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
    else:
        validate_ruler(samples, prepared.get("source", {}), prepared.get("model_type"))
    for row in samples:
        ids = row["input_ids"]
        cap = row["max_new_tokens"]
        if (not ids or any(type(token) is not int or token < 0 for token in ids)
                or type(cap) is not int or cap < 1 or len(ids) + cap > min(max_len, row.get("context_budget", max_len))
                or row["prompt_sha256"] != fingerprint(ids)):
            raise ValueError(f"Invalid frozen prompt or context budget: {row['id']}")
    return full


def matches_ruler_tokenizer(tokenizer, model, expected):
    """Match the CPU manifest even when Transformers 5 omits one special-token map entry."""
    if tokenizer_fingerprint(tokenizer) == expected:
        return True

    # The caller verified tokenizer_config.json against the prepared file hashes.
    # Transformers 4 includes this list (and its ordering) in special_tokens_map.
    special = tokenizer.special_tokens_map
    if set(special) != {"eos_token", "pad_token"}:
        return False
    config = json.loads((model / "tokenizer_config.json").read_bytes())
    extra = config.get("additional_special_tokens")
    if not isinstance(extra, list) or not extra or not all(isinstance(t, str) for t in extra):
        return False
    tokens = list(dict.fromkeys([special["eos_token"], special["pad_token"], *extra]))
    vocab = tokenizer.get_vocab()
    if (tokens != tokenizer.all_special_tokens or any(t not in vocab for t in tokens)
            or [vocab[t] for t in tokens] != tokenizer.all_special_ids):
        return False
    view = SimpleNamespace(get_vocab=lambda: vocab, chat_template=tokenizer.chat_template,
                           special_tokens_map={**special, "additional_special_tokens": extra})
    return tokenizer_fingerprint(view) == expected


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
    if prepared["dataset"] == "ruler_v1" and not matches_ruler_tokenizer(
            tokenizer, model, prepared["source"]["tokenizer_fingerprint"]):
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
