"""Answer grading and fingerprints for DCU evaluation inputs."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path

EXPECTED_SIZES = {"gsm8k": 1319, "math500": 500}


def last_boxed(text: str) -> str | None:
    start = text.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for index in range(start, len(text)):
        depth += (text[index] == "{") - (text[index] == "}")
        if depth == 0:
            return text[start:index]
    return None


def gsm_number(text: str, *, gold: bool = False) -> Decimal | None:
    answer = text.rsplit("####", 1)[-1] if "####" in text else last_boxed(text)
    if answer is None:
        # Explicit final-answer anchor only; do not reward an intermediate number.
        matches = re.findall(r"(?:final answer|answer)\s*(?:is|:|=)\s*([^\n]+)", text, re.I)
        answer = matches[-1] if matches else (text if gold else "")
    answer = re.sub(r"\\(?:text|mathrm)\{[^{}]*\}\s*$", "", answer.strip())
    answer = answer.replace(r"\,", "").replace(r"\$", "").replace(r"\%", "")
    answer = answer.strip().replace(",", "").replace("$", "").rstrip(".%").strip()
    fraction = re.fullmatch(r"\\(?:d?frac)\{([+-]?\d+)\}\{([+-]?\d+)\}", answer)
    if fraction:
        numerator, denominator = map(Decimal, fraction.groups())
        return numerator / denominator if denominator else None
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", answer):
        return None
    try:
        return Decimal(answer)
    except InvalidOperation:
        return None


def grade(dataset: str, prediction: str, answer: str) -> bool:
    if dataset == "gsm8k":
        target, actual = gsm_number(answer, gold=True), gsm_number(prediction)
        return target is not None and actual is not None and target == actual
    if dataset in ("math500", "math_train"):
        from math_verify import LatexExtractionConfig, parse, verify
        actual = last_boxed(prediction)
        if actual is None:
            return False
        configs = [LatexExtractionConfig()]
        gold = parse("$" + answer + "$", extraction_config=configs)
        pred = parse("$" + actual + "$", extraction_config=configs)
        return bool(gold and pred and verify(gold, pred))
    if dataset in ("passkey32k", "passkey"):
        return re.search(r"(?<!\d)" + re.escape(answer) + r"(?!\d)", prediction) is not None
    raise ValueError(f"Unknown grading dataset: {dataset}")


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]
