"""Answer grading and fingerprints for DCU evaluation inputs."""
from __future__ import annotations

import hashlib
import json
import re
from decimal import Decimal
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


GSM8K_GRADER = "gsm8k-boxed-v4"

# A terminal TeX label may describe the scalar, but must not contain a
# second answer, an operation or a qualification such as "is wrong".
_GSM_UNITS = {
    "second", "seconds", "minute", "minutes", "hour", "hours", "day", "days",
    "week", "weeks", "month", "months", "year", "years", "per month",
    "dollar", "dollars", "euro", "euros", "cent", "cents", "percent",
    "mm", "cm", "m", "km", "meter", "meters", "kilometer", "kilometers",
    "inch", "inches", "foot", "feet", "yard", "yards", "mile", "miles",
    "ml", "liter", "liters", "g", "kg", "gram", "grams", "kilogram", "kilograms",
    "ounce", "ounces", "pound", "pounds", "m/s", "km/h", "miles per hour", "calories/day",
    "button", "buttons", "buttons total", "st place", "nd place", "rd place", "th place",
}


def _gsm_scalar(answer: str) -> Decimal | None:
    """Accept exactly one number, optionally with a currency, percent or LaTeX unit."""
    answer = answer.strip().removesuffix(".").strip()
    # Consume TeX spacing only at the unit boundary, never between digits.
    unit = re.search(r"(?:\\[ ,]\s*)?\\(?:text|mathrm)\{([^{}]+)\}\Z", answer)
    if unit:
        if " ".join(unit[1].lower().split()) not in _GSM_UNITS:
            return None
        answer = answer[:unit.start()].rstrip()
    answer = answer.replace(r"\$", "$").replace(r"\%", "%")
    if answer.startswith("$") and answer.endswith("$"):
        answer = answer[1:-1].strip()
    if answer.startswith(("$", "€")):
        answer = answer[1:]
    else:
        answer = re.sub(r"^([+-])[$€](?=\d)", r"\1", answer)
    answer = answer.removesuffix("%").strip()
    fraction = re.fullmatch(r"\\(?:d?frac)\{([+-]?\d+)\}\{([+-]?\d+)\}", answer)
    if fraction:
        numerator, denominator = map(Decimal, fraction.groups())
        return numerator / denominator if denominator else None
    # TeX thousands separators must be consistent across the entire integer.
    for separator in (r"{,}", r",\!"):
        if separator in answer:
            groups = answer.split(separator)
            if not re.fullmatch(r"[+-]?[0-9]{1,3}", groups[0]):
                return None
            if not all(re.fullmatch(r"[0-9]{3}", group) for group in groups[1:]):
                return None
            return Decimal("".join(groups))
    if not re.fullmatch(r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)", answer):
        return None
    return Decimal(answer.replace(",", ""))


def gsm_number(text: str, *, gold: bool = False, finish_reason: str | None = None) -> Decimal | None:
    """Parse the official target separately from the model's requested final answer."""
    if gold:
        # prepare_quality may already have stripped the official separator.
        return _gsm_scalar(text.rsplit("####", 1)[-1])
    if finish_reason not in (None, "stop", "eos"):
        return None

    # The prompt asks for a final box. A malformed last box cannot promote
    # an earlier calculation. Markdown headings never override a box.
    start = text.rfind(r"\boxed")
    if start >= 0:
        suffix = text[start + len(r"\boxed"):].lstrip()
        if not suffix.startswith("{"):
            return None
        answer = last_boxed(r"\boxed" + suffix)
        return _gsm_scalar(answer) if answer is not None else None

    # Without a box, accept a bare response or an explicit terminal answer.
    # Do not search the reasoning for an arbitrary standalone number.
    text = text.strip()
    marker = re.search(r"(?:^|\n)[ \t]*####[ \t]*([^\n]+)\Z", text)
    if marker:
        return _gsm_scalar(marker.group(1))
    anchors = list(re.finditer(r"\b(?:final\s+)?answer\s*(?:is\b|:|=)\s*", text, re.I))
    return _gsm_scalar(text[anchors[-1].end():] if anchors else text)


def grade(dataset: str, prediction: str, answer: str, *, finish_reason: str | None = None) -> bool:
    if dataset == "gsm8k":
        target = gsm_number(answer, gold=True)
        actual = gsm_number(prediction, finish_reason=finish_reason)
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
