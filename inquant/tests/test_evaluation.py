import pytest

from inquant.evaluation import grade, gsm_number, last_boxed


def test_grading_avoids_intermediate_answer_false_positive():
    assert grade("gsm8k", r"Calculations... \boxed{1,250}", "work #### 1250")
    assert not grade("gsm8k", "1250 was the initial amount, then we lost some.", "#### 1250")
    assert not grade("gsm8k", r"\boxed{1251}", "#### 1250")
    assert last_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert last_boxed(r"\boxed{1") is None
    assert gsm_number("NaN", gold=True) is None
    assert grade("gsm8k", r"\boxed{\frac{3}{2}}", "#### 1.5")
    assert grade("gsm8k", r"\boxed{10\text{ dollars}}", "#### 10")
    assert not grade("passkey32k", "001234567899", "12345678")
    assert grade("passkey32k", "The passkey is 12345678.", "12345678")


def test_gsm8k_headings_and_multiple_boxes():
    assert gsm_number("#### Step 2\n" + r"The answer is \boxed{3} apples.") == 3
    assert gsm_number(r"\boxed{3}" + "\n#### Explanation\n4 is an input.") == 3
    assert gsm_number(r"\boxed{7} then \boxed{3}") == 3
    assert gsm_number(r"\boxed{7} then \boxed {3}") == 3
    assert gsm_number(r"\boxed{7} then \boxed{3") is None
    assert gsm_number(r"\boxed{7} then \boxed") is None
    assert gsm_number(r"\boxed{7} then \boxed{not numeric}") is None
    assert gsm_number(r"\boxed{3}", finish_reason="length") is None
    assert gsm_number("3", finish_reason="abort") is None
    assert gsm_number(r"\boxed{3}", finish_reason="stop") == 3


def test_gsm8k_official_targets_and_unboxed_predictions():
    assert gsm_number("work #### 3", gold=True) == 3
    assert gsm_number(r"\boxed{3}", gold=True) is None
    assert gsm_number("3\n") == 3
    assert gsm_number("work\n#### 3") == 3
    assert gsm_number("The final answer is 3.") == 3
    assert gsm_number("Final Answer:\n3") == 3
    assert gsm_number("#### Step 3\n4") is None
    assert gsm_number("Some steps\n3\nMore work") is None
    assert gsm_number("The answer is 3\nBut this was intermediate.") is None
    assert gsm_number("unanswer: 3") is None
    assert gsm_number(r"\boxed{1,2}") is None
    assert gsm_number(r"\boxed{4\text{ and 2 more}}") is None
    assert gsm_number(r"\boxed{\frac{2}{0}}") is None
    assert gsm_number(r"\boxed{\$1,250.00}") == 1250
    assert gsm_number(r"\boxed{25\%}") == 25
    assert gsm_number(r"\boxed{8 \mathrm{ cm}}") == 8
    assert gsm_number(r"\boxed{-\$82,000}") == -82000


@pytest.mark.parametrize(("answer", "value"), [
    (r"\$118{,}000", 118000), (r"14,\!400", 14400), ("€77", 77),
    (r"-€1{,}234{,}567", -1234567), (r"1,\!234,\!567", 1234567),
])
def test_gsm8k_thousands_and_currency(answer, value):
    prediction = r"Final Answer: \boxed{" + answer + "}"
    assert grade("gsm8k", prediction, str(value), finish_reason="stop")
    assert not grade("gsm8k", prediction, str(value), finish_reason="length")
    assert gsm_number(prediction[:-1]) is None


@pytest.mark.parametrize("answer", [
    r"1{,}2", r"1234{,}567", r"5,\!123,\!45", r"13{,}000 people",
    r"1,000{,}500", r"12{,}000,\!000", r"2{,}000 + 3", r"11{,}000.5",
    r"11{,}000,000", r"1,\!000 2", "€77 €78", "€€77", "€$77", r"77^\circ",
])
def test_gsm8k_rejects_malformed_or_ambiguous_final_box(answer):
    assert gsm_number(r"\boxed{77} then \boxed{" + answer + "}") is None


def test_gsm8k_grouped_wrong_value_still_fails():
    assert gsm_number(r"\boxed{160{,}000}") == 160000
    assert not grade("gsm8k", r"\boxed{160{,}000}", "162000")


@pytest.mark.parametrize(("answer", "target"), [
    (r"2\ \text{hours}", "2"), (r"5\ \text{hours}", "5"),
    (r"2\text{ hours}", "2"), (r"2 \text{hours}", "2"),
    (r"2\,\mathrm{hours}", "2"), (r"\frac{3}{2} \text{ feet}", "1.5"),
    (r"\$118{,}000\text{ dollars}", "118000"), (r"8 \, \mathrm{m/s}", "8"),
])
def test_gsm8k_terminal_unit_spacing(answer, target):
    prediction = r"\boxed{" + answer + "}"
    assert grade("gsm8k", prediction, target, finish_reason="stop")
    assert not grade("gsm8k", prediction, "0", finish_reason="stop")
    assert not grade("gsm8k", prediction, target, finish_reason="length")


@pytest.mark.parametrize("answer", [
    r"€77\text{ is wrong}", r"\$118{,}000\text{ or zero}",
    r"\$118{,}000\text{ minus one}", r"\$118{,}000\text{ or 0}",
    r"2\ \mathrm{hours or minutes}", r"2\text{hours}\text{days}",
    r"2\text{ }", r"2\text{unknown}", r"1\ 2\text{hours}", r"1\,2\text{hours}",
])
def test_gsm8k_invalid_unit_or_spacing_never_promotes_a_number(answer):
    assert gsm_number(r"\boxed{" + answer + "}") is None


@pytest.mark.parametrize("legacy", [
    "explicit-boxed-gsm8k+math-verify-0.8.0", "gsm8k-boxed-v2", "gsm8k-boxed-v3",
])
def test_gsm8k_resume_cannot_reuse_legacy_grades(legacy):
    from inquant.benchmarks import grading_protocol, score_row, validate_resume_row

    row = {"dataset": "gsm8k", "answer": "3"}
    prediction = "#### Step 2\n" + r"\boxed{3}"
    assert score_row(row, prediction, finish_reason="eos") == 1
    assert score_row(row, prediction, finish_reason="length") == 0
    assert grading_protocol(row) == "gsm8k-boxed-v4"
    previous = {"status": "ok", "dataset_fingerprint": "test", "max_new_tokens": 100,
                "grading": legacy}
    with pytest.raises(ValueError, match="grading protocol"):
        validate_resume_row(previous, row, "test", {"max_new_tokens": 100})
