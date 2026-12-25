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


def test_gsm8k_resume_cannot_reuse_legacy_grades():
    import pytest
    from inquant.benchmarks import grading_protocol, score_row, validate_resume_row

    row = {"dataset": "gsm8k", "answer": "3"}
    prediction = "#### Step 2\n" + r"\boxed{3}"
    assert score_row(row, prediction, finish_reason="eos") == 1
    assert score_row(row, prediction, finish_reason="length") == 0
    assert grading_protocol(row) == "gsm8k-boxed-v2"
    previous = {"status": "ok", "dataset_fingerprint": "test", "max_new_tokens": 100,
                "grading": "explicit-boxed-gsm8k+math-verify-0.8.0"}
    with pytest.raises(ValueError, match="grading protocol"):
        validate_resume_row(previous, row, "test", {"max_new_tokens": 100})
