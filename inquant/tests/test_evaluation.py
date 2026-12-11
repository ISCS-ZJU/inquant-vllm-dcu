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
