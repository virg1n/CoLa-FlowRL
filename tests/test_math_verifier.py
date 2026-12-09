"""Tests for mathematical answer extraction, normalization, and equivalence verification."""

from cdlm_rl.verifiers.math_verifier import (
    extract_predicted_answer,
    normalize_math_answer,
    verify_math,
)


def test_extract_nested_boxed():
    text = r"First step gives \boxed{10}. Wait, actually \boxed{\frac{1}{2}}."
    ans, has_fmt = extract_predicted_answer(text)
    assert has_fmt is True
    assert ans == r"\frac{1}{2}"


def test_extract_gsm8k_hash_and_fallback():
    ans1, fmt1 = extract_predicted_answer("We add 20 and 22.\n#### 42")
    assert fmt1 is True
    assert ans1 == "42"

    ans2, fmt2 = extract_predicted_answer("So the total is -1,250 dollars.")
    assert fmt2 is False
    assert ans2 == "-1,250"


def test_normalize_and_verify_math():
    r1, pred1, ok1, fmt1 = verify_math(r"Result: \boxed{\$3,500.}", "3500", format_reward=0.05)
    assert ok1 is True and fmt1 is True and r1 == 1.0 and pred1 == r"\$3,500."

    r2, _, ok2, fmt2 = verify_math(r"Answer: \boxed{\frac{3}{6}}", "0.5", format_reward=0.05)
    assert ok2 is True and fmt2 is True and r2 == 1.0

    r3, _, ok3, fmt3 = verify_math(r"Wrong: \boxed{99}", "42", format_reward=0.05)
    assert ok3 is False and fmt3 is True and r3 == 0.05

    r4, _, ok4, fmt4 = verify_math("No box, maybe 99", "42", format_reward=0.05)
    assert ok4 is False and fmt4 is False and r4 == 0.0

    assert normalize_math_answer(r"\text{  42 }") == "42"


def test_ebg_parity_math_cases():
    # \boxed without braces
    ans_bare, fmt_bare = extract_predicted_answer(r"Hence \boxed 5.")
    assert fmt_bare is True and ans_bare == "5"

    # Single-variable LHS stripping
    _, _, ok_lhs, _ = verify_math(r"\boxed{x = 42}", "42")
    assert ok_lhs is True
    _, _, ok_eq_mismatch, _ = verify_math(r"\boxed{x = 2}", "y = 2")
    assert ok_eq_mismatch is False

    # \sqrt2, degree symbol, and coordinate vs thousands separator
    assert normalize_math_answer(r"\sqrt2") == r"\sqrt{2}"
    assert normalize_math_answer(r"90^{\circ}") == "90"
    assert normalize_math_answer("1,2") == "1,2"
    assert normalize_math_answer("1,234,567") == "1234567"
