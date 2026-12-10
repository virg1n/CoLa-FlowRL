"""Mathematical answer extraction, normalization, and symbolic equivalence verification."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import re
import sys
from typing import Optional, Tuple
import warnings

_REPO_ROOT = Path(__file__).resolve().parents[3]
for _pylib in (_REPO_ROOT / ".pylib", _REPO_ROOT.parent / "EBG" / ".pylib"):
    if _pylib.is_dir() and str(_pylib) not in sys.path:
        sys.path.append(str(_pylib))

try:
    from math_verify import parse as _mv_parse, verify as _mv_verify

    HAVE_MATH_VERIFY = True
except Exception:
    _mv_parse = None
    _mv_verify = None
    HAVE_MATH_VERIFY = False

try:
    import sympy as sp
except Exception:
    sp = None


def _mv_raw(pred: str, gold: str) -> Optional[bool]:
    if not HAVE_MATH_VERIFY or _mv_parse is None or _mv_verify is None:
        return None
    t = 5 if sys.platform.startswith("linux") else None
    try:
        g = _mv_parse("\\boxed{" + gold + "}", parsing_timeout=t)
        p = _mv_parse("\\boxed{" + pred + "}", parsing_timeout=t)
        if not g or not p:
            return False
        return bool(_mv_verify(g, p, timeout_seconds=t))
    except Exception:
        return None


_MV_CASES = (
    (r"2\sqrt{2}", r"\sqrt{8}", True),
    ("(x+1)^2", "x^2+2x+1", True),
    (r"\frac{3}{6}", r"\frac{1}{2}", True),
    ("3", "4", False),
)
MV_SELFTEST: dict = {"ok": False, "reason": "math_verify not importable"}
if HAVE_MATH_VERIFY:
    try:
        _got = [_mv_raw(p, g) for p, g, _ in _MV_CASES]
        MV_SELFTEST = {
            "ok": all(r is w for r, (_, _, w) in zip(_got, _MV_CASES)),
            "got": _got,
        }
    except Exception as exc:
        MV_SELFTEST = {"ok": False, "reason": repr(exc)[:300]}
    if not MV_SELFTEST["ok"]:
        HAVE_MATH_VERIFY = False


def _extract_last_boxed(text: str) -> Optional[str]:
    """Extract last \\boxed{...} / \\fbox{...} (brace-matched) or bare `\\boxed 5`."""
    if not text:
        return None
    best: Optional[str] = None
    for m in re.finditer(r"\\(?:boxed|fbox)\s*(\{)?", text):
        if m.group(1) is None:
            rest = text[m.end() :]
            tok = re.match(r"\s*([^\s$]+)", rest)
            if tok:
                best = tok.group(1).rstrip(".,;:")
            continue
        depth = 1
        pos = m.end()
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            best = text[m.end() : pos - 1].strip()
    return best


def _extract_last_number(text: str) -> Optional[str]:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?|-?\.\d+", text or "")
    return nums[-1].rstrip(",") if nums else None


def extract_predicted_answer(text: str) -> Tuple[Optional[str], bool]:
    """Extract final answer string and whether an explicit answer format was used."""
    boxed = _extract_last_boxed(text)
    if boxed is not None:
        return boxed, True

    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        return hash_matches[-1].strip(), True

    phrase_matches = re.findall(
        r"(?:final\s+answer\s+is|the\s+answer\s+is|answer\s*:)\s*([^\n\.]+)",
        text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        return phrase_matches[-1].strip(), False

    num = _extract_last_number(text)
    if num is not None:
        return num, False

    return None, False


def _strip_latex_wrapper(s: str, cmd: str) -> str:
    pattern = rf"\\{cmd}\{{\s*([^{{}}]*)\s*\}}"
    return re.sub(pattern, r"\1", s)


def normalize_math_answer(ans: Optional[str]) -> str:
    """Canonicalize mathematical answer strings (Hendrycks MATH style)."""
    if ans is None:
        return ""
    s = str(ans).strip()
    if "####" in s:
        s = s.split("####")[-1].strip()

    s = s.replace("\n", "").replace("\\!", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "%")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\:", "")
    for cmd in ("text", "textrm", "textbf", "mathrm", "mathbf", "mbox"):
        s = _strip_latex_wrapper(s, cmd)

    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\(?:d|t)?frac(\d)(\d)", r"(\1)/(\2)", s)

    # Strip thousands separators in numbers like 1,234,567 while preserving coordinate lists like "1,2".
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    s = s.strip().rstrip(".")
    if re.fullmatch(r"-?\d+(?:\.\d+)?%", s):
        s = s[:-1]
    s = re.sub(r"\s+", "", s)
    return s


def _try_parse_number(s: str) -> Optional[Fraction]:
    if not s or len(s) > 128:
        return None
    m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?/\(?(-?\d+(?:\.\d+)?)\)?", s)
    if m:
        try:
            num = Fraction(m.group(1))
            den = Fraction(m.group(2))
            if den != 0:
                return num / den
        except Exception:
            return None
    try:
        return Fraction(s)
    except Exception:
        return None


_LHS_VAR = re.compile(r"[A-Za-z](?:_\{?\w+\}?)?")


def _answers_equivalent(pred_norm: str, gt_norm: str) -> bool:
    if not pred_norm or not gt_norm:
        return False
    if pred_norm == gt_norm:
        return True

    # Handle single-variable LHS like "x=42" against gold "42" (never strip if gold is an equation).
    if pred_norm.count("=") == 1 and "=" not in gt_norm:
        lhs, rhs = pred_norm.split("=", 1)
        if _LHS_VAR.fullmatch(lhs):
            pred_norm = rhs
            if pred_norm == gt_norm:
                return True

    f_pred = _try_parse_number(pred_norm)
    f_gt = _try_parse_number(gt_norm)
    if f_pred is not None and f_gt is not None:
        if f_pred == f_gt:
            return True
        try:
            if abs(float(f_pred) - float(f_gt)) <= 1e-6 * max(1.0, abs(float(f_gt))):
                return True
        except (OverflowError, ValueError):
            pass

    if sp is not None and len(pred_norm) <= 200 and len(gt_norm) <= 200:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expr_p = sp.sympify(pred_norm.replace("^", "**"))
                expr_g = sp.sympify(gt_norm.replace("^", "**"))
            if sp.simplify(expr_p - expr_g) == 0:
                return True
        except Exception:
            pass
    return False


def verify_math(
    response: str,
    ground_truth: str,
    format_reward: float = 0.0,
) -> Tuple[float, Optional[str], bool, bool]:
    """Verify a model response against a math ground-truth answer.

    Combines built-in normalization/numeric/sympy equivalence with `math_verify` (when installed).
    Returns: (reward, parsed_pred, is_correct, has_format).
    """
    try:
        parsed_pred, has_format = extract_predicted_answer(response)
        pred_norm = normalize_math_answer(parsed_pred)
        gt_norm = normalize_math_answer(ground_truth)
        is_correct = _answers_equivalent(pred_norm, gt_norm)

        if not is_correct and HAVE_MATH_VERIFY and parsed_pred is not None:
            mv_ok = _mv_raw(parsed_pred, str(ground_truth))
            if mv_ok:
                is_correct = True

        if not is_correct and not has_format:
            num = _extract_last_number(response)
            if num is not None and _answers_equivalent(normalize_math_answer(num), gt_norm):
                is_correct = True
                parsed_pred = num

        reward = 1.0 if is_correct else (float(format_reward) if has_format else 0.0)
        return reward, parsed_pred, is_correct, has_format
    except Exception:
        return 0.0, None, False, False
