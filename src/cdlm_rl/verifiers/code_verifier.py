"""Subprocess-isolated Python code execution verifier for MBPP / HumanEval."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import List, Optional, Tuple


def extract_python_code(text: str) -> Tuple[str, bool]:
    """Extract Python code from markdown fences or return raw completion."""
    fenced = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip(), True
    return text.strip(), False


def verify_code(
    response: str,
    test_cases: List[str],
    prompt_prefix: str = "",
    timeout_sec: float = 3.0,
    format_reward: float = 0.0,
) -> Tuple[float, Optional[str], bool, bool]:
    """Run unit tests in an isolated subprocess with a strict timeout."""
    code, has_format = extract_python_code(response)
    if not code:
        return 0.0, None, False, False

    full_program = f"{prompt_prefix}\n{code}\n\n" + "\n".join(test_cases)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", full_program],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        is_correct = proc.returncode == 0
    except subprocess.TimeoutExpired:
        is_correct = False
    except Exception:
        is_correct = False

    reward = 1.0 if is_correct else (float(format_reward) if has_format else 0.0)
    return reward, code[:120], is_correct, has_format
