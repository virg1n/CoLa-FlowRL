"""Subprocess-isolated Python code execution verifier for MBPP / HumanEval."""

from __future__ import annotations

import re
import subprocess
import sys
from typing import List, Optional, Tuple


def extract_python_code(text: str) -> Tuple[str, bool]:
    """Extract Python code from markdown fences or return raw completion."""
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced[-1].strip(), True
    return text.strip(), False


def _prepare_humaneval_program(code: str, humaneval_prompt: str, entry_point: str) -> str:
    """Combine HumanEval prompt prefix/signature with either a full-function or body-only completion."""
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", code):
        prefix_lines: List[str] = []
        for line in humaneval_prompt.splitlines():
            if re.match(rf"^\s*def\s+{re.escape(entry_point)}\b", line):
                break
            prefix_lines.append(line)
        he_prefix = "\n".join(prefix_lines).strip()
        return f"{he_prefix}\n{code}" if he_prefix else code

    # Body-only completion: restore indentation on line 0 stripped by extract_python_code().strip().
    lines = code.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        any_indented_later = any(ln.startswith((" ", "\t")) for ln in lines[1:] if ln.strip())
        if any_indented_later:
            lines[0] = "    " + lines[0]
        else:
            lines = [("    " + ln if ln.strip() else ln) for ln in lines]
    body = "\n".join(lines)
    return f"{humaneval_prompt.rstrip()}\n{body}"


def verify_code(
    response: str,
    test_cases: List[str],
    prompt_prefix: str = "",
    timeout_sec: float = 2.0,
    format_reward: float = 0.0,
    entry_point: Optional[str] = None,
    humaneval_prompt: Optional[str] = None,
) -> Tuple[float, Optional[str], bool, bool]:
    """Run unit tests in an isolated subprocess with a strict timeout."""
    code, has_format = extract_python_code(response)
    if not code:
        return 0.0, None, False, False

    if humaneval_prompt and entry_point:
        code_block = _prepare_humaneval_program(code, humaneval_prompt, entry_point)
    else:
        code_block = code

    prefix = f"{prompt_prefix}\n" if prompt_prefix.strip() else ""
    full_program = f"{prefix}{code_block}\n\n" + "\n".join(test_cases)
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
