"""verl custom reward function: the reward the curation measures with and comparison runs train with.

The measurement (curate/measure.py) scores every sampled answer with ``compute_score``, the reference audit
(curate/pool.py) checks every reference against it, and grpo/run_grpo.sh trains with it::

    reward.custom_reward_function.path=grpo/reward.py
    reward.custom_reward_function.name=compute_score   (default)

Train the final model with the same reward the data was measured with, or the measured pass rates don't apply.

Based on OpenEuroLLM's oellm_grpo reward (github.com/AnnLo/oellm_grpo), unchanged for its verifiers; adds a
text fallback when math-verify can't parse a single boxed answer equal to the reference, digit-based
comparison for tiny numbers, and the ``gsm8k``
verifier (score_gsm8k): math-verify as for math, plus a fallback for a boxed plain number with a currency
sign, thousands separators or a unit word ("\\$1,250", "18 dollars"), also after "####" or "The answer is:".

Dispatches on ``extra_info["verifier"]``. Verifiers ``ifeval``, ``logic`` and
``workbench`` need external checkers and raise NotImplementedError.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any


def _final_answer_text(solution_str: str) -> str:
    """Drop a reasoning block so answers quoted while thinking are not graded."""
    return solution_str.rsplit("</think>", 1)[-1]


def _boxed_all(text: str) -> list[str]:
    """Contents of every \\boxed{...} in text, braces balanced."""
    out, i = [], text.find("\\boxed")
    while i >= 0:
        j = text.find("{", i)
        if j < 0:
            break
        depth = 0
        for k in range(j, len(text)):
            depth += {"{": 1, "}": -1}.get(text[k], 0)
            if depth == 0:
                out.append(text[j + 1:k])
                break
        else:
            break
        i = text.find("\\boxed", k)
    return out


def _normalize(s: str) -> str:
    """Spelling-level normalization for comparing an answer with the reference as text."""
    s = re.sub(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("$", "").replace("\\dfrac", "\\frac")
    return re.sub(r"\s+", "", s).rstrip(".").lower()


_SCI_NUMBER = re.compile(
    r"^\s*([-+−]?)\s*(\d+(?:\.\d*)?|\.\d+)\s*(?:(?:\\times|\\cdot|×|\*)\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?"
    r"|[eE]([-+]?\d+))?")


def _number_with_precision(s: str):
    """(value, significant digits) of a leading number like 1.4 \\times 10^{-20}, 3.2e-19, -0.05; else None."""
    m = _SCI_NUMBER.match(s.replace("{,}", "").replace(",", ""))
    if not m:
        return None
    sign, mant, exp = m.group(1), m.group(2), m.group(3) or m.group(4) or "0"
    digits = mant.replace(".", "").lstrip("0") or "0"
    value = float(mant) * 10 ** int(exp.replace("−", "-"))
    return (-value if sign in "-−" and sign else value), max(len(digits), 1)


def _tiny_number_score(answer: str, ground_truth: str) -> float | None:
    """Score references below 1e-12 by significant digits; None if the reference isn't such a number.

    math-verify compares numbers to a fixed number of decimal places, so every number below ~1e-15 equals
    every other (base12: an answer of 1.37e-19 matched a reference of 1.4e-20, and answers on such problems
    averaged 0.63 against 0.08 for other science problems). Here the boxed answer must round to the
    reference at the lower of the two precisions, at least 2 digits (1.37e-20 matches 1.4e-20, 6.63e-34
    matches 6.626e-34; 1.37e-19 and 7e-34 don't).
    """
    ref = _number_with_precision(_normalize(ground_truth))
    if ref is None or ref[0] == 0 or abs(ref[0]) >= 1e-12:
        return None
    boxed = _boxed_all(answer)
    if len(set(boxed)) != 1:
        return 0.0
    ans = _number_with_precision(_normalize(boxed[0]))
    if ans is None:
        return 0.0
    (r, sig_ref), (a, sig_ans) = ref, ans
    sig = min(sig_ref, max(sig_ans, 2))  # a rounded answer (6.63 for 6.626) is fine; one digit (7e-34) isn't
    from math import floor, log10

    half_unit = 0.5 * 10 ** (floor(log10(abs(r))) - sig + 1)
    return float(abs(a - r) <= half_unit * 1.0001)


def score_math(solution_str: str, ground_truth: str) -> float:
    """math-verify, with two corrections found by checking base12's answers (not in the original):

    - references below 1e-12 are compared by significant digits (_tiny_number_score);
    - if math-verify says no, a single boxed answer that equals the reference as text is accepted
      (math-verify can't parse some notation, e.g. \\lg 2 vs \\lg2, or words such as Lys-Thr). Only when
      the answer has exactly one distinct boxed value: an answer that boxes several candidates scores 0,
      as it does with math-verify.
    """
    from verl.utils.reward_score import math_verify

    answer = _final_answer_text(solution_str)
    tiny = _tiny_number_score(answer, ground_truth)
    if tiny is not None:
        return tiny
    score = math_verify.compute_score(answer, ground_truth)
    if score < 1:
        boxed = set(_boxed_all(answer))
        if len(boxed) == 1 and _normalize(ground_truth) and _normalize(boxed.pop()) == _normalize(ground_truth):
            return 1.0
    return score


_GSM8K_NUMBER = re.compile(r"(-?\d+(?:\.\d+)?)\.?(?:[a-z]+)*")


def _plain_number(boxed: str) -> float | None:
    """A boxed GSM8K answer read as one number, else None.

    Accepts a currency sign, thousands separators, a percent sign and trailing unit words
    ("\\$1,250", "18 \\text{ dollars}", "18 dollars", "45\\%"). Anything else (an expression, two
    numbers, "5 hours and 30 minutes") is not a plain number and stays at math-verify's verdict.
    """
    s = re.sub(r"\\(?:text|textbf|mathrm|mbox)\{([^{}]*)\}", r" \1 ", boxed)
    s = s.replace("\\$", "").replace("$", "").replace("\\%", "").replace("%", "").replace("{,}", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s).lower()
    m = _GSM8K_NUMBER.fullmatch(s)
    return float(m.group(1)) if m else None


def score_gsm8k(solution_str: str, ground_truth: str) -> float:
    """math-verify (as score_math); if it says no, a single boxed plain number equal to the reference.

    GSM8K references are integers (verl's conversion strips the thousands separators). The fallback reads
    the single distinct boxed value; without one, the text after a final "####" (GSM8K's own format, which
    Prelude uses in ~10% of answers) or a closing "The answer is: ..." line. Several boxed values: no fallback.
    """
    score = score_math(solution_str, ground_truth)
    if score >= 1:
        return score
    final = _final_answer_text(solution_str)
    boxed = set(_boxed_all(final))
    if len(boxed) > 1:
        return score
    if boxed:
        candidate = boxed.pop()
    else:  # GSM8K's own "#### 12" format, or a closing "The answer is: 12" line
        m = re.search(r"####\s*([^\n]+)\s*$", final) or re.search(r"answer is:?\s*([^\n]+?)\.?\s*$", final, re.I)
        if not m:
            return score
        candidate = m.group(1)
    value = _plain_number(candidate)
    try:
        reference = float(ground_truth.replace(",", ""))
    except ValueError:
        return score
    return float(value is not None and abs(value - reference) < 1e-6)


def score_mcqa(solution_str: str, ground_truth: str, kwargs: dict[str, Any]) -> float:
    matches = re.findall(kwargs["output_regex"], _final_answer_text(solution_str))
    return float(bool(matches) and matches[-1].strip().upper() == ground_truth.strip().upper())


CODE_MEMORY_LIMIT_GB = float(os.environ.get("CODE_REWARD_MEMORY_GB", "4"))


def _limit_code_memory() -> None:
    """Cap the memory of model-written programs run by the code checker.

    verl's prime_code runs each program in a forked process with no memory limit. On a GB10 the CPU
    and GPU share 128 GB, so one program allocating ~20 GB (e.g. a huge list) gets the whole training
    job killed by Ray's out-of-memory monitor. This wraps prime_code's guard so the program's
    address space may grow by at most CODE_REWARD_MEMORY_GB beyond what the forked process already
    has; past that it gets a MemoryError and fails the test. Added here, not in the original.
    """
    from verl.utils.reward_score.prime_code import testing_util

    if getattr(testing_util, "_gb10_memory_limited", False):
        return
    original_guard = testing_util.reliability_guard

    def guard(maximum_memory_bytes=None):
        import resource

        with open("/proc/self/status") as f:
            vm_kb = next(int(line.split()[1]) for line in f if line.startswith("VmSize:"))
        limit = vm_kb * 1024 + int(CODE_MEMORY_LIMIT_GB * 2**30)
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        original_guard(maximum_memory_bytes)

    testing_util.reliability_guard = guard
    testing_util._gb10_memory_limited = True


CODE_TIMEOUT_S = 10  # per test, and (+1 s) for the whole test run; verl's prime_code uses 5


def score_code(solution_str: str, ground_truth: str, partial_credit: bool = False) -> float:
    """1 if the program passes every test, else 0 (default); partial_credit=True restores the original.

    The original (prime_code continuous=True) gave the share of the first 10 tests passed. In base12
    that was most of the code reward: 28% of code answers got partial credit, 2.5% passed everything,
    and wrong programs earned points on trivial tests (e.g. an input of one repeated letter), which
    GRPO then reinforces. Switch back per run with
    +reward.custom_reward_function.reward_kwargs.code_partial_credit=true
    """
    from verl.utils.reward_score import prime_code
    from verl.utils.reward_score.prime_code.utils import check_correctness

    _limit_code_memory()
    completion = _final_answer_text(solution_str)
    if partial_credit:
        result = prime_code.compute_score(completion, ground_truth, continuous=True)
        return float(result[0] if isinstance(result, tuple) else result)
    solution = completion.split("```python")[-1].split("```")[0]  # as prime_code extracts it
    try:
        tests = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
        res, _ = check_correctness(in_outs=tests, generation=solution, timeout=CODE_TIMEOUT_S, debug=False)
    except Exception:
        return 0.0
    return float(bool(res) and all(r is True for r in res))


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def score_json_schema(solution_str: str, ground_truth: str) -> float:
    import jsonschema

    text = _final_answer_text(solution_str).strip()
    fenced = _JSON_FENCE.findall(text)
    candidate = fenced[-1] if fenced else text
    try:
        jsonschema.validate(json.loads(candidate), json.loads(ground_truth))
    except (json.JSONDecodeError, jsonschema.ValidationError):
        return 0.0
    return 1.0


def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: dict[str, Any] | None = None,
    code_partial_credit: bool = False,
    **_: Any,
) -> float:
    if extra_info is None:
        raise ValueError(f"{data_source}: extra_info with a `verifier` key is required")
    verifier = extra_info["verifier"]
    kwargs = json.loads(extra_info.get("verifier_kwargs") or "{}")
    if verifier == "math":
        return score_math(solution_str, ground_truth)
    if verifier == "gsm8k":
        return score_gsm8k(solution_str, ground_truth)
    if verifier == "mcqa":
        return score_mcqa(solution_str, ground_truth, kwargs)
    if verifier == "code":
        return score_code(solution_str, ground_truth, partial_credit=code_partial_credit)
    if verifier == "json_schema":
        return score_json_schema(solution_str, ground_truth)
    raise NotImplementedError(f"{data_source}: no checker for verifier {verifier!r}")
