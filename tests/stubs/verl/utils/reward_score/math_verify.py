"""Test stand-in for verl.utils.reward_score.math_verify, so grpo/reward.py and the curate tests run without
verl installed. Only used with PYTHONPATH=tests/stubs; the image has the real one.

Like verl's version in the gb10-verl image, it runs math-verify in its own worker processes (math-verify's
timeout uses signals, which work only in a process's main thread), so callers can score from threads, and
like the real one it fails in a daemonic worker process of the caller: tests then see the same errors as the
cluster ("daemonic processes are not allowed to have children").
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

_POOL = None


def _verify(model_output: str, ground_truth: str, timeout_score: float) -> float:
    from math_verify.errors import TimeoutException
    from math_verify.metric import math_metric
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    verify_func = math_metric(gold_extraction_target=(LatexExtractionConfig(),),
                              pred_extraction_target=(ExprExtractionConfig(), LatexExtractionConfig()))
    try:
        score, _ = verify_func(["\\boxed{" + ground_truth + "}"], [model_output])
        return score
    except TimeoutException:
        return timeout_score
    except Exception:
        return 0.0


def compute_score(model_output: str, ground_truth: str, timeout_score: float = 0) -> float:
    global _POOL
    if mp.current_process().daemon:
        print("Error in math_verify compute_score: daemonic processes are not allowed to have children")
        return 0.0
    if _POOL is None:
        _POOL = ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"))
    try:
        return _POOL.submit(_verify, model_output, ground_truth, timeout_score).result(timeout=30)
    except FutureTimeout:
        return timeout_score
