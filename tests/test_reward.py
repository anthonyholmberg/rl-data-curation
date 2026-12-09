"""Checks for grpo/reward.py, the reward the curation measures with: math, GSM8K and code cases found
when reviewing real answers scored wrongly.

Run inside the image from the repo root (CPU only, ~30 s):
    cluster/in_container.sh python tests/test_reward.py
Add a case here whenever a review finds an answer scored wrongly.
"""
import importlib.util
import json
from pathlib import Path

MATH = [  # (answer, reference, expected score)
    ("\\boxed{5}", "5", 1), ("Answer: 5", "5", 1), ("So the answer is 5.", "5", 1), ("\\boxed{6}", "5", 0),
    ("We get x = 5, so 3 cases remain. Answer: 7", "5", 0), ("\\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}", 1),
    ("\\boxed{\\frac{1}{2}}", "0.5", 1), ("\\boxed{5 \\text{ cm}}", "5", 1), ("\\boxed{x = 5}", "5", 1),
    ("\\boxed{4}, \\boxed{24}, and \\boxed{70}", "70", 0),                 # several candidates boxed
    ("\\boxed{\\lg 2}", "\\lg2", 1), ("is \\boxed{Lys-Thr}.", "\\text{Lys-Thr}", 1),  # text fallback
    ("\\boxed{\\text{Meta-directing}}", "Meta-directing", 1), ("\\boxed{Lys-Ala}", "\\text{Lys-Thr}", 0),
    ("\\boxed{1 : 9}", "1 : 9", 1), ("\\boxed{-64i}", "-64 i", 1),
    ("\\boxed{1.37 \\times 10^{-19}}", "1.4 \\times 10^{-20}", 0),         # tiny numbers
    ("\\boxed{1.37 \\times 10^{-20}}", "1.4 \\times 10^{-20}", 1),
    ("\\boxed{1.4 \\times 10^{-20} \\text{ kg m/s}}", "1.4 \\times 10^{-20}", 1),
    ("\\boxed{2 \\times 10^{-19}}", "1.4 \\times 10^{-20}", 0), ("\\boxed{1.5e-20}", "1.4 \\times 10^{-20}", 0),
    ("\\boxed{1.602 \\times 10^{-19}\\,\\text{C}}", "1.6 \\times 10^{-19} \\text{ C}", 1),
    ("\\boxed{6.63 \\times 10^{-34}}", "6.626 \\times 10^{-34}", 1), ("\\boxed{7 \\times 10^{-34}}", "6.626 \\times 10^{-34}", 0),
    ("\\boxed{-3.0 \\times 10^{-15}}", "-3 \\times 10^{-15}", 1), ("\\boxed{3.0 \\times 10^{-15}}", "-3 \\times 10^{-15}", 0),
]
GSM8K = [  # (answer, reference, expected score)
    ("\\boxed{72}", "72", 1), ("\\boxed{73}", "72", 0), ("#### 72", "72", 1), ("The answer is 72.", "72", 1),
    ("\\boxed{\\$1,250}", "1250", 1), ("\\boxed{\\$1{,}250}", "1250", 1), ("\\boxed{1,250,000}", "1250000", 1),
    ("\\boxed{18 \\text{ dollars}}", "18", 1), ("\\boxed{18 dollars}", "18", 1), ("\\boxed{18 \\text{dollars per hour}}", "18", 1),
    ("\\boxed{45\\%}", "45", 1), ("\\boxed{18.00}", "18", 1), ("\\boxed{-3}", "-3", 1), ("\\boxed{18.5}", "18", 0),
    ("\\boxed{2 \\times 9}", "18", 1),                                   # math-verify evaluates it
    ("\\boxed{5 hours and 30 minutes}", "5", 0), ("\\boxed{18} or \\boxed{20}", "18", 0),
    ("<think>\\boxed{18}</think> so \\boxed{20}", "18", 0),
    # found in the first measurement (train512, Dec 2026)
    ("The final answer is:\n\n#### $12", "12", 1), ("Thus he earned \\$70.\n\n#### \\$70", "70", 1),
    ("total \\$106,000.\n\n#### \n\\$106,000", "106000", 1), ("about 15.5 pounds, so 62.\nThe answer is: 62", "62", 1),
    ("#### 12 apples and 3 pears", "12", 0), ("The answer is: 23/3", "3", 0), ("so \\boxed{.06} dollars", "6", 0),
]
TESTS = json.dumps({"inputs": ["1\nAAAA\n", "1\nNA\n", "1\nNNA\n"], "outputs": ["AAAA\n", "AN\n", "ANN\n"]})
CODE = [  # (answer, expected all-or-nothing, expected partial credit)
    ("```python\ninput()\nprint(''.join(sorted(input())))\n```", 1, 1),
    ("```python\ninput()\nprint(input())\n```", 0, 1 / 3),                  # passes only the trivial test
    ("```python\nx = bytearray(30 * 2**30)\n```", 0, 0),                    # memory cap
    ("no code here", 0, 0),
]


def main():
    spec = importlib.util.spec_from_file_location("reward", Path(__file__).resolve().parent.parent / "grpo/reward.py")
    rw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw)
    bad = 0
    for answer, ref, want in MATH:
        got = rw.compute_score("t", answer, ref, {"verifier": "math"})
        bad += got != want
        print("OK " if got == want else "BAD", f"math  {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, ref, want in GSM8K:
        got = rw.compute_score("gsm8k", answer, ref, {"verifier": "gsm8k"})
        bad += got != want
        print("OK " if got == want else "BAD", f"gsm8k {got:.0f} (want {want})  ref {ref!r}  answer {answer!r}")
    for answer, want, want_partial in CODE:
        got = rw.compute_score("t", answer, TESTS, {"verifier": "code"})
        got_p = rw.compute_score("t", answer, TESTS, {"verifier": "code"}, code_partial_credit=True)
        ok = got == want and abs(got_p - want_partial) < 1e-9
        bad += not ok
        print("OK " if ok else "BAD", f"code  {got:.0f}/{got_p:.2f} (want {want}/{want_partial:.2f})  {answer[:50]!r}")
    print(f"{bad} failure(s)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
