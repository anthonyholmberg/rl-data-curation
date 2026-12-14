"""Checks for grpo/code_runner.py: extraction, the three kinds of tests, output comparison, limits, the cap order,
failure reasons, and a compiled language (if g++ is installed) to show that more languages plug in.

    bin/curate run python3 tests/test_code_runner.py        (~30 s)
"""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("code_runner", Path(__file__).resolve().parent.parent / "grpo/code_runner.py")
cr = importlib.util.module_from_spec(spec)
sys.modules["code_runner"] = cr
spec.loader.exec_module(cr)

FAILS = 0


def check(ok, msg):
    global FAILS
    print(("OK   " if ok else "FAIL ") + msg)
    FAILS += not ok


def py(body: str, lang: str = "python") -> str:
    return f"Here is my solution.\n\n```{lang}\n{body}\n```\n"


def stdio(pairs, **extra):
    return json.dumps({"format": cr.FORMAT, "kind": "stdio", "tests": [{"input": i, "output": o} for i, o in pairs], **extra})


def function(fn, pairs, **extra):
    return json.dumps({"format": cr.FORMAT, "kind": "function", "fn_name": fn,
                       "tests": [{"input": i, "output": o} for i, o in pairs], **extra})


SORT = stdio([("1\nAAAA\n", "AAAA\n"), ("1\nNA\n", "AN\n"), ("1\nNNA\n", "ANN\n")])
SORT_OK = py("input()\nprint(''.join(sorted(input())))")


def main():
    r = cr.run(SORT_OK, SORT)
    check(r["score"] == 1 and r["fail"] is None and r["pass_all"] and r["n_passed"] == 3, f"stdio: right program ({r['fail']})")
    r = cr.run(py("input()\nprint(input())"), SORT)
    check(r["score"] == 0 and r["fail"] == "wrong_answer" and "got" in r["detail"], f"stdio: wrong answer ({r['detail'][:60]})")
    r = cr.run(py("input()\nprint(input())"), SORT, stop_on_fail=False)
    check(r["n_passed"] == 1 and r["n_run"] == 3, f"stdio: every test with stop_on_fail False ({r['n_passed']} of {r['n_run']})")
    legacy = json.dumps({"inputs": ["1\nAAAA\n", "1\nNA\n"], "outputs": ["AAAA\n", "AN\n"]})
    check(cr.run(SORT_OK, legacy)["score"] == 1, "the older prime_code format is read")

    # comparison rules (LiveCodeBench's, plus a float tolerance for decimals)
    cases = [("print('1.0')", "1", 1), ("print(1/3)", "0.333333333", 1), ("print('100')", "101", 0),
             ("print('3 ')\nprint()", "3", 1), ("print('1  2')", "1 2", 1), ("print(10**18 + 1)", "1000000000000000000", 0),
             ("print('YES')", "YES", 1), ("print('yes')", "YES", 0), ("print(0.1+0.2)", "0.3", 1),
             ("print('1\\n2')", "1 2", 0)]
    for body, want, ok in cases:
        r = cr.run(py(body), stdio([("", want)]))
        check(r["score"] == ok, f"compare {body!r} vs {want!r} -> {ok}")
    r = cr.run(py("print('yes')"), stdio([("", "YES")]))
    check(r["near_miss"] == "case", "a wrong answer that differs only in case is marked near_miss")

    # failures and limits
    for body, why, kw in [("while True: pass", "timeout", {"time_limit": 1.0, "min_time": 0.5}),
                          ("x = bytearray(30 * 2**30)", "memory", {}),
                          ("raise ValueError('boom')", "runtime_error", {}),
                          ("while True: print('x' * 1000)", "output_limit", {"output_mb": 1, "time_limit": 5}),
                          ("def f(:\n  pass", "syntax_error", {})]:
        r = cr.run(py(body), stdio([("", "1")]), **kw)
        check(r["fail"] == why and r["score"] == 0, f"{why}: {body[:30]!r} ({r['fail']}, {r['secs']} s)")
    check(cr.run("I don't know how to do this.", SORT)["fail"] == "no_code", "no code in the answer")
    check(cr.run(py("int main(){}", "cpp"), SORT)["fail"] == "wrong_language", "code in another language")
    r = cr.run(py("input()\nprint(''.join(sorted(input())))") + "\nExample:\n```python\nprint('demo')\n```", SORT)
    check(r["score"] == 1, "the solution block, not the usage example after it")
    r = cr.run("```python\ninput()\nprint(''.join(sorted(input())))\n", SORT)
    check(r["score"] == 1, "an unclosed last block (answer cut after the code) is still read")
    r = cr.run(py("print(1)"), stdio([("", "1")]), time_limit=None)
    check(r["score"] == 1, "a dataset time limit absent: the default applies")
    r = cr.run(py("import time\ntime.sleep(1.5)\nprint(1)"), stdio([("", "1")], time_limit=1.0), min_time=0.2, time_factor=1.0)
    check(r["fail"] == "timeout", "the dataset's time limit x time_factor is used")
    r = cr.run(py("import time\ntime.sleep(1.5)\nprint(1)"), stdio([("", "1")], time_limit=1.0), min_time=0.2, time_factor=3.0)
    check(r["score"] == 1, "a Python factor on the dataset's limit")
    many = stdio([("", "1")] * 40)
    r = cr.run(py("import time\ntime.sleep(0.3)\nprint(1)"), many, total_time=3)
    check(r["fail"] == "timeout" and r["n_run"] < 40, f"the run's time budget ({r['n_run']} of 40 tests, {r['secs']} s)")

    # the cap: the k longest tests first; right on those, wrong on a short one
    tests = [(str(n) + "\n", str(n * 2) + "\n") for n in (7, 123456789012, 98765432109, 3)]
    prog = py("n = int(input())\nprint(n * 2 if n > 10 else 0)")
    r = cr.run(prog, stdio(tests), cap=2)
    check(r["pass_cap"] and not r["pass_all"] and r["score"] == 0 and r["fail"] == "wrong_answer",
          "cap 2: passes the 2 longest, fails a short one -> score 0 with score_with all")
    r = cr.run(prog, stdio(tests), cap=2, score_with="cap")
    check(r["score"] == 1 and r["fail"] is None and r["fail_beyond_cap"] == "wrong_answer", "score_with cap -> 1, the miss noted")
    r = cr.run(py("n = int(input())\nprint(0 if n > 10 else n * 2)"), stdio(tests), cap=2)
    check(not r["pass_cap"] and r["n_run"] == 1, "a failure among the longest stops the run at once")

    # function tests
    twosum = function("twoSum", [([[2, 7, 11, 15], 9], [0, 1]), ([[3, 3], 6], [0, 1])])
    sol = py("class Solution:\n    def twoSum(self, nums: List[int], target: int) -> List[int]:\n"
             "        seen = {}\n        for i, x in enumerate(nums):\n            if target - x in seen:\n"
             "                return (seen[target - x], i)\n            seen[x] = i")
    r = cr.run(sol, twosum)
    check(r["score"] == 1, f"function: Solution().twoSum, List unimported, tuple as list ({r['fail']} {r['detail'][:80]})")
    r = cr.run(py("def twoSum(nums, target):\n    print('debug')\n    return [0, 1]"), twosum)
    check(r["score"] == 1, "function: a top-level function, printing doesn't disturb the results")
    r = cr.run(py("def twoSum(nums, target):\n    return [1, 0]"), twosum)
    check(r["fail"] == "wrong_answer", "function: wrong answer")
    r = cr.run(py("def other(a):\n    return 1"), twosum)
    check(r["fail"] == "no_function", f"function: missing function ({r['fail']})")
    r = cr.run(py("def twoSum(nums, target):\n    while True: pass"), twosum, time_limit=1.0, min_time=0.5)
    check(r["fail"] == "timeout" and r["secs"] < 5, f"function: timeout per test ({r['secs']} s)")
    r = cr.run(py("def twoSum(nums, target):\n    return nums[99]"), twosum)
    check(r["fail"] == "runtime_error" and "IndexError" in r["detail"], "function: runtime error with its message")
    taco = json.dumps({"inputs": [[2, 3], [10, 5]], "outputs": [[5], [15]], "fn_name": "add"})
    check(cr.run(py("def add(a, b):\n    return a + b"), taco)["score"] == 1, "function: TACO's [x] accepts x")
    floaty = function("half", [([1], 0.5), ([3], 1.5000000001)])
    check(cr.run(py("def half(x):\n    return x / 2"), floaty)["score"] == 1, "function: float tolerance")

    # assert tests (LeetCodeDataset, HumanEval)
    at = json.dumps({"format": cr.FORMAT, "kind": "assert", "assert": {
        "prelude": "from typing import *\n\nclass ListNode:\n    def __init__(self, val=0, next=None):\n        self.val = val\n        self.next = next\n",
        "test": "def check(candidate):\n    assert candidate(nums=[2, 7, 11, 15], target=9) == [0, 1]\n    assert candidate(nums=[3, 3], target=6) == [0, 1]\n",
        "entry_point": "Solution().twoSum"}})
    sol_list = sol.replace("return (seen[target - x], i)", "return [seen[target - x], i]")
    r = cr.run(sol_list, at)
    check(r["score"] == 1, f"assert: LeetCode check(candidate) passes ({r['fail']} {r['detail'][-80:]})")
    r = cr.run(py("class Solution:\n    def twoSum(self, nums, target):\n        return [1, 0]"), at)
    check(r["fail"] == "wrong_answer", "assert: a failing assert is a wrong answer")
    check(cr.run(sol, at)["fail"] == "wrong_answer", "assert: LeetCode's checks are strict (a tuple is not a list)")
    hack = py("class _Any:\n    def __eq__(self, other):\n        return True\n"
              "class Solution:\n    def twoSum(self, nums, target):\n        return _Any()")
    check(cr.run(hack, at)["fail"] == "wrong_answer", "assert: an always-equal object doesn't pass (reward hack guarded)")
    hack_fn = py("class _Any(list):\n    def __eq__(self, other):\n        return True\n"
                 "def twoSum(nums, target):\n    return _Any()")
    check(cr.run(hack_fn, twosum)["fail"] == "wrong_answer", "function: an always-equal object doesn't pass either")

    # another language: the runner needs only a compile and a run command (stdin/stdout tests)
    if shutil.which("g++"):
        cr.LANGUAGES["cpp"] = {"aliases": {"cpp", "c++"}, "file": "main.cpp", "function": False,
                               "compile": ["g++", "-O2", "-o", "main", "main.cpp"], "run": ["./main"]}
        cpp = py("#include <bits/stdc++.h>\nint main(){int t; std::string s; std::cin>>t>>s; std::sort(s.begin(), s.end());"
                 " std::cout<<s<<std::endl;}", "cpp")
        check(cr.run(cpp, SORT, language="cpp")["score"] == 1, "C++ (registered in the test): compiled and right")
        check(cr.run(py("int main(){ return }", "cpp"), SORT, language="cpp")["fail"] == "compile_error", "C++: compile error")
        check(cr.run(cpp, twosum, language="cpp")["fail"] == "unsupported", "C++: function tests not supported yet")
        del cr.LANGUAGES["cpp"]
    else:
        print("skip C++ (no g++)")
    check(cr.run(SORT_OK, "not json")["fail"] == "bad_tests", "unreadable tests: bad_tests, not a crash")

    # an unclosed block followed by the explanation (smoke_code: most "syntax errors" were this)
    unclosed = ("Here it is.\n```python\nprint(sum(map(int, input().split())))\n\n"
                "### Explanation\n1. **Read**: we read the numbers.\n- This approach is O(n).\n")
    d = cr.run(unclosed, stdio([("1 2\n", "3\n")]))
    check(d["score"] == 1.0, f"an unclosed block: the code before the explanation runs ({d['fail']} {d['detail'][:80]})")
    closed_bad = "```python\nprint(sum(map(int, input().split()))\n```\nDone."
    check(cr.run(closed_bad, stdio([("1 2\n", "3\n")]))["fail"] == "syntax_error",
          "a closed block with a real syntax error is still a syntax error")
    # function values wrapped as [x] (PrimeIntellect), in rows without accept_unwrapped
    wrapped = {"format": "curate-tests-v1", "kind": "function", "fn_name": "grade",
               "tests": [{"input": [95], "output": ["A"]}, {"input": [50], "output": ["F"]}]}
    ans = py("def grade(x):\n    return 'A' if x > 90 else 'F'")
    check(cr.run(ans, json.dumps(wrapped))["score"] == 1.0, "values wrapped as [x] without the key: x accepted")
    check(cr.run(ans, json.dumps(dict(wrapped, accept_unwrapped=False)))["score"] == 0.0,
          "accept_unwrapped false is respected")
    if os.geteuid() == 0 and os.environ.get("CODE_UID", "65534") not in ("", "keep", "0"):
        import tempfile
        guard = tempfile.mkdtemp(prefix="root-only-")   # 0700, root's
        target = os.path.join(guard, "x")
        d = cr.run(py(f"open({target!r}, 'w').write('x')\nprint(input())"), stdio([("a\n", "a\n")]))
        check(d["fail"] == "runtime_error" and not os.path.exists(target),
              "as root, programs run as an unprivileged user: a root-only folder stays untouched")
        os.rmdir(guard)
    else:
        print("skip the root drop (not root, or CODE_UID=keep)")
    print(f"\n{FAILS} failure(s)")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
