"""Runs a model-written program against a problem's tests: the code part of the reward (grpo/reward.py), used
the same way by the curation's measurement and by training.

Every program runs as its own process, with the tests' input on stdin and its output compared afterwards, the way
judges such as SandboxFusion and Piston do it. That makes the runner independent of the program's language: a
language is a file name, an optional compile command and a run command (LANGUAGES below). Python is the only one
switched on now; function-style and assert-style tests (LeetCode, HumanEval) exist only for Python, while
stdin/stdout tests work for any language.

What is reused from LiveCodeBench's grader (via rllm/DeepCoder, Apache-2.0) and the APPS/TACO tester:
  - stdio comparison: the whole output and each line stripped, line counts equal, each line equal as text or as
    a list of numbers (Decimal) -- plus a float tolerance for tokens with a decimal point or exponent (problems
    that accept an absolute or relative error); see _same_output
  - function tests: the solution module gets LiveCodeBench's import header, the function is Solution().<name>
    when there is a class Solution, else a top-level function; tuples count as lists; a TACO expected output
    wrapped in a one-element list also matches its element
  - the cap on tests (rllm): the k tests with the longest inputs, which tend to be the ones that catch slow or
    wrong programs

Tests run in a fixed order: the k longest first, then the rest in their original order, stopping at the first
failure. So one run tells both whether the program passes the k longest tests (pass_cap) and whether it passes
all of them (pass_all), at the cost of one run; the reward uses one or the other (score_with).

Ground truth (curate-tests-v1, written by the curation's adapters, curate/code_tests.py):
    {"format": "curate-tests-v1", "kind": "stdio" | "function" | "assert",
     "tests": [{"input": <stdin text | list of arguments>, "output": <expected stdout text | value>}, ...],
     "fn_name": "maxProfit",                    # function tests
     "accept_unwrapped": false,                 # function tests from TACO: [x] also accepts x
     "assert": {"prelude": "...", "test": "def check(candidate): ...", "entry_point": "Solution().twoSum"},
     "time_limit": 2.0, "memory_mb": 256}       # the dataset's limits, if it has them (C++ judges' limits)
The older prime_code format, {"inputs": [...], "outputs": [...], "fn_name": ...}, is read too.

Limits: a time limit per test (the dataset's x time_factor for Python, clamped; or time_limit), a memory limit
(address space) and an output limit per process, and a time budget for the whole run. Programs run in a fresh
temporary folder with a minimal environment. Run as root (the GB10s' containers), each program runs as an
unprivileged user instead (CODE_UID, default 65534 = nobody; "keep" to stay root), so it can't change the mounted
file systems. This is not a security sandbox: set CODE_SANDBOX to a command prefix that is one (e.g. "firejail
--quiet --net=none --private" or a bwrap call) where the cluster allows it. CODE_TMP: where the temporary folders go
(default the system's; as root, every folder above it must be reachable by CODE_UID).
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from decimal import Decimal, InvalidOperation

FORMAT = "curate-tests-v1"

DEFAULTS = {
    "language": "python",
    "time_limit": 6.0,      # seconds per test when the dataset gives none (LiveCodeBench's grader: 6)
    "time_factor": 3.0,     # a dataset's limit (meant for C++) x this, for Python
    "min_time": 2.0,        # clamp of the per-test limit
    "max_time": 20.0,
    "total_time": 120.0,    # budget for one program's whole run (all tests)
    "memory_mb": 4096,      # address space per process
    "output_mb": 64,        # output size per process
    "cap": 15,              # pass_cap: the cap longest tests (rllm's choice)
    "score_with": "all",    # the score: "all" tests, or "cap" (the cap longest only)
    "float_tol": 1e-6,      # absolute or relative, for tokens written with a decimal point or exponent
    "stop_on_fail": True,   # False: run every test (partial credit needs it)
}

# A language: aliases in code fences, the file the program is written to, an optional compile command (run once,
# in the program's folder) and the run command. "function" says whether function/assert tests are supported.
LANGUAGES = {
    "python": {"aliases": {"python", "python3", "py", "py3"}, "file": "main.py", "compile": None,
               "run": ["{python}", "-I", "main.py"], "function": True},
    # Phase 2 (stdin/stdout tests only until a harness exists), for example:
    # "cpp": {"aliases": {"cpp", "c++", "cc"}, "file": "main.cpp", "function": False,
    #         "compile": ["g++", "-O2", "-std=c++17", "-o", "main", "main.cpp"], "run": ["./main"]},
}

FAILURES = ("no_code", "wrong_language", "syntax_error", "compile_error", "no_function", "wrong_answer",
            "runtime_error", "timeout", "memory", "output_limit", "unsupported", "bad_tests", "harness_error")

# LiveCodeBench's import header for function-style solutions (they may use List, defaultdict, ... unimported)
IMPORT_HEADER = """from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string
import re
import datetime
import collections
import heapq
import bisect
import copy
import math
import random
import statistics
import itertools
import functools
import operator
import io
import sys
import json
sys.setrecursionlimit(50000)
"""

# The harness for function tests: loads the solution, calls the function on each argument list, writes one JSON
# line per test to results.jsonl. It never sees the expected outputs.
HARNESS = r'''
import json, signal, sys, time
PER_TEST, NAME = float(sys.argv[1]), sys.argv[2]
class _Timeout(BaseException):
    pass
def _alarm(*_):
    raise _Timeout()
signal.signal(signal.SIGALRM, _alarm)
res = open("results.jsonl", "w")
def put(rec):
    res.write(json.dumps(rec, default=repr) + "\n"); res.flush()
def plain(x):
    if isinstance(x, tuple):
        x = list(x)
    if isinstance(x, list):
        return [plain(v) for v in x]
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    return x
ns = {"__name__": "solution"}
try:
    exec(compile(open("header.py").read() + "\n" + open("solution.py").read(), "solution.py", "exec"), ns)
except BaseException as e:
    put({"load_error": type(e).__name__ + ": " + str(e)[:300]}); sys.exit(0)
fn = None
if NAME.startswith("Solution()."):
    NAME = NAME[len("Solution()."):]
if "Solution" in ns and isinstance(ns["Solution"], type):
    try:
        fn = getattr(ns["Solution"](), NAME, None)
    except BaseException:
        fn = None
if fn is None:
    fn = ns.get(NAME)
if not callable(fn):
    put({"no_function": NAME}); sys.exit(0)
for args in json.load(open("args.json")):
    signal.setitimer(signal.ITIMER_REAL, PER_TEST)
    try:
        r = fn(*args)
        signal.setitimer(signal.ITIMER_REAL, 0)
        put({"ok": True, "r": plain(r)})
    except _Timeout:
        put({"ok": False, "why": "timeout"}); break
    except MemoryError:
        signal.setitimer(signal.ITIMER_REAL, 0)
        put({"ok": False, "why": "memory"}); break
    except BaseException as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        put({"ok": False, "why": "runtime_error", "err": type(e).__name__ + ": " + str(e)[:200]}); break
'''

# Assert-style checks compare the program's own return values with ==, so an object whose __eq__ always says
# True would pass every assert (a reward hack GRPO could find). The candidate is wrapped: a result must be a
# builtin type or one of LeetCode's helper classes (defined by the problem's prelude, not the program).
ASSERT_GUARD = """
def __curate_guard(f):
    allowed = {"ListNode", "TreeNode", "Node"}
    def g(*a, **k):
        r = f(*a, **k)
        t = type(r)
        if t.__module__ != "builtins" and t.__name__ not in allowed:
            raise AssertionError("result of unexpected type " + t.__name__)
        return r
    return g
"""

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+#.-]*)[^\n]*\n(.*?)(```|\Z)", re.S)
_READS_INPUT = re.compile(r"\binput\s*\(|sys\.stdin|open\s*\(\s*0|stdin\.")


# ---- ground truth ----

def normalize_tests(gt) -> dict:
    """curate-tests-v1 from what a row holds (JSON text or a dict; the older prime_code format too)."""
    if isinstance(gt, str):
        gt = json.loads(gt)
    if isinstance(gt, dict) and gt.get("format") == FORMAT:
        return gt
    if isinstance(gt, dict) and "inputs" in gt and "outputs" in gt:   # prime_code / APPS / TACO
        fn = gt.get("fn_name") or None
        return {"format": FORMAT, "kind": "function" if fn else "stdio", "fn_name": fn, "accept_unwrapped": bool(fn),
                "tests": [{"input": i, "output": o} for i, o in zip(gt["inputs"], gt["outputs"])]}
    raise ValueError("unknown test format")


# ---- extracting the program from an answer ----

def extract_code(text: str, language: str = "python", fn_name: str | None = None) -> tuple[str | None, str | None]:
    """(program, None) or (None, "no_code" | "wrong_language"). The last fenced block in the target language (or
    without a language tag); among several, the last that looks like the solution: one that reads input for stdio
    problems, one that defines the function for function problems (models often add a usage example after it)."""
    aliases = LANGUAGES[language]["aliases"]
    blocks = [(lang.lower(), body if close else _cut_prose(body, language))
              for lang, body, close in _FENCE.findall(text or "")]
    mine = [b for lang, b in blocks if lang in aliases or lang == ""]
    if not mine:
        return None, ("wrong_language" if blocks else "no_code")
    if fn_name:
        name = fn_name.split(".")[-1]
        pick = [b for b in mine if re.search(rf"\bdef\s+{re.escape(name)}\s*\(|\bclass\s+Solution\b", b)]
    else:
        pick = [b for b in mine if _READS_INPUT.search(b)]
    code = (pick or mine)[-1]
    return (code, None) if code.strip() else (None, "no_code")


def _parses(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(code, "main.py", "exec")
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return False


def _cut_prose(body: str, language: str) -> str:
    """A block the answer never closed runs to the end of the answer, explanation included (models often forget
    the closing fence and go on in prose). Python: the longest leading part that parses, if the whole doesn't
    (the program is still judged by its tests). Other languages: unchanged."""
    if language != "python" or _parses(body):
        return body
    lines = body.split("\n")
    for end in range(len(lines) - 1, 0, -1):
        part = "\n".join(lines[:end]).rstrip()
        if part and _parses(part):
            return part + "\n"
    return body


# ---- comparing outputs ----

def _tokens_equal(a: str, b: str, tol: float) -> bool:
    if a == b:
        return True
    try:
        da, db = Decimal(a), Decimal(b)
    except (InvalidOperation, ValueError):
        return False
    if da == db:
        return True
    if tol and any(c in s for s in (a, b) for c in ".eE"):
        try:
            fa, fb = float(a), float(b)
        except ValueError:
            return False
        return abs(fa - fb) <= tol or abs(fa - fb) <= tol * max(abs(fa), abs(fb))
    return False


def _same_output(got: str, want: str, tol: float) -> bool:
    g = [ln.strip() for ln in got.strip().split("\n")]
    w = [ln.strip() for ln in str(want).strip().split("\n")]
    if len(g) != len(w):
        return False
    for gl, wl in zip(g, w):
        if gl == wl:
            continue
        gt, wt = gl.split(), wl.split()
        if len(gt) != len(wt) or not all(_tokens_equal(x, y, tol) for x, y in zip(gt, wt)):
            return False
    return True


def _near_miss(got: str, want: str) -> str | None:
    """A wrong answer that differs only in letter case or whitespace: often a lenient judge would accept it."""
    if got.strip().lower() == str(want).strip().lower():
        return "case"
    if "".join(got.split()) == "".join(str(want).split()):
        return "whitespace"
    return None


def wrapped_outputs(items: list) -> bool:
    """Every expected value a one-element list: the dataset wraps return values (TACO, PrimeIntellect)."""
    return bool(items) and all(isinstance(t.get("output"), list) and len(t["output"]) == 1 for t in items)


def _same_value(got, want, tol: float, unwrap: bool) -> bool:
    def eq(a, b):
        if isinstance(a, bool) or isinstance(b, bool):
            return a == b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return a == b or (isinstance(a, float) or isinstance(b, float)) and tol and \
                abs(a - b) <= max(tol, tol * max(abs(a), abs(b)))
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
        return a == b
    return eq(got, want) or (unwrap and isinstance(want, list) and len(want) == 1 and eq(got, want[0]))


# ---- running ----

def _limits(cfg: dict, tests: dict) -> dict:
    lim = dict(cfg)
    if tests.get("time_limit"):
        lim["per_test"] = min(max(float(tests["time_limit"]) * cfg["time_factor"], cfg["min_time"]), cfg["max_time"])
    else:
        lim["per_test"] = float(cfg["time_limit"])
    return lim


def _run_as() -> dict:
    """Popen arguments that drop root to CODE_UID for the program (nothing when not root)."""
    if os.geteuid() != 0:
        return {}
    v = os.environ.get("CODE_UID", "65534").strip()
    if v in ("", "keep", "0"):
        return {}
    return {"user": int(v), "group": int(os.environ.get("CODE_GID", v)), "extra_groups": []}


def _exec(cmd: list[str], cwd: str, stdin_path: str | None, timeout: float, lim: dict) -> dict:
    """Run one process with the limits; {status, stdout, stderr, secs}. status: ok, runtime_error, timeout,
    memory, output_limit, harness_error."""
    mem_kb, out_kb = int(lim["memory_mb"]) * 1024, int(lim["output_mb"]) * 1024
    cpu = int(timeout) + 2
    shell = f'ulimit -c 0; ulimit -v {mem_kb} && ulimit -f {out_kb} && ulimit -t {cpu} || exit 125; exec "$@"'
    full = shlex.split(os.environ.get("CODE_SANDBOX", "")) + ["/bin/bash", "-c", shell, "run"] + cmd
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": cwd, "TMPDIR": cwd, "LANG": "C.UTF-8",
           "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    out_p, err_p = os.path.join(cwd, ".stdout"), os.path.join(cwd, ".stderr")
    t0 = time.time()
    with open(stdin_path or os.devnull, "rb") as fin, open(out_p, "wb") as fout, open(err_p, "wb") as ferr:
        try:
            p = subprocess.Popen(full, cwd=cwd, stdin=fin, stdout=fout, stderr=ferr, env=env, start_new_session=True,
                                 **_run_as())
        except OSError as e:
            return {"status": "harness_error", "stdout": "", "stderr": str(e), "secs": 0.0}
        try:
            rc = p.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
            rc = p.wait()
    secs = time.time() - t0
    with open(out_p, "rb") as f:
        stdout = f.read(int(lim["output_mb"]) * 1024 * 1024).decode("utf-8", "replace")
    with open(err_p, "rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 4000))
        stderr = f.read().decode("utf-8", "replace")
    if timed_out or rc in (-24, 128 + 24) or rc == -9 and secs >= timeout * 0.95:   # SIGXCPU
        status = "timeout"
    elif rc in (-25, 128 + 25) or "File size limit exceeded" in stderr or "File too large" in stderr:   # SIGXFSZ
        # (Python ignores SIGXFSZ: its write fails with "File too large" instead)
        status = "output_limit"
    elif rc == 125:
        status = "harness_error"
    elif rc != 0:
        status = "memory" if "MemoryError" in stderr or "std::bad_alloc" in stderr else "runtime_error"
    else:
        status = "ok"
    return {"status": status, "stdout": stdout, "stderr": stderr, "secs": secs}


def _order(tests: list, cap: int) -> list[int]:
    """Indices: the cap longest inputs first (longest first), then the rest in their original order."""
    by_len = sorted(range(len(tests)), key=lambda i: (-_input_size(tests[i]["input"]), i))
    first = by_len[:cap] if cap else []
    seen = set(first)
    return first + [i for i in range(len(tests)) if i not in seen]


def _input_size(x) -> int:
    return len(x) if isinstance(x, str) else len(json.dumps(x, default=str))


def run(answer: str, ground_truth, **settings) -> dict:
    """Score one answer: the program in it, run on the problem's tests.

    Returns {score, fail, detail, kind, n_tests, n_run, n_passed, pass_cap, pass_all, cap, secs, near_miss}.
    fail is None when the score is 1 (or one of FAILURES); n_passed counts tests passed before the first failure
    (all passed tests with stop_on_fail False)."""
    cfg = dict(DEFAULTS)
    cfg.update({k: v for k, v in settings.items() if v is not None})
    t_start = time.time()
    out = {"score": 0.0, "fail": None, "detail": "", "kind": None, "n_tests": 0, "n_run": 0, "n_passed": 0,
           "pass_cap": False, "pass_all": False, "cap": 0, "secs": 0.0, "near_miss": None}
    try:
        tests = normalize_tests(ground_truth)
    except (ValueError, TypeError, KeyError) as e:
        out.update(fail="bad_tests", detail=str(e)[:200])
        return out
    kind = tests.get("kind", "stdio")
    out["kind"] = kind
    lang = cfg["language"]
    if lang not in LANGUAGES:
        out.update(fail="unsupported", detail=f"language {lang}")
        return out
    L = LANGUAGES[lang]
    if kind != "stdio" and not L.get("function"):
        out.update(fail="unsupported", detail=f"{kind} tests in {lang}")
        return out
    fn_name = tests.get("fn_name") or (tests.get("assert") or {}).get("entry_point")
    code, why = extract_code(answer, lang, fn_name if kind != "stdio" else None)
    if code is None:
        out.update(fail=why)
        return out
    if lang == "python":
        try:
            with warnings.catch_warnings():   # the answer's own SyntaxWarnings (e.g. "\d" in a plain string) are
                warnings.simplefilter("ignore")   # its business, not the job log's
                compile((IMPORT_HEADER + "\n" if kind == "function" else "") + code, "main.py", "exec")
        except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError) as e:
            out.update(fail="syntax_error", detail=f"{type(e).__name__}: {e}"[:200])
            return out
    lim = _limits(cfg, tests)
    if tests.get("memory_mb"):
        lim["memory_mb"] = max(int(lim["memory_mb"]), int(tests["memory_mb"]))
    items = tests.get("tests") or []
    if kind == "assert":
        items = [{"input": "", "output": None}]
    if not items:
        out.update(fail="bad_tests", detail="no tests")
        return out
    cap = min(int(cfg["cap"] or 0), len(items)) if kind != "assert" else 1
    out.update(n_tests=len(items), cap=cap or len(items))
    order = _order(items, cap)
    work = tempfile.mkdtemp(prefix="curate-code-", dir=os.environ.get("CODE_TMP") or None)
    if _run_as():
        os.chmod(work, 0o777)   # the program (another user) writes its outputs, compiled binaries, results here
    try:
        results = _run_kind(kind, code, tests, items, order, L, lim, work, cfg, t_start)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    passed_set = set()
    first_fail = None
    for pos, (i, ok, why, detail, near) in enumerate(results):
        if ok:
            passed_set.add(i)
        elif first_fail is None:
            first_fail = (pos, i, why, detail, near)
    out["n_run"] = len(results)
    out["n_passed"] = len(passed_set)
    cap_ids = set(order[:cap or len(items)])
    out["pass_cap"] = cap_ids <= passed_set
    out["pass_all"] = len(passed_set) == len(items)
    if first_fail is not None:
        _, _, why, detail, near = first_fail
        out.update(fail=why, detail=detail[:300], near_miss=near)
    elif len(results) < len(items):
        out.update(fail="timeout", detail="time budget for the whole run used up")
    use_cap = cfg["score_with"] == "cap"
    out["score"] = float(out["pass_cap"] if use_cap else out["pass_all"])
    if out["score"]:
        # passing with score_with: cap while failing a test beyond the cap: kept apart, the score is 1
        out["fail_beyond_cap"] = out["fail"]
        out.update(fail=None, detail="", near_miss=None)
    elif out["fail"] is None:
        out["fail"] = "wrong_answer"
    out["secs"] = round(time.time() - t_start, 3)
    return out


def _run_kind(kind, code, tests, items, order, L, lim, work, cfg, t_start) -> list[tuple]:
    """[(test index, passed, failure, detail, near_miss)] in run order; stops at the first failure if asked."""
    python = os.environ.get("CODE_PYTHON") or sys.executable
    run_cmd = [a.replace("{python}", python) for a in L["run"]]
    budget = float(cfg["total_time"])
    stop = bool(cfg["stop_on_fail"])
    res = []
    if kind == "stdio":
        with open(os.path.join(work, L["file"]), "w") as f:
            f.write(code)
        if L.get("compile"):
            c = _exec(list(L["compile"]), work, None, 60, dict(lim, memory_mb=max(4096, lim["memory_mb"])))
            if c["status"] != "ok":
                return [(order[0], False, "compile_error", c["stderr"][-300:], None)]
        for i in order:
            left = budget - (time.time() - t_start)
            if left <= 0:
                break
            inp = os.path.join(work, ".stdin")
            with open(inp, "w") as f:
                f.write(items[i]["input"] if isinstance(items[i]["input"], str) else str(items[i]["input"]))
            r = _exec(run_cmd, work, inp, min(lim["per_test"], left), lim)
            if r["status"] != "ok":
                res.append((i, False, r["status"], r["stderr"][-300:], None))
            elif _same_output(r["stdout"], items[i]["output"], float(cfg["float_tol"])):
                res.append((i, True, None, "", None))
            else:
                res.append((i, False, "wrong_answer", f"got {r['stdout'][:120]!r}, want {str(items[i]['output'])[:120]!r}",
                            _near_miss(r["stdout"], items[i]["output"])))
            if stop and not res[-1][1]:
                break
        return res
    if kind == "function":
        with open(os.path.join(work, "solution.py"), "w") as f:
            f.write(code)
        with open(os.path.join(work, "header.py"), "w") as f:
            f.write(IMPORT_HEADER)
        with open(os.path.join(work, "harness.py"), "w") as f:
            f.write(HARNESS)
        args = []
        for i in order:
            a = items[i]["input"]
            args.append(a if isinstance(a, list) else [a])
        with open(os.path.join(work, "args.json"), "w") as f:
            json.dump(args, f)
        timeout = min(budget - (time.time() - t_start), lim["per_test"] * len(order) + 5)
        r = _exec([python, "-I", "harness.py", str(lim["per_test"]), str(tests["fn_name"])], work, None,
                  max(timeout, 1), lim)
        lines = []
        rp = os.path.join(work, "results.jsonl")
        if os.path.exists(rp):
            with open(rp) as f:
                for line in f:
                    try:
                        lines.append(json.loads(line))
                    except ValueError:
                        break
        if lines and "load_error" in lines[0]:
            return [(order[0], False, "runtime_error", lines[0]["load_error"], None)]
        if lines and "no_function" in lines[0]:
            return [(order[0], False, "no_function", f"no function {lines[0]['no_function']}", None)]
        unwrap = tests.get("accept_unwrapped")
        if unwrap is None:   # rows converted before the key was set for every format: all values wrapped as [x]
            unwrap = wrapped_outputs(items)
        for pos, rec in enumerate(lines[:len(order)]):
            i = order[pos]
            if not rec.get("ok"):
                res.append((i, False, rec.get("why", "runtime_error"), rec.get("err", ""), None))
            elif _same_value(rec.get("r"), items[i]["output"], float(cfg["float_tol"]), unwrap):
                res.append((i, True, None, "", None))
            else:
                res.append((i, False, "wrong_answer",
                            f"got {json.dumps(rec.get('r'), default=str)[:120]}, want {json.dumps(items[i]['output'], default=str)[:120]}",
                            None))
            if stop and not res[-1][1]:
                return res
        if len(res) < len(order) and (not res or res[-1][1]):
            status = r["status"] if r["status"] != "ok" else "runtime_error"
            res.append((order[len(res)], False, status, r["stderr"][-300:], None))
        return res
    if kind == "assert":
        a = tests["assert"]
        entry = a["entry_point"]
        program = "\n".join([a.get("prelude") or "", code, "", a["test"], "", ASSERT_GUARD, f"check(__curate_guard({entry}))", ""])
        with open(os.path.join(work, "main.py"), "w") as f:
            f.write(program)
        timeout = min(budget - (time.time() - t_start), max(lim["per_test"] * 10, 10))
        r = _exec(run_cmd, work, None, max(timeout, 1), lim)
        if r["status"] == "ok":
            return [(0, True, None, "", None)]
        why = r["status"]
        if why == "runtime_error" and "AssertionError" in r["stderr"]:
            why = "wrong_answer"
        return [(0, False, why, r["stderr"][-300:], None)]
    return [(order[0], False, "bad_tests", f"unknown kind {kind}", None)]
