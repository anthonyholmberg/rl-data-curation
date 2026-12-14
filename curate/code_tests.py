"""Code problems: a dataset's test cases -> the runner's format (curate-tests-v1, grpo/code_runner.py), the test
filters and caps, the problem statement for decontamination, and the reference audit.

A code source in a campaign:

    - name: taco
      path: agentica-org/DeepCoder-Preview-Dataset
      config: taco
      split: train
      problem: problem                    # the statement
      answer_from: tests                  # the "answer" is the test set
      verifier: code
      tests:
        field: tests                      # dots for nested fields; JSON text is decoded on the way (info.tests)
        format: auto                      # auto | io_lists ({inputs, outputs, fn_name}: TACO, APPS, INTELLECT-3)
                                          #      | io_list ([{input, output, testtype|type, fn_name}]: LiveCodeBench,
                                          #        PrimeIntellect, Codeforces) | assert (check(candidate): LeetCode)
        fn_name_field: metadata.func_name # function tests whose name is elsewhere (DeepCoder's lcbv5)
        time_limit_field: null            # the dataset's limit per test, and its unit (s or ms)
        time_limit_unit: s
        memory_limit_field: null          # MB
        entry_point_field: entry_point    # assert format: what check() calls, e.g. Solution().twoSum
        prelude_field: prompt             # assert format: imports and helper classes (the leading code of the field)
        only: null                        # keep one kind (stdio | function | assert): a dataset listed twice,
                                          # once per kind, with a quota each
      starter: starter_code               # a field with starter code, shown under the statement
      gold: solutions                     # reference solutions (text, or a list; {code, language} entries too):
                                          #   the audit runs one, it must pass
      wrong: incorrect_submissions        # known-wrong solutions: they must fail
      interactive: null                   # a field that is set for interactive problems (dropped: no judge for them)
      checker: null                       # a field that is set when answers need a checker (dropped in v1)
      prompt: {instruction: "..."}        # this source's instruction (stdin/stdout and function problems differ)
      code: {...}                         # this source's overrides of the campaign's `code:` settings

Tests kept per problem: the first ones as given (usually the statement's examples), then the longest inputs, at most
code.max_tests, and at most code.max_test_bytes in total (the row carries them through training).
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

FORMAT = "curate-tests-v1"


def get_json(r, path: str | None):
    """A field by dotted path, decoding JSON text met on the way (and at the end)."""
    if not path:
        return None
    cur = r
    for part in path.split("."):
        cur = _decode(cur)
        if isinstance(cur, list):
            cur = cur[int(part)] if part.isdigit() and int(part) < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
        if cur is None:
            return None
    return _decode(cur)


def _decode(x):
    if isinstance(x, str) and x[:1] in "[{":
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def columns(spec: dict) -> list[str]:
    """Top-level fields a code source needs."""
    return sorted(set(required_columns(spec)) | set(optional_columns(spec)))


def required_columns(spec: dict) -> list[str]:
    t = spec.get("tests") or {}
    return sorted({p.split(".")[0] for p in (t.get("field"), t.get("entry_point_field")) if p})


def optional_columns(spec: dict) -> list[str]:
    """Fields a code source can do without (a note, not an error, if the dataset lacks them): the function name
    and limits may be inside the tests instead, and references only feed the audit."""
    t = spec.get("tests") or {}
    paths = [t.get("fn_name_field"), t.get("time_limit_field"), t.get("memory_limit_field"), t.get("prelude_field"),
             spec.get("starter"), spec.get("gold"), spec.get("wrong"), spec.get("interactive"), spec.get("checker")]
    return sorted({p.split(".")[0] for p in paths if p} - set(required_columns(spec)))


# ---- one problem's tests ----

def _function_args(x):
    """Arguments of a function test: a list as is (TACO), or LiveCodeBench's text, one JSON value per line."""
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        lines = [ln for ln in x.split("\n") if ln.strip()]
        try:
            return [json.loads(ln) for ln in lines]
        except ValueError:
            pass
        try:
            v = json.loads(x)
            return v if isinstance(v, list) else [v]
        except ValueError:
            return [x]
    return [x]


def _function_output(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _stdio_text(x) -> str:
    if isinstance(x, list):
        return "\n".join(str(v) for v in x) if len(x) != 1 else str(x[0])
    return "" if x is None else str(x)


def _code_prefix(text: str) -> str:
    """The longest leading part of a text that parses as Python (LeetCodeDataset's prompt: imports and helper
    classes, then an instruction in words)."""
    lines = (text or "").split("\n")
    for end in range(len(lines), 0, -1):
        chunk = "\n".join(lines[:end])
        try:
            ast.parse(chunk)
            return chunk
        except SyntaxError:
            continue
    return ""


def convert(r: dict, spec: dict) -> tuple[dict | None, str | None]:
    """curate-tests-v1 for one dataset row, or (None, why it can't be used)."""
    t = spec.get("tests") or {}
    fmt = t.get("format", "auto")
    if spec.get("interactive") and get_json(r, spec["interactive"]):
        return None, "interactive"
    if spec.get("checker") and get_json(r, spec["checker"]):
        return None, "needs_checker"
    raw = get_json(r, t.get("field"))
    out = {"format": FORMAT}
    tl = get_json(r, t.get("time_limit_field")) if t.get("time_limit_field") else None
    try:
        if tl is not None:
            out["time_limit"] = float(tl) / (1000.0 if t.get("time_limit_unit", "s") == "ms" else 1.0)
        mem = get_json(r, t.get("memory_limit_field")) if t.get("memory_limit_field") else None
        if mem is not None:
            out["memory_mb"] = int(float(mem))
    except (TypeError, ValueError):
        pass
    if fmt == "assert":
        entry = get_json(r, t.get("entry_point_field"))
        if not isinstance(raw, str) or "def check" not in raw or not entry:
            return None, "unparseable_tests"
        out.update(kind="assert", tests=[])
        out["assert"] = {"test": raw, "entry_point": str(entry),
                         "prelude": _code_prefix(get_json(r, t.get("prelude_field")) or "") if t.get("prelude_field") else ""}
        return out, None
    if fmt == "auto":
        fmt = "io_lists" if isinstance(raw, dict) else "io_list" if isinstance(raw, list) else None
    fn = get_json(r, t.get("fn_name_field")) if t.get("fn_name_field") else None
    pairs = []
    if fmt == "io_lists" and isinstance(raw, dict):
        fn = fn or raw.get("fn_name")
        ins, outs = raw.get("inputs") or [], raw.get("outputs") or []
        pairs = list(zip(ins, outs))
        out["accept_unwrapped"] = bool(fn)   # TACO wraps a function's expected value in a list
    elif fmt == "io_list" and isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict) or "input" not in item or "output" not in item:
                return None, "unparseable_tests"
            kind = str(item.get("testtype") or item.get("type") or "").lower()
            fn = fn or item.get("fn_name") or ((item.get("metadata") or {}).get("func_name")
                                               if isinstance(item.get("metadata"), dict) else None)
            if kind in ("functional", "function_call") and not fn:
                return None, "unparseable_tests"
            pairs.append((item["input"], item["output"]))
    else:
        return None, "no_tests" if not raw else "unparseable_tests"
    if not pairs:
        return None, "no_tests"
    if fn:
        out.update(kind="function", fn_name=str(fn),
                   tests=[{"input": _function_args(i), "output": _function_output(o)} for i, o in pairs])
        if fmt == "io_list":   # PrimeIntellect wraps return values like TACO; LiveCodeBench doesn't
            out["accept_unwrapped"] = all(isinstance(t["output"], list) and len(t["output"]) == 1 for t in out["tests"])
    else:
        out.update(kind="stdio", tests=[{"input": _stdio_text(i), "output": _stdio_text(o)} for i, o in pairs])
    return out, None


def _size(x) -> int:
    return len(x) if isinstance(x, str) else len(json.dumps(x, default=str))


def trim(tests: dict, code: dict) -> tuple[dict | None, str | None]:
    """Apply the test filters and caps: (tests kept, None) or (None, why the problem is dropped)."""
    if tests["kind"] == "assert":
        if len(tests["assert"]["test"]) > int(code["max_test_bytes"]):
            return None, "tests_too_big"
        return tests, None
    items = tests["tests"]
    if len(items) < int(code["min_tests"]):
        return None, "too_few_tests"
    if code.get("drop_same_output") and len(items) >= 2 and \
            len({json.dumps(t["output"], sort_keys=True, default=str).strip() for t in items}) == 1:
        return None, "same_output"   # one constant answer passes every test
    keep_first = min(int(code.get("keep_first", 5)), len(items))
    order = list(range(keep_first)) + sorted(range(keep_first, len(items)), key=lambda i: (-_size(items[i]["input"]), i))
    order = order[:int(code["max_tests"])]
    kept = sorted(order)
    total = sum(_size(items[i]["input"]) + _size(items[i]["output"]) for i in kept)
    by_size = sorted(kept, key=lambda i: _size(items[i]["input"]) + _size(items[i]["output"]), reverse=True)
    while total > int(code["max_test_bytes"]) and by_size:
        i = by_size.pop(0)
        kept.remove(i)
        total -= _size(items[i]["input"]) + _size(items[i]["output"])
    if len(kept) < int(code["min_tests"]):
        return None, "tests_too_big"
    out = dict(tests)
    out["tests"] = [items[i] for i in kept]
    return out, None


def describe(tests: dict) -> dict:
    """For the report: kind, number of tests, size."""
    if tests["kind"] == "assert":
        return {"tests_kind": "assert", "n_tests": tests["assert"]["test"].count("assert "),
                "tests_bytes": len(tests["assert"]["test"])}
    return {"tests_kind": tests["kind"], "n_tests": len(tests["tests"]),
            "tests_bytes": sum(_size(t["input"]) + _size(t["output"]) for t in tests["tests"])}


def solutions(r: dict, field: str | None, language: str = "python") -> list[str]:
    """Reference programs from a field: text, a list of texts, or a list of {code|solution, language} entries
    (only the ones in `language`, when the entry says)."""
    v = get_json(r, field) if field else None
    if v is None:
        return []
    items = v if isinstance(v, list) else [v]
    out = []
    for it in items:
        if isinstance(it, dict):
            lang = str(it.get("language") or it.get("lang") or language).lower()
            if language not in lang and not (language == "python" and lang in ("py", "py3", "pypy3")):
                continue
            it = it.get("code") or it.get("solution")
        if isinstance(it, str) and it.strip():
            out.append(it)
    return out


# ---- decontamination: the statement without its input/output sections and examples ----

_SECTION = re.compile(r"^\s*(?:[-=*#]{2,}\s*)?(?:\*\*)?(input|output|inputs|outputs|input format|output format|"
                      r"examples?(?:\s*\d+)?|sample input(?:\s*\d+)?|sample output(?:\s*\d+)?|constraints|notes?|"
                      r"explanation|follow[- ]up)\s*:?\s*(?:\*\*)?(?:\s*[-=*]{2,})?\s*:?\s*$", re.I | re.M)


def statement_only(text: str) -> str:
    """The narrative part of a programming problem, cut at the first input/output/examples/constraints heading.
    Statements share long boilerplate there ("The first line contains a single integer t (1 <= t <= 10^4)...")
    that would make every problem look contaminated by a 13-word overlap."""
    m = _SECTION.search(text or "")
    if m and m.start() >= 100:
        return text[:m.start()]
    return text


# ---- reference audit ----

def trivial_programs(tests: dict) -> list[str]:
    """Programs that know nothing about the problem; tests that one of them passes are too weak."""
    if tests["kind"] == "stdio":
        common = Counter(str(t["output"]).strip() for t in tests["tests"]).most_common(1)[0][0]
        return ["pass", f"print({common!r})"]
    if tests["kind"] == "function":
        name = tests["fn_name"].split(".")[-1]
        common = Counter(json.dumps(t["output"], default=str) for t in tests["tests"]).most_common(1)[0][0]
        return [f"def {name}(*args, **kwargs):\n    return None",
                f"import json\ndef {name}(*args, **kwargs):\n    return json.loads({common!r})",
                f"class Solution:\n    def {name}(self, *args, **kwargs):\n        return None"]
    return ["class Solution:\n    pass"]


def fence(program: str, language: str = "python") -> str:
    return f"```{language}\n{program}\n```"


def audit(score_details, data_source: str, tests_json: str, kwargs: dict, gold: list[str], wrong: list[str],
          acfg: dict) -> tuple[str, str]:
    """("ok", gold_ok | gold_unusable | no_gold) or (status, detail): too_lenient (a trivial program passes), gold_fails / gold_timeout (the
    dataset's reference solution fails our tests: broken tests, or a time limit too tight for Python),
    wrong_passes (a known-wrong solution passes: tests too weak), harness_error (our runner failed)."""
    extra = {"verifier": "code", "verifier_kwargs": json.dumps(kwargs)}
    tests = json.loads(tests_json)
    gold_note = "gold_ok" if gold and acfg.get("gold", True) else "no_gold"
    lang = kwargs.get("language", "python")
    if acfg.get("trivial", True):
        for prog in trivial_programs(tests):
            d = score_details(data_source, fence(prog, lang), tests_json, extra)
            if (d.get("code") or {}).get("fail") == "harness_error":
                return "harness_error", d.get("code_detail", "")
            if d["score"] >= 1:
                return "too_lenient", f"passed by: {prog[:80]!r}"
    if acfg.get("gold", True) and gold:
        results = []
        for prog in gold[:int(acfg.get("max_gold", 1))]:
            d = score_details(data_source, fence(prog, lang), tests_json, extra)
            results.append(d)
            if d["score"] >= 1:
                break
        else:
            fail = (results[-1].get("code") or {}).get("fail")
            if fail in ("syntax_error", "no_code"):
                gold_note = "gold_unusable"   # the reference itself is unusable (e.g. Python 2): no verdict on the tests
            else:
                return ("gold_timeout" if fail == "timeout" else "gold_fails",
                        f"{fail}: {results[-1].get('code_detail', '')[:160]}")
    if acfg.get("wrong", True) and wrong:
        for prog in wrong[:int(acfg.get("max_wrong", 3))]:
            d = score_details(data_source, fence(prog, lang), tests_json, extra)
            if d["score"] >= 1:
                return "wrong_passes", "a known-wrong submission passes every test"
    return "ok", gold_note
