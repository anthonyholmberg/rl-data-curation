"""Shared helpers: the verl row schema, text normalization, ids, file I/O, the reward function."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from .config import REPO


def norm_text(s: str) -> str:
    """Problem text reduced to lowercase words, for duplicate and contamination checks."""
    s = s.lower().replace("$", " ")
    s = re.sub(r"\\(?:left|right|displaystyle|text|mathrm|quad|qquad|[,;!: ])", " ", s)
    s = re.sub(r"[^\w]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def uid_of(source: str, problem: str) -> str:
    return hashlib.sha1(f"{source}\n{norm_text(problem)}".encode()).hexdigest()[:16]


def row(cfg: dict, *, data_source: str, problem: str, answer: str, verifier: str, split: str, index: int,
        uid: str, meta: dict | None = None, instruction: str | None = None, verifier_kwargs: dict | None = None) -> dict:
    """One verl row. Every parquet file the pipeline writes has exactly these fields, because verl
    concatenates test (validation) files and needs identical columns (extra_info is a struct).
    instruction: the source's own (code sources: language, input/output style), else the campaign's.
    verifier_kwargs: the reward's settings for this row (code: language, limits, cap), so training checks
    answers exactly as the measurement did."""
    instr = cfg["prompt"]["instruction"] if instruction is None else instruction
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": instr + problem.strip()}],
        "ability": {"code": "code", "science": "science", "mcqa": "science"}.get(verifier, "math"),
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"verifier": verifier, "split": split, "index": int(index), "uid": uid,
                       "source": data_source, "meta": json.dumps(meta or {}, ensure_ascii=False, default=str),
                       "verifier_kwargs": json.dumps(verifier_kwargs or {}, sort_keys=True)},
    }


def conform(r: dict) -> dict:
    """A row of an older pool (no verifier_kwargs) in the current schema, so files can be concatenated."""
    r["extra_info"].setdefault("verifier_kwargs", "{}")
    return r


def instructions(cfg: dict) -> list[str]:
    """Every instruction a row of this campaign may start with: the sources' own, then the campaign's."""
    out = []
    for s in cfg.get("sources", []):
        i = (s.get("prompt") or {}).get("instruction")
        out += list(i.values()) if isinstance(i, dict) else [i]
    out += list(((cfg.get("code") or {}).get("instructions") or {}).values())
    out += list(((cfg.get("science") or {}).get("instructions") or {}).values())
    return sorted({i for i in out if i}, key=len, reverse=True) + [cfg["prompt"]["instruction"]]


def instruction_for(cfg: dict, source: str, verifier: str, kind: str | None = None) -> str:
    """The instruction a row starts with: its source's prompt.instruction (a string, or {kind: text} for code),
    else for code problems the campaign's code.instructions for the kind of tests, for science problems
    science.instructions (open, or mc for multiple choice), else prompt.instruction."""
    spec = next((s for s in cfg.get("sources", []) if s.get("name") == source), {})
    own = (spec.get("prompt") or {}).get("instruction")
    if isinstance(own, str) and own:
        return own
    if verifier == "code":
        return (own or {}).get(kind) or cfg["code"]["instructions"][kind or "stdio"]
    if verifier in ("science", "mcqa"):
        key = "mc" if verifier == "mcqa" else "open"
        return (own or {}).get(key) or cfg["science"]["instructions"][key]
    return cfg["prompt"]["instruction"]


def problem_of(cfg: dict, r: dict) -> str:
    """The problem text of a row (the prompt without its instruction)."""
    content = r["prompt"][0]["content"]
    for instr in instructions(cfg):
        if instr and content.startswith(instr):
            return content[len(instr):]
    return content


def read_parquet(path: str | Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def write_parquet(rows: list[dict], path: str | Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    keys = list(dict.fromkeys(k for r in rows for k in r))   # every row's columns, not just the first row's
    if any(len(r) != len(keys) for r in rows):
        rows = [{k: r.get(k) for k in keys} for r in rows]
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    os.replace(tmp, path)


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    os.replace(tmp, path)


def write_jsonl_gz(records: Iterable[dict], path: str | Path) -> None:
    """Atomic: a job killed while writing leaves no half file (a .tmp that later runs ignore)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl_gz(path: str | Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


_REWARD_MODULE = None


def load_reward_module(path: str | Path | None = None):
    """grpo/reward.py as a module (loaded once): the training reward, so pass rates are measured as training scores."""
    global _REWARD_MODULE
    if _REWARD_MODULE is None or path:
        spec = importlib.util.spec_from_file_location("reward", Path(path or REPO / "grpo/reward.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if path:
            return module
        _REWARD_MODULE = module
    return _REWARD_MODULE


def load_reward(path: str | Path | None = None):
    """compute_score from grpo/reward.py."""
    return load_reward_module(path).compute_score


def load_scorer(path: str | Path | None = None):
    """score_details from grpo/reward.py ({"score", and for code the failure reason and tests passed}), or
    compute_score wrapped the same way for a reward file without it."""
    m = load_reward_module(path)
    if hasattr(m, "score_details"):
        return m.score_details
    return lambda ds, text, ref, extra: {"score": float(m.compute_score(ds, text, ref, extra))}


def check_reward(compute_score) -> None:
    """Stop early if math-verify doesn't work. The reward's exact-text fallback hides a broken math-verify (every
    reference still matches itself), so test something only math-verify can do: 0.5 equals \\frac{1}{2}. Called
    from a thread, as the pipeline scores (verl's wrapper must work from threads)."""
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(1) as ex:
        ok = ex.submit(compute_score, "check", "So the answer is \\boxed{0.5}.", "\\frac{1}{2}", {"verifier": "math"}).result()
    if ok < 1:
        raise SystemExit("math-verify is not working: \\boxed{0.5} scored 0 against \\frac{1}{2}. See the error printed "
                         "above (e.g. 'daemonic processes are not allowed to have children').")
    check_science_reward()
    check_code_reward()


def check_science_reward() -> None:
    """Stop early if the science or multiple-choice reward is broken here: right and wrong answers, a unit
    conversion, a letter (pure Python, so this only fails on a broken or old grpo/reward.py)."""
    from .config import MC_REGEX

    score = load_scorer()
    sci = {"verifier": "science", "verifier_kwargs": json.dumps({"rel_tol": 0.02})}
    mc = {"verifier": "mcqa", "verifier_kwargs": json.dumps({"output_regex": MC_REGEX, "options": 4})}
    cases = [(sci, "So \\boxed{3.2 \\text{ m/s}}.", "3.2 m/s", 1), (sci, "\\boxed{320\\,\\mathrm{cm/s}}", "3.2 m/s", 1),
             (sci, "\\boxed{4.0 m/s}", "3.2 m/s", 0), (sci, "\\boxed{3.2 s}", "3.2 m/s", 0),
             (sci, "\\boxed{8.4 \\times 10^{-2} M}", "8.4 x 10-2 M", 1),
             (mc, "The answer is \\boxed{C}.", "C", 1), (mc, "\\boxed{A}", "C", 0)]
    bad = []
    for extra, text, ref, want in cases:
        try:
            got = score("check", text, ref, extra)["score"]
        except Exception as e:   # an old reward.py without the science verifier
            got = f"{type(e).__name__}: {e}"
        if got != want:
            bad.append(f"{text!r} against {ref!r}: {got} (want {want})")
    if bad:
        raise SystemExit("the science / multiple-choice reward is not working here: " + "; ".join(bad))


def check_code_reward() -> None:
    """Stop early if code answers can't run here (interpreter, temporary folder, the user programs run as): one
    right and one wrong program. Otherwise every answer would score 0 as harness_error and the GPU time is lost."""
    import json

    gt = json.dumps({"format": "curate-tests-v1", "kind": "stdio", "tests": [{"input": "2 3\n", "output": "5\n"}]})
    extra = {"verifier": "code", "verifier_kwargs": "{}"}
    score = load_scorer()
    right = score("check", "```python\na, b = map(int, input().split())\nprint(a + b)\n```", gt, extra)
    wrong = score("check", "```python\nprint(6)\n```", gt, extra)
    if right["score"] < 1 or wrong["score"] != 0:
        raise SystemExit(f"the code reward is not working here: a right program scored {right['score']} "
                         f"({(right.get('code') or {}).get('fail')}: {right.get('code_detail', '')[:300]}), a wrong one "
                         f"{wrong['score']}. Check that the programs' user (CODE_UID, when running as root) can run "
                         "Python and write to CODE_TMP (grpo/code_runner.py).")
    sc = score("check", "```python\nfrom sortedcontainers import SortedList\nprint(len(SortedList([1])) + 4)\n```", gt, extra)
    if sc["score"] < 1:
        print("warning: the code runner's Python lacks sortedcontainers; LeetCode problems that import it (and answers "
              "that use SortedList) fail. Add it to the image (sites/gb10/docker/Dockerfile).", flush=True)


def bar(frac: float, width: int = 40) -> str:
    return "#" * round(width * frac)
