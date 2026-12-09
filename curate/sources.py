"""Source adapters: a dataset described in the config -> candidate problems {problem, answer, meta, difficulty}.

Most datasets need no code, only a config entry:

    - name: deepmath                      # unique; becomes data_source and the source of each row
      kind: hf                            # hf (datasets.load_dataset), json or parquet (data_files)
      path: zwhe99/DeepMath-103K          # hf: dataset id; json/parquet: file path(s) or URL(s)
      config: null                        # hf subset, optional
      split: train
      problem: question                   # field with the problem text (dots for nested fields: prompt.0.content)
      answer: final_answer                # field with the reference answer, or:
      answer_from: field                  #   field | boxed (last \\boxed{} of the `answer` field, e.g. a MATH
                                          #   solution) | gsm8k (number after "####")
      verifier: math                      # grpo/reward.py verifier (math, gsm8k)
      meta: [difficulty, topic]           # fields kept in extra_info.meta, for the report
      difficulty: {field: difficulty, kind: level}   # optional; kind level (higher = harder) or solve_rate
                                          # (share of some model's answers that were right; "k/n" or a
                                          # percentage also read). Used to spread the sample over difficulty.
      where: {topic: {not_in: [...]}}     # optional filters: value, {in: [...]}, {not_in: [...]}, {min:}, {max:}
      load_cap: 100000                    # random subset taken right after loading, keeps dedup fast (0 = all)
      max_problems: 6000                  # problems kept for measuring (after dedup and decontamination)
      strata: 5                           # spread over this many difficulty bins (needs `difficulty`)
      enabled: true

The first load keeps a copy of the needed columns in data/source/<name>.parquet, so later builds run offline
and on the same data (delete the file to download again).
"""
from __future__ import annotations

import random
import re
from pathlib import Path

from .common import read_parquet, write_parquet
from .config import REPO


def get(r: dict, path: str):
    cur = r
    for part in path.split("."):
        if cur is None:
            return None
        if isinstance(cur, list):
            cur = cur[int(part)] if part.isdigit() and int(part) < len(cur) else None
        elif isinstance(cur, dict):
            cur = cur.get(part)
        else:
            return None
    return cur


def _boxed(text: str | None) -> str | None:
    if not text:
        return None
    from .answers import last_boxed

    return last_boxed(text)


def _gsm8k(text: str | None) -> str | None:
    m = re.search(r"####\s*(-?[0-9.,]+)", text or "")
    return m.group(1).replace(",", "").rstrip(".") if m else None


def _number(v):
    """A difficulty value as a float: 0.4, "0.4", "3/8", 37 (percent) -> as given; None if unreadable."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(1)) / float(m.group(2)) if float(m.group(2)) else None
    try:
        return float(s.rstrip("%"))
    except ValueError:
        m = re.search(r"-?\d+(?:\.\d+)?", s)   # "Level 3" -> 3
        return float(m.group(0)) if m else None


def _keep(r: dict, where: dict) -> bool:
    for field, cond in (where or {}).items():
        v = get(r, field)
        if isinstance(cond, dict):
            if "in" in cond and v not in cond["in"]:
                return False
            if "not_in" in cond and v in cond["not_in"]:
                return False
            if "min" in cond and (v is None or _number(v) is None or _number(v) < cond["min"]):
                return False
            if "max" in cond and (v is None or _number(v) is None or _number(v) > cond["max"]):
                return False
        elif v != cond:
            return False
    return True


def _columns(spec: dict) -> list[str]:
    cols = {spec["problem"].split(".")[0], spec["answer"].split(".")[0]}
    cols |= {m.split(".")[0] for m in spec.get("meta", [])}
    cols |= {f.split(".")[0] for f in (spec.get("where") or {})}
    if spec.get("difficulty"):
        cols.add(spec["difficulty"]["field"].split(".")[0])
    return sorted(cols)


def _download(spec: dict) -> list[dict]:
    import datasets

    kind = spec.get("kind", "hf")
    if kind == "hf":
        ds = datasets.load_dataset(spec["path"], spec.get("config"), split=spec.get("split", "train"))
    elif kind in {"json", "parquet", "csv"}:
        ds = datasets.load_dataset(kind, data_files=spec["path"], split=spec.get("split", "train"))
    else:
        raise SystemExit(f"source {spec['name']}: unknown kind {kind!r} (hf, json, parquet, csv)")
    keep = [c for c in _columns(spec) if c in ds.column_names]
    missing = sorted(set(_columns(spec)) - set(ds.column_names))
    if missing:
        raise SystemExit(f"source {spec['name']}: fields {missing} not in {spec['path']} (columns: {ds.column_names})")
    return ds.select_columns(keep).to_list()


def raw_rows(spec: dict, cache_dir: Path | None = None) -> list[dict]:
    cache = Path(cache_dir or REPO / "data/source") / f"{spec['name']}.parquet"
    if cache.exists():
        return read_parquet(cache)
    rows = _download(spec)
    write_parquet(rows, cache)
    print(f"  {spec['name']}: downloaded {len(rows)} rows from {spec['path']}, copy in {cache}")
    return rows


def load_source(spec: dict, seed: int = 0, cache_dir: Path | None = None) -> tuple[list[dict], dict]:
    """Candidates of one source, and counts {loaded, filtered_out, no_answer, load_capped}."""
    rows = raw_rows(spec, cache_dir)
    counts = {"loaded": len(rows)}
    rows = [r for r in rows if _keep(r, spec.get("where"))]
    counts["filtered_out"] = counts["loaded"] - len(rows)
    cap = int(spec.get("load_cap", 100000) or 0)
    if cap and len(rows) > cap:
        rows = random.Random(f"{seed}-{spec['name']}").sample(rows, cap)
        counts["load_capped"] = cap
    how = spec.get("answer_from", "field")
    diff = spec.get("difficulty") or {}
    out, no_answer = [], 0
    for r in rows:
        problem = get(r, spec["problem"])
        raw_answer = get(r, spec["answer"])
        if isinstance(raw_answer, list):   # e.g. Skywork-style ["15625"]
            raw_answer = raw_answer[0] if len(raw_answer) == 1 else None
        answer = {"field": lambda x: None if x is None else str(x), "boxed": _boxed, "gsm8k": _gsm8k}[how](raw_answer)
        if answer is not None:
            from .answers import clean_reference

            answer = clean_reference(str(answer))
        if not problem or answer is None or not str(answer).strip():
            no_answer += 1
            continue
        out.append({"source": spec["name"], "problem": str(problem).strip(), "answer": str(answer).strip(),
                    "verifier": spec.get("verifier", "math"),
                    "meta": {m: get(r, m) for m in spec.get("meta", [])},
                    "difficulty_raw": _number(get(r, diff["field"])) if diff else None})
    counts["no_answer"] = no_answer
    if diff:   # normalize: 0 = easiest, 1 = hardest, whatever the source's scale
        vals = [c["difficulty_raw"] for c in out if c["difficulty_raw"] is not None]
        if vals:
            lo, hi = min(vals), max(vals)
            if diff.get("kind", "level") == "solve_rate":
                scale = 100.0 if hi > 1.0001 else 1.0
                for c in out:
                    v = c["difficulty_raw"]
                    c["difficulty"] = None if v is None else 1 - v / scale
            else:
                for c in out:
                    v = c["difficulty_raw"]
                    c["difficulty"] = None if v is None or hi == lo else (v - lo) / (hi - lo)
    for c in out:
        c.setdefault("difficulty", None)
    return out, counts


def stratified_sample(cands: list[dict], n: int, strata: int, seed) -> list[dict]:
    """n candidates spread evenly over `strata` difficulty bins (equal-width on 0..1); bins with too few
    candidates give their share to the others. Without difficulty values: a plain random sample."""
    rng = random.Random(seed)
    if n <= 0 or len(cands) <= n:
        return list(cands)
    with_d = [c for c in cands if c.get("difficulty") is not None]
    if strata <= 1 or len(with_d) < len(cands) * 0.9:
        return rng.sample(cands, n)
    bins = [[] for _ in range(strata)]
    for c in with_d:
        bins[min(int(c["difficulty"] * strata), strata - 1)].append(c)
    for b in bins:
        rng.shuffle(b)
    out, left = [], n
    open_bins = [b for b in bins if b]
    while left > 0 and open_bins:
        share = max(left // len(open_bins), 1)
        nxt = []
        for b in open_bins:
            take = b[:min(share, left)]
            del b[:len(take)]
            out += take
            left -= len(take)
            if b:
                nxt.append(b)
            if left <= 0:
                break
        open_bins = nxt
    return out
