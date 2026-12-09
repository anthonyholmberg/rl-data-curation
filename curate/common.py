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
        uid: str, meta: dict | None = None) -> dict:
    """One verl row. Every parquet file the pipeline writes has exactly these fields, because verl
    concatenates test (validation) files and needs identical columns (extra_info is a struct)."""
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": cfg["prompt"]["instruction"] + problem.strip()}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": answer},
        "extra_info": {"verifier": verifier, "split": split, "index": int(index), "uid": uid,
                       "source": data_source, "meta": json.dumps(meta or {}, ensure_ascii=False, default=str)},
    }


def problem_of(cfg: dict, r: dict) -> str:
    """The problem text of a row (the prompt without the instruction)."""
    content = r["prompt"][0]["content"]
    instr = cfg["prompt"]["instruction"]
    return content[len(instr):] if content.startswith(instr) else content


def read_parquet(path: str | Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def write_parquet(rows: list[dict], path: str | Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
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


def load_reward(path: str | Path | None = None):
    """compute_score from grpo/reward.py: the training reward, so pass rates are measured as training scores."""
    spec = importlib.util.spec_from_file_location("reward", Path(path or REPO / "grpo/reward.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_score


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


def bar(frac: float, width: int = 40) -> str:
    return "#" * round(width * frac)
