"""Comparison runs: does training on the selection beat training on random problems from the same pool?

`test-sets` (CPU) writes the test sets every run of a comparison is scored on during training, all in one
schema (verl concatenates them): heldout.parquet from `select` (resembles the selection), heldout_pool.parquet
if the selection has one (a neutral held-out set from the whole pool), plus the sets in the config's
test_sets.sets (e.g. MATH-500 for transfer, GSM8K test as a regression check), test_sets.per_set problems each.
verl calls these its validation files and scores them before training and every test_freq steps.

`compare` (CPU) reads the runs' logs and prints, per run: learning signal per step (all wrong / mixed /
all right, from the saved rollouts), mean training reward, and the test scores per set at each test round.
For runs that train on a measured selection it also prints the measurement's prediction (expected share
of mixed groups), to see whether the measured pass rates hold up in training.
"""
from __future__ import annotations

import ast
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import conform, instruction_for, read_parquet, row, uid_of, write_parquet
from .config import REPO, seldir, source_cache
from .sources import load_source


def write_test_sets(cfg: dict, out: str | None = None, per_set: int | None = None) -> list[Path]:
    """out: folder for the files (default <selection folder>/test_sets); per_set overrides test_sets.per_set,
    e.g. larger sets for another cluster in their own folder, so the runs here keep theirs."""
    wd = seldir(cfg)
    out_dir = Path(out) if out else wd / "test_sets"
    if not out_dir.is_absolute():
        out_dir = REPO / out_dir
    held = wd / "heldout.parquet"
    if not held.exists():
        raise SystemExit(f"no {held}: run `bin/curate select {cfg['config_path']}` first")
    per = int(per_set or cfg["test_sets"]["per_set"])
    paths = []
    for name in ("heldout", "heldout_pool"):
        src = wd / f"{name}.parquet"
        if not src.exists():
            continue
        rows = [conform(r) for r in read_parquet(src)[:per]]   # older pools: same schema as the rest
        for r in rows:
            r["data_source"] = name
        paths.append(out_dir / f"{name}.parquet")
        write_parquet(rows, paths[-1])
    for spec in cfg["test_sets"]["sets"]:
        spec = dict(spec, load_cap=0)
        if spec.get("verifier") in ("science", "mcqa"):   # science sets: the campaign's reward settings and prompts
            from .science import kinds_allowed, settings

            spec["_science"] = settings(cfg["science"], spec)
        cands, _ = load_source(spec, cfg["seed"], source_cache(cfg))
        if spec.get("verifier") == "science":
            from .science import answer_kind

            allowed = kinds_allowed(spec["_science"], spec)
            cands = [c for c in cands if answer_kind(c["answer"]) in allowed]
        cands = random.Random(f"{cfg['seed']}-{spec['name']}").sample(cands, min(per, len(cands)))
        vrows = [row(cfg, data_source=spec["name"], problem=c["problem"], answer=c["answer"], verifier=c["verifier"],
                     split="validation", index=i, uid=uid_of(spec["name"], c["problem"]), meta={},
                     instruction=instruction_for(cfg, spec["name"], c["verifier"]) if c["verifier"] in ("science", "mcqa") else None,
                     verifier_kwargs=c.get("_kwargs"))
                 for i, c in enumerate(cands)]
        p = out_dir / f"{spec['name']}.parquet"
        write_parquet(vrows, p)
        paths.append(p)
    for p in paths:
        print(f"{p}: {len(read_parquet(p))} problems")
    print("VAL_FILES=[" + ",".join(str(p) for p in paths) + "]")
    return paths


_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PREFIX = re.compile(r"^\(([A-Za-z0-9_]+) pid=[^)]*\) ?")
_KEY = re.compile(r"val-core/(.+?)/(?:reward|acc)?/?mean@\d+")


def test_rounds(log: Path) -> dict[str, dict[str, float]]:
    """Test scores per round from verl's training.log (verl prints them as validation metrics)."""
    out = {}
    if not log.exists():
        return out
    lines = [_ANSI.sub("", l.rstrip("\n")) for l in log.open(errors="replace")]
    i = 0
    while i < len(lines):
        p = _PREFIX.match(lines[i])
        actor, body = (p.group(1), lines[i][p.end():]) if p else (None, lines[i])
        if "validation metrics:" in body:
            chunk = [body]
            while not re.search(r"""["']\)\s*$""", chunk[-1]) and i + 1 < len(lines):
                i += 1
                q = _PREFIX.match(lines[i])
                if q and q.group(1) == actor:
                    chunk.append(lines[i][q.end():])
            text = " ".join(chunk)
            try:
                text = ast.literal_eval(text) if text.lstrip().startswith("(") else text
            except (ValueError, SyntaxError):
                pass
            found = dict(re.findall(r"'(val-core/[^']+)': (?:np\.float64\()?([0-9.eE+-]+)", str(text)))
            scores = _scores(found)
            if scores:   # the final round repeats the last step; skip it when its format isn't recognized
                out["0" if "Initial" in str(text) else "end"] = scores
        elif (m := re.search(r"(?:^| )step:(\d+) - ", body)) and "val-core/" in body:
            found = dict(re.findall(r"(val-core/[^: ]+):(?:np\.float\d*\()?([0-9.eE+-]+)", body))
            out[m.group(1)] = _scores(found)
        i += 1
    return out


def _scores(found):
    res = {}
    for k, v in found.items():
        m = _KEY.fullmatch(k)
        if m:
            res[m.group(1).split("/")[0]] = float(v)
    return res


def signal_per_step(run: Path) -> list[tuple[int, Counter, float]]:
    out = []
    files = sorted(run.glob("rollouts/*.jsonl"), key=lambda f: int(f.stem) if f.stem.isdigit() else 0)
    for f in files:
        groups = defaultdict(list)
        for r in map(json.loads, open(f)):
            groups[r["input"]].append(float(r["score"]))
        c = Counter("all wrong" if max(s) <= 0 else "all right" if min(s) >= 1 else "mixed" for s in groups.values())
        scores = [x for s in groups.values() for x in s]
        out.append((int(f.stem) if f.stem.isdigit() else 0, c, sum(scores) / max(len(scores), 1)))
    return out


def compare(experiments: list[str], cfg: dict | None = None, logs_dir: Path | None = None) -> None:
    sel = None
    if cfg is not None and (seldir(cfg) / "selection_stats.json").exists():
        sel = json.loads((seldir(cfg) / "selection_stats.json").read_text())["expected_mixed"]
    for exp in experiments:
        run = (logs_dir or REPO / "logs") / exp
        print(f"=== {exp}")
        steps = signal_per_step(run)
        if not steps:
            print("  no rollouts yet")
        tot = Counter()
        for step, c, mean in steps:
            n = sum(c.values())
            tot.update(c)
            print(f"  step {step:>3}: all wrong {c['all wrong'] / n:4.0%} | mixed {c['mixed'] / n:4.0%} | "
                  f"all right {c['all right'] / n:4.0%} | mean reward {mean:.3f}")
        if steps:
            n = sum(tot.values())
            first = Counter()
            for _, c, _ in steps[:5]:
                first.update(c)
            nf = sum(first.values())
            line = f"  mixed groups: first 5 steps {first['mixed'] / nf:.0%}, all steps {tot['mixed'] / n:.0%}"
            if sel is not None:
                which = "random_baseline" if "random" in exp else "train"
                if sel.get(which) is not None:
                    line += f" (measurement predicted {sel[which]:.0%} at the start)"
            print(line)
        for step, sc in test_rounds(run / "training.log").items():
            print(f"  tests at step {step:>4}: " + "  ".join(f"{k} {v:.3f}" for k, v in sorted(sc.items())))
