"""Stage `pool` (CPU): candidate problems from every source -> pool.parquet, ready for measuring.

Steps, in order (counts of each go to pool_stats.json and the report):
  1. load each source (sources.py), apply its filters and load_cap
  2. drop problems that are too short or long or refer to a figure; classify reference answers and keep
     the allowed types (answers.py)
  3. exact and near duplicates across all sources; earlier sources in the config win (dedup.py)
  4. contamination with the evaluation sets (dedup.py)
  5. per source, a sample of max_problems spread over difficulty bins (sources.stratified_sample)
  6. the reward audit on every sampled reference: boxed reference must score 1, wrong answers 0 (answers.py)
Run inside the image (CPU, downloads from Hugging Face the first time; gated sets need ~/.hf_token):
    cluster/in_container.sh python -m curate pool curate/configs/<config>.yaml
"""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from . import answers as A
from .common import read_parquet, row, uid_of, write_json, write_jsonl_gz, write_parquet
from .config import source_cache, workdir
from .dedup import Decontaminator, dedup
from .sources import get, load_source, stratified_sample



def load_evalset(spec: dict, cache_dir) -> list[str]:
    """Problem texts of one evaluation set; cached in <source_cache>/eval-<name>.parquet."""
    cache = cache_dir / f"eval-{spec['name']}.parquet"
    if cache.exists():
        return [r["problem"] for r in read_parquet(cache)]
    import datasets

    kind = spec.get("kind", "hf")
    if kind == "hf":
        ds = datasets.load_dataset(spec["path"], spec.get("config"), split=spec.get("split", "test"))
    else:
        ds = datasets.load_dataset(kind, data_files=spec["path"], split=spec.get("split", "train"))
    fields = spec.get("fields") or ["problem", "question", "Problem", "Question"]
    top = [f for f in fields if f.split(".")[0] in ds.column_names]
    if not top:
        raise ValueError(f"none of the fields {fields} in {spec['path']} (columns {ds.column_names})")
    problems = [str(get(r, top[0])) for r in ds.to_list() if get(r, top[0])]
    write_parquet([{"problem": p} for p in problems], cache)
    return problems


def build(cfg: dict) -> dict:
    wd = workdir(cfg)
    cache_dir = source_cache(cfg)
    wd.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    stats = {"sources": {}, "evalsets": {}, "answer_types": {}, "dropped_examples": []}
    examples = defaultdict(list)   # (source, reason) -> a few examples for the report

    def note(source, reason, c, detail=""):
        if len(examples[(source, reason)]) < 5:
            examples[(source, reason)].append({"source": source, "reason": reason, "problem": c["problem"][:300],
                                               "answer": c["answer"], "detail": detail})

    # 1-2: load, problem filters, answer types
    pcfg, acfg = cfg["problems"], cfg["answers"]
    allowed = set(acfg["allowed_types"])
    cands = []
    for spec in cfg["sources"]:
        if not spec.get("enabled", True):
            continue
        print(f"source {spec['name']}: loading ({spec.get('path')})", flush=True)
        rows, counts = load_source(spec, seed, cache_dir)
        types = Counter()
        kept = []
        for c in rows:
            low = c["problem"].lower()
            if not pcfg["min_chars"] <= len(c["problem"]) <= pcfg["max_chars"]:
                counts["bad_length"] = counts.get("bad_length", 0) + 1
                note(spec["name"], "bad_length", c)
                continue
            if any(p.lower() in low for p in pcfg["figure_patterns"]):
                counts["needs_figure"] = counts.get("needs_figure", 0) + 1
                note(spec["name"], "needs_figure", c)
                continue
            c["answer_type"] = A.answer_type(c["answer"], acfg["max_chars"])
            types[c["answer_type"]] += 1
            if c["answer_type"] not in allowed:
                counts["answer_type_out"] = counts.get("answer_type_out", 0) + 1
                note(spec["name"], f"answer_type:{c['answer_type']}", c)
                continue
            kept.append(c)
        counts["candidates"] = len(kept)
        stats["sources"][spec["name"]] = counts
        stats["answer_types"][spec["name"]] = dict(types)
        cands += kept
        print(f"  {counts}", flush=True)

    # 3: duplicates
    print(f"dedup over {len(cands)} candidates", flush=True)
    cands, dropped = dedup(cands, cfg)
    for name, d in dropped.items():
        stats["sources"][name]["dup_exact"] = d["exact"]
        stats["sources"][name]["dup_near"] = d["near"]

    # 4: contamination
    eval_problems = []
    for spec in cfg["decontaminate"]["evalsets"]:
        try:
            probs = load_evalset(spec, cache_dir)
            stats["evalsets"][spec["name"]] = {"problems": len(probs)}
            eval_problems += probs
        except Exception as e:
            stats["evalsets"][spec["name"]] = {"error": f"{type(e).__name__}: {e}"[:300]}
            print(f"WARNING: evaluation set {spec['name']} not loaded, problems are NOT checked against it: {e}")
    if eval_problems:
        deco = Decontaminator(eval_problems, cfg)
        clean = []
        for c in cands:
            why = deco.reason(c["_norm"], c["_sig"])
            if why:
                key = f"contaminated_{why}"
                stats["sources"][c["source"]][key] = stats["sources"][c["source"]].get(key, 0) + 1
                note(c["source"], key, c)
            else:
                clean.append(c)
        cands = clean
    for c in cands:
        c.pop("_sig", None)

    # 5: sample per source, spread over difficulty
    by_source = defaultdict(list)
    for c in cands:
        by_source[c["source"]].append(c)
    sampled = []
    for spec in cfg["sources"]:
        if not spec.get("enabled", True):
            continue
        pool = by_source.get(spec["name"], [])
        stats["sources"][spec["name"]]["clean"] = len(pool)
        pick = stratified_sample(pool, int(spec.get("max_problems", 0) or 0), int(spec.get("strata", 1)),
                                 f"{seed}-{spec['name']}")
        stats["sources"][spec["name"]]["sampled"] = len(pick)
        sampled += pick

    # 6: reward audit of the references. Threads, not processes: verl's math-verify wrapper
    # runs math-verify in its own worker processes, which worker processes of ours could not start
    # ("daemonic processes are not allowed to have children"). The parse check runs in the main thread,
    # because math-verify's own timeout uses signals, which work only there.
    from .common import load_reward

    from .common import check_reward

    reward = load_reward()
    check_reward(reward)
    print(f"reward audit of {len(sampled)} references ({acfg['audit_workers']} threads)", flush=True)
    with ThreadPoolExecutor(acfg["audit_workers"]) as ex:
        results = list(ex.map(lambda c: A.audit_reference(reward, c["source"], c["answer"], {"verifier": c["verifier"]},
                                                          c["answer_type"]), sampled))
    results = [(st, d) if st != "ok" or c["verifier"] not in ("math", "gsm8k") or A.parses(c["answer"]) is not False
               else ("unparseable", "math-verify can't parse it; only an exact copy would score")
               for c, (st, d) in zip(sampled, results)]
    final = []
    for c, (status, detail) in zip(sampled, results):
        if status == "ok":
            final.append(c)
        else:
            key = f"reward_{status}"
            stats["sources"][c["source"]][key] = stats["sources"][c["source"]].get(key, 0) + 1
            note(c["source"], key, c, detail)
    rows = []
    random.Random(seed).shuffle(final)
    for i, c in enumerate(final):
        meta = dict(c["meta"], answer_type=c["answer_type"], difficulty=c["difficulty"])
        rows.append(row(cfg, data_source=c["source"], problem=c["problem"], answer=c["answer"],
                        verifier=c["verifier"], split="pool", index=i, uid=uid_of(c["source"], c["problem"]),
                        meta=meta))
    for name in stats["sources"]:
        stats["sources"][name]["pool"] = sum(r["data_source"] == name for r in rows)
    if len({r["extra_info"]["uid"] for r in rows}) != len(rows):
        raise SystemExit("duplicate uids in the pool (should not happen after dedup)")
    write_parquet(rows, wd / "pool.parquet")
    write_jsonl_gz([e for ex in examples.values() for e in ex], wd / "pool_dropped_examples.jsonl.gz")
    stats["pool_size"] = len(rows)
    write_json(stats, wd / "pool_stats.json")
    print(f"\n{'source':<16} {'loaded':>8} {'candid.':>8} {'clean':>8} {'sampled':>8} {'pool':>8}")
    for name, s in stats["sources"].items():
        print(f"{name:<16} {s.get('loaded', 0):>8} {s.get('candidates', 0):>8} {s.get('clean', 0):>8} "
              f"{s.get('sampled', 0):>8} {s.get('pool', 0):>8}")
    print(f"\nwrote {wd / 'pool.parquet'} ({len(rows)} problems) and pool_stats.json")
    return stats
