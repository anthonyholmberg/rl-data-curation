"""Stage `pool` (CPU): candidate problems from every source -> pool.parquet, ready for measuring.

Steps, in order (counts of each go to pool_stats.json and the report):
  1. load each source (sources.py), apply its filters and load_cap
  2. drop problems that are too short or long or refer to a figure; classify reference answers and keep
     the allowed types (answers.py)
  3. exact and near duplicates across all sources; earlier sources in the config win (dedup.py)
  4. contamination with the evaluation sets (dedup.py)
  5. per source, a sample of max_problems spread over difficulty bins (sources.stratified_sample)
  6. the reward audit on every sampled reference: boxed reference must score 1, wrong answers 0 (answers.py)
Run in the site's runtime (CPU; downloads from Hugging Face the first time unless `fetch` did; gated sets need
~/.hf_token):  bin/curate pool curate/configs/<config>.yaml
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from . import answers as A
from . import science
from .common import instruction_for, instructions, norm_text, read_parquet, row, uid_of, write_json, write_jsonl_gz, write_parquet
from .config import REPO, pooldir, source_cache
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
        ds = datasets.load_dataset(spec["path"], spec.get("config"), split=spec.get("split", "test"),
                                   revision=spec.get("revision"))
    else:
        ds = datasets.load_dataset(kind, data_files=spec["path"], split=spec.get("split", "train"))
    fields = spec.get("fields") or ["problem", "question", "Problem", "Question"]
    top = [f for f in fields if f.split(".")[0] in ds.column_names]
    if not top:
        raise ValueError(f"none of the fields {fields} in {spec['path']} (columns {ds.column_names})")
    ds = ds.select_columns([top[0].split(".")[0]])   # code sets carry large test columns; only the text is needed
    problems = [str(get(r, top[0])) for r in ds.to_list() if get(r, top[0])]
    write_parquet([{"problem": p} for p in problems], cache)
    return problems


def frozen_path(cfg: dict) -> Path | None:
    if not cfg.get("frozen_pool"):
        return None
    p = Path(cfg["frozen_pool"])
    return p if p.is_absolute() else REPO / p


def build(cfg: dict) -> dict:
    fp = frozen_path(cfg)
    if fp is not None:
        if fp.exists():
            return use_frozen(cfg, fp)
        print(f"frozen pool {fp} not found: building the pool from the sources; save it with `curate freeze` "
              f"so every later run (any model, any cluster) measures the same problems", flush=True)
        if not cfg["sources"]:
            raise SystemExit(f"no {fp} and no sources to build it from")
    wd = pooldir(cfg)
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
    from .sources import REWARD_KEYS, code_settings

    for spec in cfg["sources"]:
        if not spec.get("enabled", True):
            continue
        code = code_settings(cfg["code"], spec) if spec.get("verifier") == "code" else None
        if code is not None:
            spec = dict(spec, _code=code)
        sci = science.settings(cfg["science"], spec) if spec.get("verifier") in ("science", "mcqa") else None
        if sci is not None:
            spec = dict(spec, _science=sci)
            allowed_kinds = science.kinds_allowed(sci, spec)
        figures = [p.lower() for p in pcfg["figure_patterns"] + ((sci or {}).get("figure_patterns") or [])]
        print(f"source {spec['name']}: loading ({spec.get('path')})", flush=True)
        rows, counts = load_source(spec, seed, cache_dir)
        types = Counter()
        kept = []
        for c in rows:
            c["_instr"] = instruction_for(cfg, spec["name"], c["verifier"], c.get("_kind"))
            if code is not None:
                c["_kwargs"] = {k: code[k] for k in REWARD_KEYS if k in code}
                c["_audit"] = code.get("audit") or {}
            text = c.get("statement") or c["problem"]
            low = text.lower()
            max_chars = int(spec.get("max_chars") or (code or {}).get("max_chars") or pcfg["max_chars"])
            if not pcfg["min_chars"] <= len(text) <= max_chars:
                counts["bad_length"] = counts.get("bad_length", 0) + 1
                note(spec["name"], "bad_length", c)
                continue
            if any(p in low for p in figures):
                counts["needs_figure"] = counts.get("needs_figure", 0) + 1
                note(spec["name"], "needs_figure", c)
                continue
            if code is not None:   # code: the "answer" is the test set, checked by the audit below
                c["answer_type"] = "tests_" + c["meta"].get("tests_kind", "?")
                types[c["answer_type"]] += 1
                kept.append(c)
                continue
            if sci is not None:    # science: the kind of reference (curate/science.py); multiple choice: mc<k>
                c["answer_type"] = c.pop("_kind")
                types[c["answer_type"]] += 1
                if c["verifier"] == "science" and c["answer_type"] != "mc_open" and c["answer_type"] not in allowed_kinds:
                    counts["answer_type_out"] = counts.get("answer_type_out", 0) + 1
                    note(spec["name"], f"answer_type:{c['answer_type']}", c)
                    continue
                kept.append(c)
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
        stmt = bool(cfg["decontaminate"].get("statement_only"))
        if stmt:
            from .code_tests import statement_only

            eval_problems = [statement_only(p) for p in eval_problems]
        deco = Decontaminator(eval_problems, cfg)
        clean = []
        for c in cands:
            if stmt:
                why = deco.reason(norm_text(statement_only(c.get("statement") or c["problem"])))
            else:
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
    from .code_tests import audit as code_audit
    from .common import load_scorer

    scorer = load_scorer()

    def audit_one(c):
        if c["verifier"] == "code":
            return code_audit(scorer, c["source"], c["answer"], c["_kwargs"], c.get("_gold") or [], c.get("_wrong") or [],
                              c["_audit"])
        if c["verifier"] in ("science", "mcqa"):
            return science.audit(reward, c)
        return A.audit_reference(reward, c["source"], c["answer"], {"verifier": c["verifier"]}, c["answer_type"])

    print(f"reward audit of {len(sampled)} references ({acfg['audit_workers']} threads)", flush=True)
    with ThreadPoolExecutor(acfg["audit_workers"]) as ex:
        results = list(ex.map(audit_one, sampled))
    def via_math_verify(c):   # references math-verify decides: math, and science expressions
        return c["verifier"] in ("math", "gsm8k") or (c["verifier"] == "science" and c["answer_type"] == "expression")

    results = [(st, d) if st != "ok" or not via_math_verify(c) or A.parses(c["answer"]) is not False
               else ("unparseable", "math-verify can't parse it; only an exact copy would score")
               for c, (st, d) in zip(sampled, results)]
    final = []
    for c, (status, detail) in zip(sampled, results):
        if status == "ok":
            final.append(c)
            if c["verifier"] == "code" or detail.startswith("unit_"):   # code: problems a working reference
                key = f"audit_{detail}"                                      # vouches for; science: unit checks
                stats["sources"][c["source"]][key] = stats["sources"][c["source"]].get(key, 0) + 1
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
                        meta=meta, instruction=c.get("_instr"), verifier_kwargs=c.get("_kwargs")))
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


# ---- frozen pools: the same problems for every model and every cluster (smoke sets) ----

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def freeze(cfg: dict, out: str | None = None) -> Path:
    """Save the campaign's pool as a frozen pool: <out>.parquet plus <out>.json (sha256, sources with the dataset
    commits they were downloaded at, the instruction, the funnel). Default out: the campaign's frozen_pool."""
    src = pooldir(cfg) / "pool.parquet"
    if not src.exists():
        raise SystemExit(f"no {src}: run `pool` first")
    dest = Path(out) if out else frozen_path(cfg)
    if dest is None:
        raise SystemExit("where to? give --out smoke/sets/<name>.parquet or set frozen_pool in the campaign")
    dest = dest if dest.is_absolute() else REPO / dest
    if dest.suffix != ".parquet":
        dest = dest.with_suffix(".parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    from .sources import cached, identity

    sources = []
    for spec in cfg["sources"]:
        if not spec.get("enabled", True):
            continue
        meta = cached(spec, source_cache(cfg)).with_suffix(".json")
        served = json.loads(meta.read_text()).get("served_revision") if meta.exists() else None
        sources.append(dict(identity(spec), name=spec["name"], served_revision=served,
                            max_problems=spec.get("max_problems")))
    stats_path = pooldir(cfg) / "pool_stats.json"
    rows = read_parquet(dest)
    manifest = {"name": dest.stem, "created": time.strftime("%Y-%m-%d %H:%M"), "from_campaign": cfg["config_path"],
                "sha256": _sha256(dest), "problems": len(rows),
                "by_source": dict(Counter(r["data_source"] for r in rows)), "seed": cfg["seed"],
                "instruction": cfg["prompt"]["instruction"], "instructions": instructions(cfg), "sources": sources,
                "pool_stats": json.loads(stats_path.read_text()) if stats_path.exists() else None}
    dest.with_suffix(".json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"froze {len(rows)} problems into {dest} (+ {dest.with_suffix('.json').name}). Commit both, or publish them,"
          f" so other clusters and later models use exactly these problems.")
    unpinned = [s["name"] for s in sources if s.get("kind", "hf") == "hf" and not s.get("revision")]
    if unpinned:
        print(f"note: sources without a pinned revision: {', '.join(unpinned)} (the manifest records the commit each"
              " was downloaded at, served_revision; pin it in the campaign to rebuild the same pool from scratch)")
    return dest


def use_frozen(cfg: dict, fp: Path) -> dict:
    """The pool from a frozen file: checked against its manifest, prompts re-rendered if the campaign's
    instruction differs from the one the file was made with."""
    man_path = fp.with_suffix(".json")
    if not man_path.exists():
        raise SystemExit(f"{fp}: no manifest {man_path.name} (make frozen pools with `curate freeze`)")
    man = json.loads(man_path.read_text())
    if _sha256(fp) != man["sha256"]:
        raise SystemExit(f"{fp} does not match its manifest (sha256): the file changed since it was frozen")
    rows = read_parquet(fp)
    olds = sorted(set(man.get("instructions") or [man.get("instruction", "")]) | set(instructions(cfg)),
                  key=len, reverse=True)
    changed = 0
    for r in rows:
        ei = r["extra_info"]
        kind = json.loads(ei.get("meta") or "{}").get("tests_kind")
        new = instruction_for(cfg, r["data_source"], ei.get("verifier", "math"), kind)
        c = r["prompt"][0]["content"]
        if c.startswith(new):
            continue
        old = next((o for o in olds if o and c.startswith(o)), "")
        r["prompt"][0]["content"] = new + c[len(old):]
        changed += 1
    if changed:
        print(f"note: the campaign's instructions differ from the frozen pool's; {changed} prompts re-rendered", flush=True)
    wd = pooldir(cfg)
    write_parquet(rows, wd / "pool.parquet")
    stats = man.get("pool_stats") or {"sources": {}, "evalsets": {}, "answer_types": {}}
    stats = dict(stats, pool_size=len(rows), frozen={"file": str(fp), "name": man["name"], "sha256": man["sha256"],
                                                      "created": man["created"]})
    write_json(stats, wd / "pool_stats.json")
    print(f"pool: {len(rows)} problems from the frozen pool {man['name']} ({fp}, frozen {man['created']})")
    return stats
