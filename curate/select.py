"""Stage `select` (CPU): the training set, a held-out set and a random baseline, from estimates.parquet.

Eligible: audit status ok, posterior mean pass rate within select.band, signal >= select.min_signal; with
select.require_mixed, also at least one right and one wrong answer measured (stage B skips problems with every
stage A answer right, so without it such a problem can be chosen on 4 answers and the source's prior alone).
  1. held-out: select.heldout_size eligible problems, spread over sources -> heldout.parquet (in-distribution
     test set for comparison runs; never trained on)
  2. training set: select.target_size problems, filled per pass-rate bin (bin_edges / bin_shares), no source
     above max_source_share; within a bin the best-measured first (highest p_band) -> train.parquet
  1b. neutral held-out (select.heldout_pool_size, optional): problems drawn at random from every measured
     problem the audit kept -> heldout_pool.parquet. The held-out set of 1. resembles the selection, so it
     favours the curated run; this one doesn't favour either run.
  3. random baseline: as many problems drawn at random from the whole pool (minus held-out, minus problems the
     audit rejected) -> random_baseline.parquet. Training on it vs train.parquet shows what the measuring buys.
With select.variant, everything goes to <workdir>/selections/<variant>/ (config.seldir).
Every file has the verl schema of pool.parquet; extra_info.meta also carries the measured counts.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from .common import read_parquet, write_json, write_parquet
from .config import pooldir, seldir


def _with_meta(r: dict, st: dict, split: str) -> dict:
    r = json.loads(json.dumps(r))
    meta = json.loads(r["extra_info"]["meta"])
    meta.update({k: st.get(k) for k in ("right", "n", "mean", "signal", "p_band", "mean_tokens")})
    if st.get("signal_raw") is not None:   # multiple choice: the uncorrected values (training sees raw groups)
        meta.update(mean_raw=st["mean_raw"], signal_raw=st["signal_raw"])
    r["extra_info"]["meta"] = json.dumps(meta, ensure_ascii=False, default=str)
    r["extra_info"]["split"] = split
    return r


def select(cfg: dict) -> dict:
    wd = seldir(cfg)
    est_path = wd / "estimates.parquet"
    if not est_path.exists():
        raise SystemExit(f"no {est_path}: run `bin/curate estimate {cfg['config_path']}` first")
    est = {st["uid"]: st for st in read_parquet(est_path)}
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(pooldir(cfg) / "pool.parquet")}
    sc = cfg["select"]
    lo, hi = sc["band"]
    rng = random.Random(cfg["seed"])
    eligible = [st for st in est.values() if st["status"] == "ok" and st["mean"] is not None
                and lo <= st["mean"] <= hi and st["signal"] >= sc["min_signal"]]
    unverified = [st for st in eligible if st["right"] in (0, st["n"])]
    if sc.get("require_mixed"):
        eligible = [st for st in eligible if 0 < st["right"] < st["n"]]
    rng.shuffle(eligible)

    # 1. held-out, round robin over sources
    by_src = defaultdict(list)
    for st in eligible:
        by_src[st["source"]].append(st)
    heldout = []
    while len(heldout) < sc["heldout_size"] and any(by_src.values()):
        for s in sorted(by_src):
            if by_src[s] and len(heldout) < sc["heldout_size"]:
                heldout.append(by_src[s].pop())
    held = {st["uid"] for st in heldout}

    # 1b. neutral held-out: drawn from every measured problem the audit kept, like the random baseline
    heldout_pool = []
    if sc.get("heldout_pool_size"):
        ok = [u for u, st in est.items() if st["status"] == "ok" and st["mean"] is not None and u not in held]
        ok.sort()
        heldout_pool = random.Random(f"{cfg['seed']}-heldout-pool").sample(ok, min(int(sc["heldout_pool_size"]), len(ok)))
        held |= set(heldout_pool)

    # 1c. near copies of held-out problems (another dataset's version of the same problem) stay out of training
    # and the random baseline, so held-out scores aren't helped by training on a twin
    blocked = set()
    if sc.get("exclude_near_copies"):
        from .common import instructions
        from .near_dups import near_pairs, partners, statement_of, tokens

        instrs = instructions(cfg)
        docs = {u: tokens(statement_of(r["prompt"][0]["content"], instrs)) for u, r in pool.items()}
        part = partners(near_pairs(docs))
        blocked = {v for u in held for v in part.get(u, ())} - held
        print(f"near copies of held-out problems kept out of training and the random baseline: {len(blocked)}",
              flush=True)

    # 2. training set per bin
    edges, shares = sc["bin_edges"], sc["bin_shares"]
    if len(shares) != len(edges) - 1 or abs(sum(shares) - 1) > 1e-6:
        raise SystemExit("select.bin_shares needs one share per bin (len(bin_edges) - 1), summing to 1")

    def bin_of(m):
        for i in range(len(edges) - 1):
            if edges[i] <= m < edges[i + 1] or (i == len(edges) - 2 and m == edges[-1]):
                return i
        return None

    bins = defaultdict(list)
    for st in eligible:
        if st["uid"] not in held and st["uid"] not in blocked:
            bins[bin_of(st["mean"])].append(st)
    for b in bins.values():
        b.sort(key=lambda st: -st["p_band"])
    target = sc["target_size"]
    cap = int(sc["max_source_share"] * target) if sc["max_source_share"] < 1 else target
    per_src = Counter()
    chosen = []
    quotas = {i: round(shares[i] * target) for i in range(len(shares))}

    def fill(i, want):
        got = 0
        rest = []
        for st in bins[i]:
            if got < want and per_src[st["source"]] < cap:
                chosen.append(st)
                per_src[st["source"]] += 1
                got += 1
            else:
                rest.append(st)
        bins[i] = rest
        return got

    short = sum(want - fill(i, want) for i, want in quotas.items())
    for i in sorted(bins, key=lambda i: -len(bins[i])):   # bins with too few problems: others fill in
        if short <= 0:
            break
        short -= fill(i, short)
    if len(chosen) < target:
        print(f"WARNING: only {len(chosen)} eligible problems for a target of {target} (source caps and bins "
              f"included); relax select.* or measure more problems")

    # 3. random baseline of the same size
    rejected = {u for u, st in est.items() if st["status"] != "ok"}
    base_pool = [u for u in pool if u not in held and u not in rejected and u not in blocked]
    baseline = rng.sample(base_pool, min(len(chosen), len(base_pool)))

    write_parquet([_with_meta(pool[st["uid"]], st, "train") for st in chosen], wd / "train.parquet")
    write_parquet([_with_meta(pool[st["uid"]], st, "heldout") for st in heldout], wd / "heldout.parquet")
    hp = wd / "heldout_pool.parquet"
    if heldout_pool:
        write_parquet([_with_meta(pool[u], est[u], "heldout_pool") for u in heldout_pool], hp)
    elif hp.exists():
        hp.unlink()
    write_parquet([_with_meta(pool[u], est.get(u, {}), "random_baseline") for u in baseline],
                  wd / "random_baseline.parquet")
    g = cfg["target"]["group_size"]

    def expected_mixed(uids):
        vals = [est[u]["signal"] for u in uids if u in est and est[u]["mean"] is not None]
        return sum(vals) / len(vals) if vals else None

    stats = {
        "eligible": len(eligible), "train": len(chosen), "heldout": len(heldout),
        "heldout_pool": len(heldout_pool), "random_baseline": len(baseline), "near_copies_excluded": len(blocked),
        "variant": cfg["select"].get("variant") or "", "band": list(sc["band"]), "min_signal": sc["min_signal"],
        "train_by_source": dict(Counter(st["source"] for st in chosen)),
        "train_by_bin": {f"{edges[i]:.2f}-{edges[i + 1]:.2f}": sum(bin_of(st["mean"]) == i for st in chosen)
                         for i in range(len(edges) - 1)},
        "expected_mixed": {"train": expected_mixed([st["uid"] for st in chosen]),
                           "random_baseline": expected_mixed(baseline),
                           "heldout_pool": expected_mixed(heldout_pool),
                           "measured_pool": expected_mixed(list(est))},
        "group_size": g, "require_mixed": bool(sc.get("require_mixed")),
        "unverified_eligible": len(unverified),
        "train_by_evidence": dict(Counter(
            f"{st['n']} answers, " + ("all wrong" if st["right"] == 0 else "all right" if st["right"] == st["n"] else "mixed")
            for st in chosen)),
        "mean_tokens_train": (sum(st["mean_tokens"] for st in chosen) / len(chosen)) if chosen else None,
    }
    write_json(stats, wd / "selection_stats.json")
    print(json.dumps(stats, indent=1))
    print(f"wrote train.parquet, heldout.parquet, random_baseline.parquet, selection_stats.json in {wd}")
    return stats
