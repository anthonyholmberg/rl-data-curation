"""Group-size scaling: how the learning signal changes with the number of answers per problem G.

    plan-c   CPU   a random sample of the measured pool (status ok), spread over sources like the pool, each
                   problem topped up to N answers (scaling.answers, e.g. 32) -> plan_C<N>.parquet. The 4 or 12
                   answers of stages A and B are reused; stage C<N> samples the rest.
    measure  GPU   bash curate/submit_measure.sh <config> C<N>
    scaling  CPU   from the N answers per problem: for each G in scaling.group_sizes (G <= N)
                     pass@G     share of problems solved at least once in G answers
                     all wrong / mixed / all right   shares of groups of G
                   overall and per source, exact (not sampled) via the hypergeometric formulas of the pass@k
                   estimator: with c right of n, a group of G drawn from the n answers is all wrong with
                   probability C(n-c, G) / C(n, G) and all right with probability C(c, G) / C(n, G).
                   Next to it, what the pipeline's model predicts from the 4-12 answers of stages A/B (posterior
                   E[mixed@G]), for the same problems, the whole pool and the current selection: how far the
                   model can be trusted at large G, where everything hinges on telling "rare" from "never".
                   Measured on the selection: the sample's problems that are in train.parquet, from their
                   top-up answers only (the selection was made from their stage A/B answers, so counting those
                   again would flatter it), for every G up to the fewest top-up answers; next to it the model's
                   prediction for the same problems. Same for the sample's problems in the random baseline.
                   -> scaling_C<N>.json (in the selection's folder), printed tables, a section of report.md.

A larger G turns hard and easy problems into signal, so a random sample improves with G and curation's edge
shrinks. What stays wasted at any G are problems never or always solved: their share at G = N says how much
compute curation saves at large G.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from math import comb

from .common import read_parquet, write_json, write_parquet
from .config import seldir, workdir
from .estimate import load_answers, posterior
from .measure import all_stages, stage_dir


def _answers_per_problem(cfg: dict) -> dict[str, list[dict]]:
    """uid -> all answers measured so far (stages A, B, C...), in stage order."""
    out = defaultdict(list)
    for stage in all_stages(cfg):
        for uid, rec in load_answers(cfg, stage).items():
            out[uid] += rec["answers"]
    return out


def plan_c(cfg: dict, answers: int | None = None) -> list[dict]:
    sc = cfg["scaling"]
    target = int(answers or sc["answers"])
    wd = workdir(cfg)
    est_path = wd / "estimates.parquet"
    if not est_path.exists():
        raise SystemExit(f"no {est_path}: run `python -m curate estimate <config>` first")
    stage = f"C{target}"
    plan_path = wd / f"plan_{stage}.parquet"
    # the sample is drawn once (the first top-up); a later, larger top-up reuses it
    earlier = sorted(wd.glob("plan_C*.parquet"), key=lambda f: int(f.stem[6:]) if f.stem[6:].isdigit() else 0)
    have = _answers_per_problem(cfg)
    if earlier:
        uids = [(p["uid"], p["source"]) for p in read_parquet(earlier[0])]
        print(f"reusing the sample of {earlier[0].name} ({len(uids)} problems)")
    else:
        est = [e for e in read_parquet(est_path) if e["status"] == "ok" and e["n"]]
        by = defaultdict(list)
        for e in est:
            by[e["source"]].append(e["uid"])
        rng = random.Random(f"{cfg['seed']}-scaling")
        size = min(int(sc["sample_size"]), len(est))
        uids = []
        for src in sorted(by):   # like the pool: share of each source = its share of the measured problems
            k = round(size * len(by[src]) / len(est))
            uids += [(u, src) for u in rng.sample(by[src], min(k, len(by[src])))]
    plan = [{"uid": u, "source": s, "n": max(target - len(have.get(u, [])), 0)} for u, s in uids]
    write_parquet(plan, plan_path)
    need = sum(p["n"] for p in plan)
    print(f"stage {stage}: {len(plan)} problems topped up to {target} answers: {need} answers to sample")
    for src in sorted({p["source"] for p in plan}):
        print(f"  {src:<12} {sum(p['source'] == src for p in plan):>5}")
    tp = stage_dir(cfg, "A") / "throughput.jsonl"
    if tp.exists():
        recs = [json.loads(line) for line in open(tp) if line.strip()]
        rate = sum(r["answers"] for r in recs) / max(sum(r["total_s"] for r in recs), 1e-9)
        h = need / max(rate, 1e-9) / 3600
        print(f"  at stage A's {rate * 3600:.0f} answers/h per node: ~{h:.1f} node-hours ({h / 3:.1f} h on 3 nodes)")
    print(f"wrote {plan_path}; next: bash curate/submit_measure.sh {cfg['config_path']} {stage}")
    return plan


def group_shares(n: int, c: int, g: int) -> tuple[float, float, float]:
    """(all wrong, mixed, all right) for a group of g drawn without replacement from n answers, c right."""
    total = comb(n, g)
    wrong, right = comb(n - c, g) / total, comb(c, g) / total
    return wrong, max(0.0, 1 - wrong - right), right


def scaling(cfg: dict, answers: int | None = None) -> dict:
    sc = cfg["scaling"]
    target = int(answers or sc["answers"])
    wd = workdir(cfg)
    plan_path = wd / f"plan_C{target}.parquet"
    if not plan_path.exists():
        raise SystemExit(f"no {plan_path}: run `python -m curate plan-c <config> --answers {target}` and measure it")
    plan = read_parquet(plan_path)
    have = _answers_per_problem(cfg)
    sd = seldir(cfg)
    est_path = sd / "estimates.parquet" if (sd / "estimates.parquet").exists() else wd / "estimates.parquet"
    est = {e["uid"]: e for e in read_parquet(est_path)}
    gs = [g for g in sc["group_sizes"] if g <= target]
    lo, hi = cfg["stage_b"]["band"]

    complete = [p for p in plan if len(have.get(p["uid"], [])) >= target]
    missing = len(plan) - len(complete)
    if not complete:
        raise SystemExit(f"no problem of the sample has {target} answers yet (stage C{target} not measured?)")

    def empirical(problems):
        rows = {}
        for g in gs:
            w = m = r = 0.0
            for p in problems:
                ans = have[p["uid"]][:target]   # exactly `target` answers per problem: comparable across problems
                c = sum(a["score"] >= 1 for a in ans)
                gw, gm, gr = group_shares(target, c, g)
                w, m, r = w + gw, m + gm, r + gr
            k = len(problems)
            rows[g] = {"pass": 1 - w / k, "all_wrong": w / k, "mixed": m / k, "all_right": r / k}
        return rows

    def model(uids):
        """Posterior E[mixed@G] from stages A/B only: what the pipeline predicted before the top-up."""
        rows = {}
        for g in gs:
            vals = []
            for u in uids:
                e = est.get(u)
                if e and e["n"] and e.get("n_a"):
                    a, b = round(e["prior_a"], 3), round(e["prior_b"], 3)
                    right_ab, n_ab = e["right_a"] + e["right_b"], e["n_a"] + e["n_b"]
                    vals.append(posterior(a, b, right_ab, n_ab, lo, hi, g)[2])
            rows[g] = sum(vals) / len(vals) if vals else None
        return rows

    sources = sorted({p["source"] for p in complete})
    out = {
        "answers": target, "sample": len(plan), "complete": len(complete), "missing": missing,
        "group_sizes": gs,
        "overall": empirical(complete),
        "by_source": {s: empirical([p for p in complete if p["source"] == s]) for s in sources},
        "source_counts": {s: sum(p["source"] == s for p in complete) for s in sources},
        "never_solved": sum(all(a["score"] < 1 for a in have[p["uid"]][:target]) for p in complete) / len(complete),
        "always_solved": sum(all(a["score"] >= 1 for a in have[p["uid"]][:target]) for p in complete) / len(complete),
        "model_sample": model([p["uid"] for p in complete]),
        "model_pool": model([u for u, e in est.items() if e["status"] == "ok"]),
    }
    def fresh(problems, skip_measured=True):
        """Measured (all wrong, mixed, all right) per G from each problem's top-up answers only (skip_measured)
        or from all `target` answers; G up to the fewest answers used."""
        used = []
        for p in problems:
            e = est.get(p["uid"]) or {}
            k = (e.get("n_a", 0) + e.get("n_b", 0)) if skip_measured else 0
            ans = have[p["uid"]][k:target]
            if ans:
                used.append(ans)
        if not used:
            return {}, 0, 0
        m = min(len(a) for a in used)
        rows = {}
        for g in gs:
            if g > m:
                continue
            w = mx = r = 0.0
            for ans in used:
                n, c = len(ans), sum(a["score"] >= 1 for a in ans)
                gw, gm, gr = group_shares(n, c, g)
                w, mx, r = w + gw, mx + gm, r + gr
            rows[g] = {"all_wrong": w / len(used), "mixed": mx / len(used), "all_right": r / len(used)}
        return rows, len(used), m

    sel_dir = seldir(cfg)
    train = sel_dir / "train.parquet"
    if train.exists():
        train_uids = {r["extra_info"]["uid"] for r in read_parquet(train)}
        out["model_selection"] = model(sorted(train_uids))
        in_sel = [p for p in complete if p["uid"] in train_uids]
        rows, k, m = fresh(in_sel)
        out["measured_selection"] = {"problems": k, "answers_used": m, "groups": rows,
                                     "model": model([p["uid"] for p in in_sel])}
    base = sel_dir / "random_baseline.parquet"
    if base.exists():
        base_uids = {r["extra_info"]["uid"] for r in read_parquet(base)}
        in_base = [p for p in complete if p["uid"] in base_uids]
        rows, k, m = fresh(in_base, skip_measured=False)
        out["measured_random_baseline"] = {"problems": k, "answers_used": m, "groups": rows,
                                           "model": model([p["uid"] for p in in_base])}
    out["never_solved_by_source"] = {
        s: sum(all(a["score"] < 1 for a in have[p["uid"]][:target]) for p in complete if p["source"] == s)
        / out["source_counts"][s] for s in sources}
    path = sel_dir / f"scaling_C{target}.json"
    write_json(out, path)
    _print(out)
    print(f"\nwrote {path}")
    return out


def table_lines(out: dict) -> list[str]:
    """Markdown tables (shared by the printout and report.md)."""
    f = lambda x: "-" if x is None else f"{100 * x:.0f}%"
    gs, n = out["group_sizes"], out["answers"]
    incomplete = f"; {out['missing']} still incomplete" if out["missing"] else ""
    L = [f"Sample: {out['complete']} problems of the measured pool (spread over sources like the pool), {n} answers "
         f"each{incomplete}. "
         f"Never solved in {n} answers: **{f(out['never_solved'])}**, always solved: **{f(out['always_solved'])}** "
         "(wasted at any group size up to that).", "",
         "| G | solved at least once (pass@G) | groups all wrong | mixed | all right | model: mixed (sample) | "
         "model: mixed (whole pool) | model: mixed (selection) |",
         "|---|---|---|---|---|---|---|---|"]
    for g in gs:
        e = out["overall"][g] if g in out["overall"] else out["overall"][str(g)]
        get = lambda k: (out.get(k) or {}).get(g, (out.get(k) or {}).get(str(g)))
        L.append(f"| {g} | {f(e['pass'])} | {f(e['all_wrong'])} | **{f(e['mixed'])}** | {f(e['all_right'])} | "
                 f"{f(get('model_sample'))} | {f(get('model_pool'))} | {f(get('model_selection'))} |")
    for key, title, how in (("measured_selection", "the selection (train.parquet)",
                             "from their top-up answers only, not the stage A/B answers the selection was made from"),
                            ("measured_random_baseline", "the random baseline", "from all their answers")):
        ms = out.get(key)
        if not ms or not ms.get("problems"):
            continue
        L += ["", f"Measured on {title}: the {ms['problems']} problems of the sample that are in it, {how} "
              f"({ms['answers_used']} or more each).", "",
              "| G | groups all wrong | mixed | all right | model: mixed (same problems) |", "|---|---|---|---|---|"]
        for g in gs:
            e = ms["groups"].get(g, ms["groups"].get(str(g)))
            if e is None:
                continue
            mo = ms["model"].get(g, ms["model"].get(str(g)))
            L.append(f"| {g} | {f(e['all_wrong'])} | **{f(e['mixed'])}** | {f(e['all_right'])} | {f(mo)} |")
    L += ["", "Mixed groups by source (measured on the sample):", "",
          "| source | problems | never solved | " + " | ".join(f"G={g}" for g in gs) + " |",
          "|---|---|---|" + "---|" * len(gs)]
    for s, rows in out["by_source"].items():
        cells = [f(rows[g]["mixed"] if g in rows else rows[str(g)]["mixed"]) for g in gs]
        L.append(f"| {s} | {out['source_counts'][s]} | {f(out['never_solved_by_source'][s])} | " + " | ".join(cells) + " |")
    return L


def _print(out: dict) -> None:
    print("\n".join(table_lines(out)))
