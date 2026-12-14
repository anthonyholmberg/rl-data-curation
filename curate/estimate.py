"""Stages `estimate` and `plan-b` (CPU): per-problem pass rates, learning signal and answer audit.

A pass rate from 4 or 16 answers is noisy (0 right out of 4 happens for a third of the problems the model
solves 1 time in 10). So each problem's pass rate p gets a Beta posterior: the prior is fitted per source to
that source's stage A results (empirical Bayes, method of moments), then updated with the problem's own
right/total counts from all stages. From the posterior:
    mean        expected pass rate
    p_band      P(band[0] <= p <= band[1]): how likely the problem is learnable
    signal      E[1 - p^G - (1-p)^G]: expected chance that a group of G answers (G = target.group_size,
                rollout.n of the run) is mixed, i.e. that GRPO learns from it at a given step

The answer audit runs over the same answers (answers.possible_miss and friends): a problem whose wrong
answers often look right (final number or boxed text equals the reference) gets status reward_suspect; one
whose answers are mostly cut off at max_tokens gets mostly_cut_off. Both are left out of the selection.
Science answers count as possible misses when their number is just outside the tolerance or right in a unit of
another kind. Multiple choice (science.mc.chance_correction): mean, p_band and signal are those of the knowledge
part q = (p - 1/k) / (1 - 1/k) of the pass rate, so problems the model only guesses aren't selected for looking
mixed; the uncorrected values are kept as mean_raw and signal_raw.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from . import answers as A
from .common import read_jsonl_gz, read_parquet, write_json, write_parquet
from .config import pooldir, seldir, workdir
from .measure import chunk_files

_GRID = np.linspace(0.0005, 0.9995, 1000)
_LOGX, _LOG1X = np.log(_GRID), np.log1p(-_GRID)


@lru_cache(maxsize=100000)
def posterior(a: float, b: float, k: int, n: int, lo: float, hi: float, g: int) -> tuple[float, float, float]:
    """(mean, P(lo <= p <= hi), E[1 - p^g - (1-p)^g]) under Beta(a + k, b + n - k), on a grid."""
    logw = (a + k - 1) * _LOGX + (b + n - k - 1) * _LOG1X
    w = np.exp(logw - logw.max())
    w /= w.sum()
    mean = float((w * _GRID).sum())
    band = float(w[(_GRID >= lo) & (_GRID <= hi)].sum())
    signal = float((w * (1 - _GRID ** g - (1 - _GRID) ** g)).sum())
    return mean, band, signal


@lru_cache(maxsize=100000)
def posterior_chance(a: float, b: float, k: int, n: int, lo: float, hi: float, g: int, c: float) -> tuple:
    """As posterior, for the knowledge part q of a multiple-choice pass rate p = q + (1 - q) c (c = 1/options: a
    model that knows nothing still guesses right that often): (mean q, P(lo <= q <= hi), E[1 - q^g - (1-q)^g],
    mean p, E[1 - p^g - (1-p)^g]). The last two are the uncorrected values."""
    logw = (a + k - 1) * _LOGX + (b + n - k - 1) * _LOG1X
    w = np.exp(logw - logw.max())
    w /= w.sum()
    q = np.clip((_GRID - c) / (1 - c), 0.0, 1.0)
    return (float((w * q).sum()), float(w[(q >= lo) & (q <= hi)].sum()), float((w * (1 - q ** g - (1 - q) ** g)).sum()),
            float((w * _GRID).sum()), float((w * (1 - _GRID ** g - (1 - _GRID) ** g)).sum()))


def fit_prior(counts: list[tuple[int, int]]) -> tuple[float, float]:
    """Beta(a, b) prior from (right, total) pairs by the method of moments, corrected for binomial noise.
    Clamped so that a source with few problems or a U-shaped distribution still gives a usable prior."""
    if not counts:
        return 1.0, 1.0
    rates = np.array([k / n for k, n in counts if n > 0])
    ns = np.array([n for _, n in counts if n > 0])
    m = float(np.clip(rates.mean(), 0.01, 0.99))
    noise = float((m * (1 - m) / ns).mean())
    var = max(float(rates.var()) - noise, 1e-4) / max(1 - float((1 / ns).mean()), 1e-3)
    s = float(np.clip(m * (1 - m) / max(var, 1e-6) - 1, 0.4, 50.0))   # a + b
    return max(m * s, 0.2), max((1 - m) * s, 0.2)


def load_answers(cfg: dict, stage: str) -> dict[str, dict]:
    """uid -> record (the first if a problem was measured twice, e.g. by two overlapping submissions)."""
    out = {}
    for f in chunk_files(cfg, stage):
        for r in read_jsonl_gz(f):
            out.setdefault(r["uid"], r)
    return out


CODE_KEYS = ("right_cap", "right_all", "near_miss", "harness_error", "no_code", "timeout")


def _code_audit(answers: list[dict]) -> dict:
    """Code answers: how they failed (a JSON {reason: count}), how many pass the cap longest tests (right_cap:
    the pass count if the reward scored only those), near misses (wrong by letter case or whitespace only: a
    reward too strict for the problem's output format?), harness errors (our runner, not the answer).
    right_cap / right_all: answers passing the cap longest tests / every test, whichever the reward scores with."""
    fails = Counter((a.get("code") or {}).get("fail") or "?" for a in answers if a["score"] < 1)
    return {
        "right_cap": sum(bool((a.get("code") or {}).get("pass_cap")) for a in answers),
        "right_all": sum(bool((a.get("code") or {}).get("pass_all")) for a in answers),
        "near_miss": sum(a["score"] < 1 and bool((a.get("code") or {}).get("near_miss")) for a in answers),
        "harness_error": fails.get("harness_error", 0),
        "no_code": fails.get("no_code", 0) + fails.get("wrong_language", 0),
        "timeout": fails.get("timeout", 0),
        "fails": fails,
    }


TOLS = (0.005, 0.01, 0.02, 0.05, 0.1)   # relative errors the report tries the science answers at


def _science_audit(answers: list[dict], rel_tol: float) -> dict:
    """Science answers (score_details "science"): near misses (number within 5x the tolerance, or right in a unit
    of another kind), answers boxing several values, right ones without a box, how the units compared, and how
    many would be right at each relative error in TOLS (unit mismatches never)."""
    det = [(a, a.get("science") or {}) for a in answers]
    done = [(a, d) for a, d in det if not a["cut_off"]]
    quantity = any(d.get("kind") == "quantity" for _, d in det)
    out = {"possible_misses": sum(a["score"] < 1 and bool(d.get("near_miss")) for a, d in done),
           "several_answers": sum(d.get("how") == "several" for _, d in done),
           "right_unboxed": sum(a["score"] >= 1 and d.get("how") in ("line", "marked", "hashes") for a, d in det),
           "hows": Counter(d.get("how") or "?" for _, d in done),
           "no_final": sum(d.get("how") == "none" for _, d in done),
           "unparsed": sum(d.get("unit") == "unparsed" for _, d in done),
           "round_only": sum(a["score"] >= 1 and (d.get("rel_err") or 0) > rel_tol for a, d in det),
           "units": Counter(d["unit"] for _, d in done if d.get("unit")),
           "tol_right": {}}
    if quantity:
        for t in TOLS:
            out["tol_right"][str(t)] = sum(d.get("rel_err") is not None and d.get("unit") != "mismatch"
                                           and d["rel_err"] <= t for _, d in det)
    return out


def _problem_audit(answers: list[dict], ref: str, verifier: str = "math", rel_tol: float = 0.02) -> dict:
    n = len(answers)
    complete = [a for a in answers if not a["cut_off"]]
    if verifier in ("science", "mcqa"):   # the math checks (possible misses by text, ####) don't apply
        out = {"right": sum(a["score"] >= 1 for a in answers), "n": n,
               "score_errors": sum(a["score"] < 0 for a in answers),
               "cut_off": sum(a["cut_off"] for a in answers), "possible_misses": 0, "several_answers": 0,
               "boxed": sum("\\boxed" in a["text"] for a in answers), "hash_format": 0, "right_unboxed": 0,
               "tokens": sum(a["tokens"] for a in answers)}
        if verifier == "science":
            out.update(_science_audit(answers, rel_tol))
        else:
            out["choices"] = Counter((a.get("mcqa") or {}).get("choice") or "-" for a in complete)
        return out
    if verifier == "code":   # the math checks (boxed answers, possible misses) mean nothing here
        out = {"right": sum(a["score"] >= 1 for a in answers), "n": n,
               "score_errors": sum(a["score"] < 0 for a in answers),
               "cut_off": sum(a["cut_off"] for a in answers), "possible_misses": 0, "several_answers": 0,
               "boxed": 0, "hash_format": 0, "right_unboxed": 0, "tokens": sum(a["tokens"] for a in answers)}
        out.update(_code_audit(answers))
        return out
    misses = [a for a in complete if a["score"] < 1 and A.possible_miss(a["text"], ref)]
    return {
        "right": sum(a["score"] >= 1 for a in answers),
        "n": n,
        "score_errors": sum(a["score"] < 0 for a in answers),
        "cut_off": sum(a["cut_off"] for a in answers),
        "possible_misses": len(misses),
        "several_answers": sum(A.several_answers(a["text"]) for a in complete),
        "boxed": sum("\\boxed" in a["text"] for a in answers),
        "hash_format": sum("####" in a["text"] for a in answers),
        "right_unboxed": sum(a["score"] >= 1 and "\\boxed" not in a["text"] for a in answers),
        "tokens": sum(a["tokens"] for a in answers),
    }


def estimate(cfg: dict, stages=("A", "B"), quiet: bool = False) -> list[dict]:
    wd = workdir(cfg)
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(pooldir(cfg) / "pool.parquet")}
    per_stage = {s: load_answers(cfg, s) for s in stages}
    if not per_stage.get("A"):
        raise SystemExit("no stage A answers yet (bin/curate submit-measure <config> A)")
    lo, hi = cfg["stage_b"]["band"]
    g = int(cfg["target"]["group_size"])
    acfg = cfg["audit"]
    from .science import settings as science_settings

    sci = {s["name"]: science_settings(cfg["science"], s) for s in cfg["sources"]}
    rows = []
    for uid, rec_a in per_stage["A"].items():
        if uid not in pool:
            continue   # measured with an older pool
        r = pool[uid]
        ref = r["reward_model"]["ground_truth"]
        verifier = r["extra_info"].get("verifier", "math")
        st = {"uid": uid, "source": r["data_source"], "skipped": rec_a.get("skipped") or ""}
        tol = float(json.loads(r["extra_info"].get("verifier_kwargs") or "{}").get("rel_tol") or 0.02)
        a = _problem_audit(rec_a["answers"], ref, verifier, tol)
        st.update({"n_a": a["n"], "right_a": a["right"]})
        tot = dict(a)
        rec_b = per_stage.get("B", {}).get(uid)
        b = _problem_audit(rec_b["answers"], ref, verifier, tol) if rec_b else None
        st.update({"n_b": b["n"] if b else 0, "right_b": b["right"] if b else 0})
        if b:
            for k in tot:   # counts, and dicts of counts (code failure reasons, units, letters, tolerances)
                if isinstance(tot[k], dict):
                    tot[k] = {x: tot[k].get(x, 0) + b[k].get(x, 0) for x in set(tot[k]) | set(b[k])}
                else:
                    tot[k] += b[k]
        st.update({k: tot[k] for k in ("n", "right", "cut_off", "possible_misses", "boxed", "hash_format",
                                       "right_unboxed", "score_errors", "several_answers")})
        st["mean_tokens"] = tot["tokens"] / tot["n"] if tot["n"] else 0.0
        meta = json.loads(r["extra_info"]["meta"])
        st["verifier"] = verifier
        if verifier == "code":
            st.update({k: tot[k] for k in CODE_KEYS})
            st["code_fails"] = json.dumps(dict(tot["fails"]), sort_keys=True)
            st["tests_kind"] = meta.get("tests_kind", "")
            st["n_tests"] = int(meta.get("n_tests") or 0)
        if verifier in ("science", "mcqa"):
            st["answer_kind"] = meta.get("answer_type", "")
        if verifier == "science":
            st.update({k: tot[k] for k in ("no_final", "unparsed", "round_only")})
            st["units"] = json.dumps(dict(tot["units"]), sort_keys=True)
            st["hows"] = json.dumps(dict(tot["hows"]), sort_keys=True)
            st["right_unboxed"] = tot["right_unboxed"]
            st["tol_right"] = json.dumps(dict(tot["tol_right"]), sort_keys=True)
        if verifier == "mcqa":
            st["options"] = int(json.loads(r["extra_info"].get("verifier_kwargs") or "{}").get("options") or 0)
            st["answer_letter"] = ref
            st["choices"] = json.dumps(dict(tot["choices"]), sort_keys=True)
        wrong_complete = tot["n"] - tot["right"] - tot["cut_off"]
        status = "ok"
        if st["skipped"]:
            status = st["skipped"]
        elif verifier == "code" and tot["n"] and tot["harness_error"] / tot["n"] > acfg["max_harness_error_rate"]:
            status = "reward_error"   # our test runner failed, not the answers (see code_detail in the answers)
        elif tot["n"] and tot["cut_off"] / tot["n"] > acfg["max_cut_off_rate"]:
            status = "mostly_cut_off"
        elif tot["n"] - tot["cut_off"] > 0 and tot["several_answers"] / (tot["n"] - tot["cut_off"]) > acfg["max_multi_answer_rate"]:
            status = "multi_part"
        elif wrong_complete > 0 and tot["possible_misses"] / tot["n"] > acfg["max_miss_rate"]:
            status = "reward_suspect"
        elif verifier == "code" and wrong_complete > 0 and tot["near_miss"] / tot["n"] > acfg["max_miss_rate"]:
            status = "reward_suspect"   # many answers wrong only by case or whitespace
        st["status"] = status
        st["difficulty"] = meta.get("difficulty")
        rows.append(st)
    # priors per source from stage A of measured problems
    by_source = defaultdict(list)
    for st in rows:
        if st["n_a"]:
            by_source[st["source"]].append((st["right_a"], st["n_a"]))
    priors = {s: fit_prior(c) for s, c in by_source.items()}
    for st in rows:
        pa, pb = priors.get(st["source"], (1.0, 1.0))
        st["prior_a"], st["prior_b"] = pa, pb
        chance = (st.get("verifier") == "mcqa" and st.get("options")
                  and (sci.get(st["source"]) or cfg["science"])["mc"].get("chance_correction", True))
        if st["n"] and chance:   # multiple choice: band and signal on the knowledge part, the raw values kept
            (st["mean"], st["p_band"], st["signal"], st["mean_raw"],
             st["signal_raw"]) = posterior_chance(round(pa, 3), round(pb, 3), st["right"], st["n"], lo, hi, g,
                                                  round(1 / st["options"], 6))
        elif st["n"]:
            st["mean"], st["p_band"], st["signal"] = posterior(round(pa, 3), round(pb, 3), st["right"], st["n"], lo, hi, g)
            if st.get("verifier") == "mcqa":
                st["mean_raw"], st["signal_raw"] = st["mean"], st["signal"]
        else:
            st["mean"], st["p_band"], st["signal"] = None, 0.0, 0.0
    only_a = tuple(stages) == ("A",)
    out = wd if only_a else seldir(cfg)   # estimates_A (for plan-b) belong to the campaign; the full ones to the selection
    write_parquet(rows, out / f"estimates{'_A' if only_a else ''}.parquet")
    write_json({s: {"a": p[0], "b": p[1], "mean": p[0] / (p[0] + p[1])} for s, p in priors.items()},
               out / "priors.json")
    if not quiet:
        _print_summary(rows, cfg)
    return rows


def _print_summary(rows: list[dict], cfg: dict) -> None:
    g = cfg["target"]["group_size"]
    by = defaultdict(list)
    for st in rows:
        by[st["source"]].append(st)
    na = cfg["stage_a"]["n"]
    print(f"\n{'source':<16} {'problems':>8} {'acc A':>6} {'0/' + str(na):>6} {'mixed':>6} {f'{na}/{na}':>6} "
          f"{'tokens':>6} {'cut':>5} {'####':>5} {'E[mixed@' + str(g) + ']':>12} {'suspect':>7}")
    for s, sts in sorted(by.items()):
        m = [x for x in sts if x["n_a"]]
        if not m:
            continue
        acc = sum(x["right_a"] for x in m) / sum(x["n_a"] for x in m)
        w = sum(x["right_a"] == 0 for x in m) / len(m)
        r = sum(x["right_a"] == x["n_a"] for x in m) / len(m)
        tok = sum(x["mean_tokens"] for x in m) / len(m)
        cut = sum(x["cut_off"] for x in m) / max(sum(x["n"] for x in m), 1)
        hsh = sum(x["hash_format"] for x in m) / max(sum(x["n"] for x in m), 1)
        sig = sum(x["signal"] for x in m) / len(m)
        sus = sum(x["status"] == "reward_suspect" for x in m)
        print(f"{s:<16} {len(m):>8} {acc:>6.2f} {w:>6.0%} {1 - w - r:>6.0%} {r:>6.0%} {tok:>6.0f} {cut:>5.1%} "
              f"{hsh:>5.1%} {sig:>12.2f} {sus:>7}")


def plan_b(cfg: dict) -> list[dict]:
    """Which problems get stage_b.n more answers: P(pass rate in band | stage A) >= min_band_prob, most
    likely first, capped at max_problems. Problems failing the audit after stage A are left out."""
    rows = estimate(cfg, stages=("A",))
    sb = cfg["stage_b"]
    cands = [st for st in rows if st["status"] == "ok" and st["p_band"] >= sb["min_band_prob"]
             and not (sb.get("skip_all_right") and st["right_a"] == st["n_a"])]
    rng = random.Random(cfg["seed"])
    rng.shuffle(cands)
    cands.sort(key=lambda st: -st["p_band"])
    if sb["max_problems"]:
        cands = cands[:int(sb["max_problems"])]
    plan = [{"uid": st["uid"], "n": int(sb["n"]), "source": st["source"], "p_band_a": st["p_band"]} for st in cands]
    wd = workdir(cfg)
    write_parquet(plan, wd / "plan_b.parquet")
    by = defaultdict(lambda: [0, 0])
    for st in rows:
        by[st["source"]][1] += 1
    for p in plan:
        by[p["source"]][0] += 1
    print(f"\nstage B plan: {len(plan)} of {len(rows)} problems x {sb['n']} answers = {len(plan) * sb['n']} answers")
    for s, (k, n) in sorted(by.items()):
        print(f"  {s:<16} {k:>6} of {n:>6}")
    zero = sum(1 for st in cands if st["right_a"] == 0)
    print(f"  of which {zero} got 0 of {cfg['stage_a']['n']} right in stage A (possibly hard but learnable)")
    note = gpu_hours_note(cfg, len(plan) * int(sb["n"]))
    if note:
        print(note)
    print(f"wrote {wd / 'plan_b.parquet'}; next: bin/curate submit-measure {cfg['config_path']} B")
    return plan


def gpu_hours_note(cfg: dict, answers: int) -> str:
    """'at stage A's rate: ~X GPU-hours, ~Y h with N tasks' for a number of answers to sample ('' before stage A)."""
    from .measure import rates

    r = rates(cfg, "A")
    if not r:
        return ""
    gh = answers / max(r["answers_per_gpu_hour"], 1e-9)
    t = max(int(cfg["site"]["measure"]["max_tasks"]), 1)
    h = answers / max(r["answers_per_task_hour"], 1e-9) / t
    return (f"  at stage A's {r['answers_per_gpu_hour']:.0f} answers per GPU-hour: ~{gh:.1f} GPU-hours, "
            f"~{h:.1f} h with {t} task{'s' if t > 1 else ''} at once")
