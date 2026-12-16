"""The science sections of report.md (stage `report`), for campaigns with science sources (verifier science or
mcqa). They answer the questions of the science smoke set (docs/science.md):

- which kinds of answers give real learning signal: pass rates and expected mixed groups per answer kind
  (number with unit, number, expression, multiple choice with 4 or 10 options, multiple choice turned open)
- the tolerance: the same answers counted right at 0.5% .. 10% relative error, and how many problems change
  between mixed and not
- units: how often answers leave the unit out, convert it, or give one of another kind
- multiple choice: does the signal survive the chance correction (a model that knows nothing is right 1/k of the
  time), position bias, and questions where most answers agree on another letter (a wrong reference?)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from .estimate import TOLS

POOL_KEYS = [("escapes_repaired", "LaTeX escapes repaired (kept)"), ("answer_type_out", "kind dropped"), ("mc_no_options", "MC: no options found"),
             ("mc_options_count", "MC: too few/many options"), ("mc_answer_not_option", "MC: answer not an option"),
             ("mc_multi_select", "MC: select several"), ("reward_unscoreable", "ref unscoreable"),
             ("reward_unparseable", "ref unparseable"), ("reward_too_lenient", "ref too lenient"),
             ("reward_error", "ref error"), ("audit_unit_ok", "unit check ok"), ("audit_unit_fails", "unit check fails"),
             ("pool", "pool")]
UNITS = [("same", "same unit"), ("converted", "converted"), ("missing", "no unit"), ("ref_none", "reference has none"),
         ("unknown", "unknown unit"), ("mismatch", "other kind of unit"), ("unparsed", "not a number")]


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _mixed(right, n):
    return 0 < right < n


def spread(es: list[dict]) -> float | None:
    """How much the problems' true pass rates differ: the variance of the measured rates minus what binomial noise
    explains, over p(1-p) (an intraclass correlation, comparable for any number of answers). Near 0: every problem
    has about the same pass rate, so a mixed group is luck and the selection can't tell problems apart; open
    problems with real signal show 0.3-0.5."""
    es = [e for e in es if e["n"]]
    if len(es) < 3:
        return None
    p = sum(e["right"] for e in es) / sum(e["n"] for e in es)
    if p <= 0 or p >= 1:
        return None
    rates = [e["right"] / e["n"] for e in es]
    m = sum(rates) / len(rates)
    var = sum((x - m) ** 2 for x in rates) / (len(rates) - 1)
    inv_n = sum(1 / e["n"] for e in es) / len(es)
    # E[var] = var(p_i) + E[p_i (1 - p_i)] / n = var(p_i) (1 - 1/n) + p(1-p) / n: the binomial part shrinks with
    # var(p_i) too, so subtracting p(1-p)/n alone leaves var(p_i) (1 - 1/n) (v3.7 read 25% low at n = 4, 8% at 12)
    return max(0.0, (var - p * (1 - p) * inv_n) / (p * (1 - p) * (1 - inv_n))) if inv_n < 1 else None


def spread_a(es: list[dict]) -> float | None:
    """spread() of the stage A answers only. Stage B goes to problems picked for being mixed in stage A, so their
    stage A counts are not a random sample: pooling A and B shrinks the variance and the spread reads too low."""
    return spread([{"right": e["right_a"], "n": e["n_a"]} for e in es if e.get("n_a")])


def _pass_a(es: list[dict]) -> str:
    n = sum(e.get("n_a") or 0 for e in es)
    return f"{sum(e.get('right_a') or 0 for e in es) / n:.2f}" if n else ""


def _fmt(x, f="{:.2f}"):
    return "" if x is None else f.format(x)


def _science_names(cfg: dict) -> set[str]:
    return {s["name"] for s in cfg["sources"] if s.get("verifier") in ("science", "mcqa") and s.get("enabled", True)}


def pool_lines(cfg: dict, stats: dict) -> list[str]:
    names = _science_names(cfg)
    srcs = {k: v for k, v in stats["sources"].items() if k in names}
    if not srcs:
        return []
    L = ["## Science: answer kinds and references", "",
         "Kinds of reference answers per source, before filtering (`number_unit`: a number with a unit the reward "
         "knows; `number_other_unit`: with words it doesn't, compared as numbers; `expression`: math-verify; "
         "`mc<k>`: multiple choice with k options; `mc_open`: multiple choice with numeric options turned open; "
         "the rest is dropped).", ""]
    kinds = {n: v for n, v in stats.get("answer_types", {}).items() if n in srcs}
    if kinds:
        ks = sorted({t for v in kinds.values() for t in v}, key=lambda k: (k.startswith("mc"), k))
        L += _table(["source"] + ks, [[n] + [v.get(k, 0) for k in ks] for n, v in kinds.items()]) + [""]
    keys = [(k, t) for k, t in POOL_KEYS if any(v.get(k) for v in srcs.values())]
    L += ["Checks before measuring: multiple-choice questions need a list of options containing the reference; "
          "the reward audit boxes each reference (must score 1), a value off by more than the tolerance and a "
          "non-answer (must score 0); the unit check scores the reference rewritten in SI base units (should score "
          "1; a failure is a gap in the reward's unit table, the problem is kept).", ""]
    L += _table(["source"] + [t for _, t in keys], [[n] + [v.get(k, 0) for k, _ in keys] for n, v in srcs.items()])
    return L + [""]


def estimate_lines(cfg: dict, est: list[dict]) -> list[str]:
    sci = [e for e in est if e.get("verifier") in ("science", "mcqa") and e["n"]]
    if not sci:
        return []
    g = cfg["target"]["group_size"]
    L = ["## Science: pass rates by answer kind", "",
         f"`pass rate A` and `spread` use stage A only (every problem, 4 answers each); the other columns all answers "
         "of stages A and B, so `pass rate` leans towards the problems stage B picked. `E[mixed@{g}]` for multiple "
         "choice is chance-corrected (the knowledge part of the pass rate, see below), `raw` is without the correction. "
         "`no final answer`: complete answers without a final answer. `spread`: how much the problems' true pass rates "
         "differ (0: all alike, a mixed group is luck; open problems with real signal: 0.3-0.5). If one kind gives "
         "much more signal per problem, weight the next campaign towards it.", ""]
    by = defaultdict(list)
    for e in sci:
        by[e.get("answer_kind") or "?"].append(e)
    rows = []
    for k, es in sorted(by.items(), key=lambda x: (x[0].startswith("mc"), x[0])):
        n = sum(e["n"] for e in es)
        raw = [e["signal_raw"] for e in es if e.get("signal_raw") is not None]
        rows.append([k, len(es), _pass_a(es), f"{sum(e['right'] for e in es) / n:.2f}",
                     f"{sum(_mixed(e['right'], e['n']) for e in es) / len(es):.0%}",
                     f"{sum(e['signal'] for e in es) / len(es):.2f}", f"{sum(raw) / len(raw):.2f}" if raw else "",
                     _fmt(spread_a(es)), f"{sum(e['mean_tokens'] for e in es) / len(es):.0f}",
                     f"{sum(e['cut_off'] for e in es) / n:.1%}",
                     f"{sum(e.get('no_final') or 0 for e in es) / n:.1%}" if es[0].get("verifier") == "science" else ""])
    L += _table(["kind", "problems", "pass rate A", "pass rate", "mixed", f"E[mixed@{g}]", "raw", "spread", "mean tokens", "cut off",
                 "no final answer"], rows) + [""]
    L += ["Per source:", ""]
    rows = []
    for s in sorted({e["source"] for e in sci}):
        es = [e for e in sci if e["source"] == s]
        n = sum(e["n"] for e in es)
        rows.append([s, len(es), _pass_a(es), f"{sum(e['right'] for e in es) / n:.2f}",
                     f"{sum(e['signal'] for e in es) / len(es):.2f}", _fmt(spread_a(es))])
    L += _table(["source", "problems", "pass rate A", "pass rate", f"E[mixed@{g}]", "spread"], rows) + [""]
    pairs = Counter((e["source"], e.get("answer_kind") or "?") for e in sci)
    if len({s for s, _ in pairs}) < len(pairs):
        L += ["Per source and kind:", ""]
        rows = []
        for (s, k), _ in sorted(pairs.items()):
            es = [e for e in sci if e["source"] == s and (e.get("answer_kind") or "?") == k]
            n = sum(e["n"] for e in es)
            rows.append([s, k, len(es), f"{sum(e['right'] for e in es) / n:.2f}", f"{sum(e['signal'] for e in es) / len(es):.2f}"])
        L += _table(["source", "kind", "problems", "pass rate", f"E[mixed@{g}]"], rows) + [""]
    hows = Counter()
    for e in sci:
        hows.update(json.loads(e.get("hows") or "{}"))
    if hows:
        tot = sum(hows.values())
        names = [("boxed", "boxed"), ("line", "closing answer line"), ("marked", "after \"Final Answer:\""),
                 ("hashes", "#### line"), ("several", "several values"), ("none", "none")]
        L += ["How complete open answers gave their final answer (`after \"Final Answer:\"`: the paragraph's one bold "
              "or math value; `several values`: different values given, scored 0; `none`: scored 0).", ""]
        L += _table([t for k, t in names if hows.get(k)], [[f"{hows[k] / tot:.1%} ({hows[k]})" for k, _ in names if hows.get(k)]])
        ru = sum(e.get("right_unboxed") or 0 for e in sci if e.get("verifier") == "science")
        L += ["", f"{ru} answers scored right without a box.", ""]
    L += _tolerance_lines(cfg, [e for e in sci if e.get("verifier") == "science"])
    L += _mc_lines(cfg, [e for e in sci if e.get("verifier") == "mcqa"])
    return L


def _tolerance_lines(cfg, es):
    q = [e for e in es if e.get("tol_right") and json.loads(e["tol_right"])]
    if not q:
        return []
    s = cfg["science"]
    n = sum(e["n"] for e in q)
    rows = []
    for t in TOLS:
        right = [json.loads(e["tol_right"]).get(str(t), 0) for e in q]
        rows.append([f"{t:.1%}", f"{sum(right) / n:.3f}", sum(_mixed(r, e["n"]) for r, e in zip(right, q))])
    rows.append([f"scored now ({s['rel_tol']:.1%}{', rounding allowance' if s.get('round_tol') else ''})",
                 f"{sum(e['right'] for e in q) / n:.3f}", sum(_mixed(e["right"], e["n"]) for e in q)])
    L = ["## Science: tolerance", "",
         f"The {len(q)} problems with a numeric reference, their answers counted right at each relative error (in the "
         "reference's unit, after conversion; a unit of another kind is never right). The rounding allowance also "
         "accepts what rounds to the reference at its own precision (\"3.2 N\" accepts 3.15-3.25, at most "
         f"{s.get('max_round_tol', 0.05):.0%}). A pass rate that keeps rising past 2% means answers computed with other "
         "constants or rounded early; one that rises only at 10% means wrong answers.", ""]
    L += _table(["relative error", "pass rate", "problems mixed"], rows) + [""]
    ro = sum(e.get("round_only") or 0 for e in q)
    near = sum(e.get("possible_misses") or 0 for e in q)
    L += [f"{ro} answers are right only through the rounding allowance; {near} wrong answers are near misses (number "
          "within 5x the tolerance, or right in a unit of another kind): problems where they are common are marked "
          "reward_suspect.", ""]
    units = Counter()
    for e in es:
        units.update(json.loads(e.get("units") or "{}"))
    if units:
        tot = sum(units.values())
        L += ["## Science: units", "",
              "How the units of complete answers compared with the reference's (`no unit`: read in the reference's "
              "unit; `unknown unit`: words the reward doesn't know, numbers compared alone; `other kind of unit`: "
              "scored 0; `not a number`: the final answer couldn't be read as a number).", ""]
        cols = [(k, t) for k, t in UNITS if units.get(k)]
        L += _table([t for _, t in cols], [[f"{units[k] / tot:.1%} ({units[k]})" for k, _ in cols]]) + [""]
    return L


def _mc_lines(cfg, es):
    if not es:
        return []
    g = cfg["target"]["group_size"]
    lo, hi = cfg["select"]["band"]
    ms = cfg["select"]["min_signal"]
    L = ["## Multiple choice: chance correction", "",
         f"With k options a model that knows nothing is right 1/k of the time, and a group of {g} such guesses is "
         f"mixed most of the time (k = 4: 90%, k = 10: 57%), so the uncorrected signal rewards guessing. The "
         "selection uses the knowledge part q = (p - 1/k) / (1 - 1/k) of the pass rate instead. `at chance`: problems "
         "whose measured pass rate is at most 1/k. `eligible`: problems the selection would take (band "
         f"{[lo, hi]}, signal >= {ms}) with and without the correction.", ""]
    by = defaultdict(list)
    for e in es:
        by[(e["source"], e.get("options") or 0)].append(e)
    rows = []
    for (s, k), xs in sorted(by.items()):
        n = sum(e["n"] for e in xs)
        chance = 1 / k if k else 0
        elig_raw = sum(e.get("mean_raw") is not None and lo <= e["mean_raw"] <= hi and (e.get("signal_raw") or 0) >= ms for e in xs)
        elig = sum(e["mean"] is not None and lo <= e["mean"] <= hi and e["signal"] >= ms for e in xs)
        rows.append([s, k, len(xs), f"{sum(e['right'] for e in xs) / n:.2f}", f"{chance:.2f}",
                     f"{sum(e['right'] / e['n'] <= chance for e in xs) / len(xs):.0%}",
                     f"{sum(e.get('signal_raw') or 0 for e in xs) / len(xs):.2f}", f"{sum(e['signal'] for e in xs) / len(xs):.2f}",
                     elig_raw, elig])
    L += _table(["source", "options", "problems", "pass rate", "chance", "at chance", f"E[mixed@{g}] raw", "corrected",
                 "eligible raw", "eligible corrected"], rows) + [""]
    picks, refs, consensus = Counter(), Counter(), 0
    for e in es:
        ch = json.loads(e.get("choices") or "{}")
        picks.update({k: v for k, v in ch.items() if k != "-"})
        refs[e.get("answer_letter") or "?"] += 1
        wrong = {k: v for k, v in ch.items() if k not in ("-", e.get("answer_letter"))}
        done = sum(ch.values())
        if wrong and done >= 6 and max(wrong.values()) >= 0.6 * done:
            consensus += 1
    tp, tr = max(sum(picks.values()), 1), max(sum(refs.values()), 1)
    letters = sorted(set(picks) | set(refs) - {"?"})
    L += ["Letters picked by the answers and letters of the references (a model that favours a position shows a "
          "pick share well above the reference share):", ""]
    L += _table(["", *letters], [["picked", *[f"{picks[x] / tp:.0%}" for x in letters]],
                                 ["reference", *[f"{refs[x] / tr:.0%}" for x in letters]]]) + [""]
    L += [f"{consensus} problems where at least 60% of the answers agree on one wrong letter: a misconception, or a "
          "wrong reference (labels written by a model can be). Worth reading a few before training on that source.", ""]
    return L


def summary_metrics(es: list[dict]) -> dict:
    """Science metrics of a group of estimates, for summary.json and compare-models."""
    out = {}
    sci = [e for e in es if e.get("verifier") == "science" and e["n"]]
    if sci:
        n = sum(e["n"] for e in sci)
        units = Counter()
        for e in sci:
            units.update(json.loads(e.get("units") or "{}"))
        tot = sum(units.values())
        q = [e for e in sci if e.get("tol_right") and json.loads(e["tol_right"])]
        nq = sum(e["n"] for e in q)
        out.update({"sci_no_final": sum(e.get("no_final") or 0 for e in sci) / n,
                    "sci_right_unboxed": sum(e.get("right_unboxed") or 0 for e in sci) / n,
                    "sci_unit_missing": units.get("missing", 0) / tot if tot else None,
                    "sci_unit_mismatch": units.get("mismatch", 0) / tot if tot else None,
                    "sci_near_miss": sum(e.get("possible_misses") or 0 for e in sci) / n})
        for t in (0.01, 0.05):
            out[f"sci_pass_tol_{t}"] = (sum(json.loads(e["tol_right"]).get(str(t), 0) for e in q) / nq) if nq else None
    out["spread"] = spread_a([e for e in es if e.get("verifier") in ("science", "mcqa")]) if (sci or any(
        e.get("verifier") == "mcqa" for e in es)) else None
    mc = [e for e in es if e.get("verifier") == "mcqa" and e["n"]]
    if mc:
        out["mc_expected_mixed_raw"] = sum(e.get("signal_raw") or 0 for e in mc) / len(mc)
        out["mc_at_chance"] = sum(e["right"] / e["n"] <= 1 / max(e.get("options") or 1, 1) for e in mc) / len(mc)
    return out
