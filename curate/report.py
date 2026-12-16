"""Stage `report` (CPU): report.md in the campaign folder, from the files the other stages wrote.

Sections: settings, funnel per source, pass rates (stage A), measured pass rate against the source's own
difficulty label (to prefilter harder next time), the reward audit (references and answers, with examples),
stage B, code (curate/report_code.py: tests, kinds, the cap experiment, failures), science (curate/report_science.py:
answer kinds, tolerance, units, the multiple-choice chance correction), the selection, and compute.
Each part is skipped if its stage hasn't run yet.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

from . import report_code, report_science
from .common import read_jsonl_gz, read_parquet
from .config import label, pooldir, seldir, workdir
from .estimate import load_answers

FUNNEL = [("loaded", "loaded"), ("tests_other_kind", "other kind"), ("filtered_out", "filters"), ("no_answer", "no answer"), ("bad_length", "length"),
          ("needs_figure", "figure"), ("answer_type_out", "answer type"), ("mc_dropped", "MC checks"),
          ("dup_exact", "dup exact"),
          ("dup_near", "dup near"), ("contaminated_exact", "contam. exact"), ("contaminated_ngram", "contam. 13-gram"),
          ("contaminated_near", "contam. near"), ("clean", "clean"), ("sampled", "sampled"),
          ("reward_unscoreable", "ref unscoreable"), ("reward_unparseable", "ref unparseable"),
          ("reward_too_lenient", "ref too lenient"),
          ("reward_error", "ref error"), ("tests_dropped", "tests dropped"), ("code_ref_dropped", "code ref dropped"),
          ("pool", "pool")]


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _pct(x):
    return f"{100 * x:.0f}%"


def build(cfg: dict) -> str:
    wd, sd = workdir(cfg), seldir(cfg)
    L = [f"# Curation report: {label(cfg)}", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{sd}` (config `{cfg['config_path']}`).", ""]
    s, g = cfg["sampling"], cfg["target"]["group_size"]
    L += ["## Settings", "",
          f"- model: `{cfg['model_name']}` (`{cfg['model']}`"
          + (f", revision `{cfg['model_profile']['revision']}`" if cfg['model_profile'].get('revision') else "") + ")",
          f"- vLLM instance: {cfg['engine']['gpus']} GPU(s) (TP {cfg['engine']['tensor_parallel_size']}, "
          f"PP {cfg['engine']['pipeline_parallel_size']}), site settings from `{cfg['site']['name']}`",
          f"- sampling: temperature {s['temperature']}, top_p {s['top_p']}, answers up to {s['max_tokens']} tokens "
          f"(cut-off answers score 0), chat template {cfg['prompt']['chat_template_kwargs']}",
          ] + ([f"- instruction (math): `{cfg['prompt']['instruction'].strip()}`"] if _has_math(cfg) else []) + \
        ([f"- instruction (code, {k} tests; a source's own prompt.instruction wins): `{t.strip()}`"
          for k, t in cfg["code"]["instructions"].items()]
         + [f"- code tests: scored with `{cfg['code']['score_with']}` (cap {cfg['code']['cap']} longest first), "
            f"{cfg['code']['time_limit']} s per test when the dataset has no limit (x{cfg['code']['time_factor']} on "
            f"its own), {cfg['code']['memory_mb']} MB"] if _has_code(cfg) else []) + \
        ([f"- instruction (science, {k}; a source's own prompt.instruction wins): `{t.strip()}`"
          for k, t in cfg["science"]["instructions"].items()]
         + [f"- science answers: relative error up to {cfg['science']['rel_tol']:.1%}"
            + (f" (or what rounds to the reference, at most {cfg['science']['max_round_tol']:.0%})"
               if cfg['science'].get('round_tol') else "")
            + f", units `{cfg['science']['units']}`; multiple choice "
            + ("chance-corrected" if cfg["science"]["mc"].get("chance_correction", True) else "not chance-corrected")]
         if _has_science(cfg) else []) + [
          f"- target run: groups of {g} answers; stage A {cfg['stage_a']['n']} answers per problem, stage B "
          f"{cfg['stage_b']['n']} more; learnable band {cfg['stage_b']['band']}", ""]

    ps = pooldir(cfg) / "pool_stats.json"
    if ps.exists():
        st = json.loads(ps.read_text())
        L += ["## Funnel per source", "",
              "Counts drop out left to right; `pool` is what stage A measures.", ""]
        for v in st["sources"].values():   # code: details in the code section
            v["tests_dropped"] = sum(x for k, x in v.items() if k.startswith("tests_") and k != "tests_other_kind")
            v["code_ref_dropped"] = sum(v.get(k, 0) for k, _ in report_code.POOL_KEYS if k.startswith("reward_")
                                        and k != "reward_too_lenient")
            v["mc_dropped"] = sum(x for k, x in v.items() if k.startswith("mc_") and k != "mc_dropped")
        cols = [k for k, _ in FUNNEL if any(v.get(k) for v in st["sources"].values())]
        names = dict(FUNNEL)
        L += _table(["source"] + [names[c] for c in cols],
                    [[n] + [v.get(c, 0) for c in cols] for n, v in st["sources"].items()])
        bad = {k: v for k, v in st["evalsets"].items() if "error" in v}
        ok = {k: v["problems"] for k, v in st["evalsets"].items() if "error" not in v}
        L += ["", f"Decontaminated against: {', '.join(f'{k} ({v})' for k, v in ok.items()) or 'nothing'}."]
        if bad:
            L += ["", "**Not checked (failed to load):** " + "; ".join(f"{k}: {v['error']}" for k, v in bad.items())]
        other = {s["name"] for s in cfg["sources"] if s.get("verifier") in ("code", "science", "mcqa")}
        math_types = {n: v for n, v in st["answer_types"].items() if n not in other}
        if math_types:
            L += ["", "Reference answer types per source (before filtering):", ""]
            types = sorted({t for v in math_types.values() for t in v})
            L += _table(["source"] + types, [[n] + [v.get(t, 0) for t in types] for n, v in math_types.items()])
        ex = pooldir(cfg) / "pool_dropped_examples.jsonl.gz"
        if ex.exists():
            rows = [r for r in read_jsonl_gz(ex) if r["reason"].startswith("reward_")]
            if rows:
                L += ["", "References the reward fails (examples; worth a look, they may point at a reward bug):", ""]
                for r in rows[:12]:
                    ans = r["answer"] if len(str(r["answer"])) < 80 else str(r["answer"])[:60] + "..."
                    L.append(f"- {r['source']} `{r['reason']}` answer `{ans}` {r['detail']}: "
                             f"{r['problem'][:160]!r}")
        L.append("")
        L += report_code.pool_lines(cfg, st)
        L += report_science.pool_lines(cfg, st)

    est_path = sd / "estimates.parquet"
    if not est_path.exists():
        est_path = wd / "estimates_A.parquet"
    if est_path.exists():
        est = read_parquet(est_path)
        na = cfg["stage_a"]["n"]
        by = defaultdict(list)
        for e in est:
            by[e["source"]].append(e)
        L += ["## Pass rates (stage A)", "",
              f"Share of problems by right answers out of {na}. GRPO learns only from mixed groups; `E[mixed@{g}]` "
              f"is the expected share of groups of {g} that are mixed, from the posterior pass rates. `####`: "
              f"answers in GSM8K's own format, a sign of having trained on that data.", ""]
        hdr = ["source", "problems", "accuracy"] + [f"{k}/{na}" for k in range(na + 1)] + \
              ["mean tokens", "cut off", "####", f"E[mixed@{g}]"]
        rows = []
        for src, es in sorted(by.items()):
            m = [e for e in es if e["n_a"]]
            if not m:
                continue
            hist = Counter(e["right_a"] for e in m)
            n_all = max(sum(e["n"] for e in m), 1)
            rows.append([src, len(m), f"{sum(e['right_a'] for e in m) / sum(e['n_a'] for e in m):.2f}"] +
                        [_pct(hist[k] / len(m)) for k in range(na + 1)] +
                        [f"{sum(e['mean_tokens'] for e in m) / len(m):.0f}", f"{sum(e['cut_off'] for e in m) / n_all:.1%}",
                         f"{sum(e['hash_format'] for e in m) / n_all:.1%}", f"{sum(e['signal'] for e in m) / len(m):.2f}"])
        L += _table(hdr, rows) + [""]

        # difficulty label vs measured pass rate
        lab = [e for e in est if e.get("difficulty") is not None and e["n"]]
        if lab:
            L += ["### Measured pass rate by the source's own difficulty label", "",
                  "Difficulty normalized to 0 (easiest) .. 1 (hardest) per source. If the label tracks the model's "
                  "pass rate, the next campaign can prefilter on it (sources.*.where) and measure less.", ""]
            rows = []
            for src in sorted({e["source"] for e in lab}):
                es = [e for e in lab if e["source"] == src]
                cells = []
                for i in range(5):
                    b = [e for e in es if min(int(e["difficulty"] * 5), 4) == i]
                    cells.append(f"{sum(e['right'] for e in b) / max(sum(e['n'] for e in b), 1):.2f} ({len(b)})" if b else "-")
                rows.append([src] + cells)
            L += _table(["source", "0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"], rows) + [""]

        # answer audit
        status = Counter((e["source"], e["status"]) for e in est)
        L += ["## Reward audit on the model's answers", "",
              "`reward_suspect`: many 0-scored answers whose final answer looks like the reference (last number or "
              "boxed text): the reward may be wrong there. `mostly_cut_off`: most answers hit the length cap. "
              "`multi_part`: most answers box several different values, usually a question with several parts whose "
              "reference has one part's answer. All three are left out of the selection.", ""]
        sts = sorted({k for _, k in status})
        L += _table(["source"] + sts, [[src] + [status[(src, k)] for k in sts] for src in sorted(by)]) + [""]
        mest = [e for e in est if e.get("verifier", "math") in ("math", "gsm8k")]
        tot_n = max(sum(e["n"] for e in est), 1)
        L += [f"Over all answers: {sum(e['score_errors'] for e in est) / tot_n:.2%} reward errors"
              + (f"; math answers: {sum(e['possible_misses'] for e in mest) / max(sum(e['n'] for e in mest), 1):.1%} "
                 f"possible reward misses, {sum(e['right_unboxed'] for e in mest) / max(sum(e['n'] for e in mest), 1):.1%} "
                 "scored right without a \\boxed{} answer" if mest else "") + ".", ""]
        if any(e.get("verifier") == "code" for e in est):
            L += ["Code problems: `reward_error` = the test runner failed on many answers, `reward_suspect` = many "
                  "answers wrong only by letter case or whitespace (the math checks don't apply).", ""]
        if any(e.get("verifier") == "science" for e in est):
            L += ["Science problems: `reward_suspect` = many near misses (a number just outside the tolerance, or right "
                  "in a unit of another kind); `multi_part` = most answers box several different values.", ""]
        examples = _miss_examples(cfg, [e["uid"] for e in est if e["possible_misses"] and e.get("verifier", "math") in ("math", "gsm8k")][:200], 8)
        sci_ex = _science_miss_examples(cfg, [e["uid"] for e in est if e["possible_misses"] and e.get("verifier") == "science"][:200], 8)
        if sci_ex:
            L += ["Examples of science near misses (a case for tests/test_reward.py if the reward is wrong):", ""]
            L += [f"- [{src}] reference `{ref}`: answer `{ans}` ({how})" for src, ref, ans, how in sci_ex] + [""]
        if examples:
            L += ["Examples of possible misses (add a case to tests/test_reward.py if the reward is wrong):", ""]
            L += [f"- [{src}] reference `{ref}`: ...{tail!r}" for src, ref, tail in examples] + [""]

        if any(e["n_b"] for e in est):
            b = [e for e in est if e["n_b"]]
            z = [e for e in b if e["right_a"] == 0]
            zm = [e for e in z if 0 < e["right"] < e["n"]]
            full = [e for e in b if e["right_a"] == e["n_a"]]
            fm = [e for e in full if 0 < e["right"] < e["n"]]
            L += ["## Stage B", "",
                  f"{len(b)} problems got {cfg['stage_b']['n']} more answers. Of those with 0 of {na} right in stage A, "
                  f"{len(zm)} of {len(z)} turned out mixed (hard but learnable); of those with {na} of {na}, "
                  f"{len(fm)} of {len(full)}.", ""]
            if not z:
                nz = sum(1 for e in est if e["n_a"] and e["right_a"] == 0)
                L += [f"No problem with 0 of {na} right got stage B ({nz} had 0 of {na}): `stage_b.max_problems` was "
                      "filled by problems already mixed in stage A, which rank first. Whether the 0-right problems are "
                      "learnable stays unmeasured; their posteriors rest on stage A alone.", ""]
        L += report_code.estimate_lines(cfg, est)
        L += report_science.estimate_lines(cfg, est)

    ss = sd / "selection_stats.json"
    if ss.exists():
        st = json.loads(ss.read_text())
        em = st["expected_mixed"]
        f = lambda x: "-" if x is None else f"{x:.2f}"
        L += ["## Selection", "",
              f"{st['train']} training problems (of {st['eligible']} eligible: posterior pass rate in "
              f"{st.get('band', cfg['select']['band'])}, expected mixed share at least {st.get('min_signal', cfg['select']['min_signal'])}), "
              f"{st['heldout']} held out"
              + (f", {st['heldout_pool']} more held out from the whole pool (neutral)" if st.get("heldout_pool") else "")
              + f", random baseline of {st['random_baseline']}. Mean answer length of the selection: "
              f"{st['mean_tokens_train'] or 0:.0f} tokens.", "",
              f"Expected share of mixed groups of {st['group_size']}: selection **{f(em['train'])}**, random baseline "
              f"{f(em['random_baseline'])}, whole measured pool {f(em['measured_pool'])}. "
              "(An upper bound for the selection: problems picked for looking mixed regress towards their source's mean.)",
              ""]
        L += _table(["source", "problems", "share"],
                    [[k, v, _pct(v / max(st["train"], 1))] for k, v in sorted(st["train_by_source"].items())]) + [""]
        L += _table(["posterior pass rate", "problems"], list(st["train_by_bin"].items())) + [""]
        if st.get("train_by_evidence"):
            L += ["What each chosen problem's estimate rests on (`all right` / `all wrong`: never seen the other way, "
                  "the posterior leans on the source's prior; stage B skips problems with every stage A answer right). "
                  + ("`select.require_mixed` is on: only problems seen both right and wrong are eligible "
                     f"({st['unverified_eligible']} eligible without it were left out)." if st.get("require_mixed") else
                     f"{st['unverified_eligible']} eligible problems were never seen both right and wrong; "
                     "`select.require_mixed: true` leaves them out."), ""]
            L += _table(["measured", "problems"], sorted(st["train_by_evidence"].items())) + [""]

    for sj in sorted(sd.glob("scaling_C*.json"), key=lambda f: int(f.stem[9:]) if f.stem[9:].isdigit() else 0):
        from .scaling import table_lines

        st = json.loads(sj.read_text())
        L += [f"## Group size (top-up to {st['answers']} answers)", "",
              "How the learning signal changes with the number of answers per problem G. Measured: from the "
              f"{st['answers']} answers per problem, exact for every G up to that. Model: what the pipeline predicted "
              "from stages A/B only (the selection was made for G = "
              f"{cfg['target']['group_size']}).", ""] + table_lines(st) + [""]
    comp = []
    from .measure import all_stages, rates

    for stage in all_stages(cfg):
        r = rates(cfg, stage)
        if r:
            comp.append([stage, r["answers"], f"{r['tokens'] / 1e6:.1f}M", f"{r['gpu_hours']:.1f}",
                         f"{r['answers_per_gpu_hour']:.0f}", f"{r['tokens_per_gpu_s']:.0f}", ", ".join(r["sites"]),
                         "yes" if r["fake"] else ""])
    if comp:
        e = cfg["engine"]
        L += ["## Compute", "",
              f"One task = one vLLM instance of {cfg['model_name']} on {e['gpus']} GPU(s) "
              f"(TP {e['tensor_parallel_size']}, PP {e['pipeline_parallel_size']}). Rates are per GPU, so they "
              "compare across sites and model sizes; on a site that bills whole nodes, multiply by GPUs per node.", ""]
        L += _table(["stage", "answers", "tokens", "GPU-hours", "answers/GPU-h", "tokens/s/GPU", "sites", "fake"],
                    comp) + [""]
        if any(int(c[1]) < 5000 for c in comp):
            L += ["Stages with few answers (smoke sets) understate throughput: vLLM start-up and each task's last, "
                  "nearly empty batches weigh more. To size a campaign, use the `saved ... answers` rates in the "
                  "middle of a task's log (logs/slurm/), or a larger stage.", ""]
    return "\n".join(L)


def _has_math(cfg: dict) -> bool:
    return any(s.get("verifier", "math") in ("math", "gsm8k") and s.get("enabled", True) for s in cfg.get("sources", []))


def _has_science(cfg: dict) -> bool:
    return any(s.get("verifier") in ("science", "mcqa") and s.get("enabled", True) for s in cfg.get("sources", []))


def _science_miss_examples(cfg, uids, k):
    """(source, reference, the answer's final value, why) of science answers the audit counted as near misses."""
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(pooldir(cfg) / "pool.parquet")}
    want, out = set(uids), []
    for stage in ("A", "B"):
        for uid, rec in load_answers(cfg, stage).items():
            if uid not in want or uid not in pool:
                continue
            for a in rec["answers"]:
                d = a.get("science") or {}
                if a["score"] < 1 and d.get("near_miss"):
                    why = f"unit {d.get('unit')}, relative error {d.get('rel_err')}"
                    out.append((pool[uid]["data_source"], pool[uid]["reward_model"]["ground_truth"], d.get("answer", ""), why))
                    want.discard(uid)
                    break
            if len(out) >= k:
                return out
    return out


def _has_code(cfg: dict) -> bool:
    return any(s.get("verifier") == "code" and s.get("enabled", True) for s in cfg.get("sources", []))


def _miss_examples(cfg, uids, k):
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(pooldir(cfg) / "pool.parquet")}
    want = set(uids)
    out = []
    from .answers import possible_miss

    for stage in ("A", "B"):
        for uid, rec in load_answers(cfg, stage).items():
            if uid not in want:
                continue
            ref = pool[uid]["reward_model"]["ground_truth"]
            for a in rec["answers"]:
                if a["score"] < 1 and not a["cut_off"] and possible_miss(a["text"], ref):
                    out.append((pool[uid]["data_source"], ref, a["text"][-160:]))
                    break
            if len(out) >= k:
                return out
    return out


def write(cfg: dict) -> None:
    text = build(cfg)
    path = seldir(cfg) / "report.md"
    path.write_text(text)
    from .summary import write as write_summary

    spath = write_summary(cfg)
    print(text)
    print(f"\nwrote {path} and {spath.name} (for compare-models)")
