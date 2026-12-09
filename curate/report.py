"""Stage `report` (CPU): report.md in the campaign folder, from the files the other stages wrote.

Sections: settings, funnel per source, pass rates (stage A), measured pass rate against the source's own
difficulty label (to prefilter harder next time), the reward audit (references and answers, with examples),
stage B, the selection, and compute. Each part is skipped if its stage hasn't run yet.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict

from .common import read_jsonl_gz, read_parquet
from .config import label, seldir, workdir
from .estimate import load_answers
from .measure import stage_dir

FUNNEL = [("loaded", "loaded"), ("filtered_out", "filters"), ("no_answer", "no answer"), ("bad_length", "length"),
          ("needs_figure", "figure"), ("answer_type_out", "answer type"), ("dup_exact", "dup exact"),
          ("dup_near", "dup near"), ("contaminated_exact", "contam. exact"), ("contaminated_ngram", "contam. 13-gram"),
          ("contaminated_near", "contam. near"), ("clean", "clean"), ("sampled", "sampled"),
          ("reward_unscoreable", "ref unscoreable"), ("reward_unparseable", "ref unparseable"),
          ("reward_too_lenient", "ref too lenient"),
          ("reward_error", "ref error"), ("pool", "pool")]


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
          f"- model: `{cfg['model']}`",
          f"- sampling: temperature {s['temperature']}, top_p {s['top_p']}, answers up to {s['max_tokens']} tokens "
          f"(cut-off answers score 0), chat template {cfg['prompt']['chat_template_kwargs']}",
          f"- instruction: `{cfg['prompt']['instruction'].strip()}`",
          f"- target run: groups of {g} answers; stage A {cfg['stage_a']['n']} answers per problem, stage B "
          f"{cfg['stage_b']['n']} more; learnable band {cfg['stage_b']['band']}", ""]

    ps = wd / "pool_stats.json"
    if ps.exists():
        st = json.loads(ps.read_text())
        L += ["## Funnel per source", "",
              "Counts drop out left to right; `pool` is what stage A measures.", ""]
        cols = [k for k, _ in FUNNEL if any(v.get(k) for v in st["sources"].values())]
        names = dict(FUNNEL)
        L += _table(["source"] + [names[c] for c in cols],
                    [[n] + [v.get(c, 0) for c in cols] for n, v in st["sources"].items()])
        bad = {k: v for k, v in st["evalsets"].items() if "error" in v}
        ok = {k: v["problems"] for k, v in st["evalsets"].items() if "error" not in v}
        L += ["", f"Decontaminated against: {', '.join(f'{k} ({v})' for k, v in ok.items()) or 'nothing'}."]
        if bad:
            L += ["", "**Not checked (failed to load):** " + "; ".join(f"{k}: {v['error']}" for k, v in bad.items())]
        L += ["", "Reference answer types per source (before filtering):", ""]
        types = sorted({t for v in st["answer_types"].values() for t in v})
        L += _table(["source"] + types, [[n] + [v.get(t, 0) for t in types] for n, v in st["answer_types"].items()])
        ex = wd / "pool_dropped_examples.jsonl.gz"
        if ex.exists():
            rows = [r for r in read_jsonl_gz(ex) if r["reason"].startswith("reward_")]
            if rows:
                L += ["", "References the reward fails (examples; worth a look, they may point at a reward bug):", ""]
                for r in rows[:12]:
                    L.append(f"- {r['source']} `{r['reason']}` answer `{r['answer']}` {r['detail']}: "
                             f"{r['problem'][:160]!r}")
        L.append("")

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
        tot_n = max(sum(e["n"] for e in est), 1)
        L += [f"Over all answers: {sum(e['possible_misses'] for e in est) / tot_n:.1%} possible reward misses, "
              f"{sum(e['score_errors'] for e in est) / tot_n:.2%} reward errors, "
              f"{sum(e['right_unboxed'] for e in est) / tot_n:.1%} scored right without a \\boxed{{}} answer.", ""]
        examples = _miss_examples(cfg, [e["uid"] for e in est if e["possible_misses"]][:200], 8)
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

    for sj in sorted(sd.glob("scaling_C*.json"), key=lambda f: int(f.stem[9:]) if f.stem[9:].isdigit() else 0):
        from .scaling import table_lines

        st = json.loads(sj.read_text())
        L += [f"## Group size (top-up to {st['answers']} answers)", "",
              "How the learning signal changes with the number of answers per problem G. Measured: from the "
              f"{st['answers']} answers per problem, exact for every G up to that. Model: what the pipeline predicted "
              "from stages A/B only (the selection was made for G = "
              f"{cfg['target']['group_size']}).", ""] + table_lines(st) + [""]
    comp = []
    from .measure import all_stages

    for stage in all_stages(cfg):
        tp = stage_dir(cfg, stage) / "throughput.jsonl"
        if tp.exists():
            recs = [json.loads(line) for line in open(tp) if line.strip()]
            secs = sum(r["total_s"] for r in recs)
            ans = sum(r["answers"] for r in recs)
            tok = sum(r["tokens"] for r in recs)
            comp.append([stage, ans, f"{tok / 1e6:.1f}M", f"{secs / 3600:.1f}", f"{ans / max(secs, 1) * 3600:.0f}",
                         f"{tok / max(sum(r['gen_s'] for r in recs), 1):.0f}", "yes" if any(r.get("fake") for r in recs) else ""])
    if comp:
        L += ["## Compute", ""] + _table(["stage", "answers", "tokens", "node-hours", "answers/h/node",
                                          "tokens/s", "fake"], comp) + [""]
    return "\n".join(L)


def _miss_examples(cfg, uids, k):
    pool = {r["extra_info"]["uid"]: r for r in read_parquet(workdir(cfg) / "pool.parquet")}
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
    print(text)
    print(f"\nwrote {path}")
