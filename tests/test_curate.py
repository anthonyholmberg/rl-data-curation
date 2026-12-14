"""End-to-end test of the curation pipeline without a GPU or network: made-up sources (local files), the
real grpo/reward.py, and curate.measure.FakeGenerator in place of vLLM. Checks every stage and the cases that
matter: duplicates, contamination, answer types, unscoreable references, interrupted measurement + resume
with a different shard count, stage B planning, posteriors, selection constraints, report, test sets.

Run in the site's runtime from the repo root (CPU only, ~1 min):
    bin/curate run python3 tests/test_curate.py
Without verl installed (e.g. a laptop), with the stand-in in tests/stubs:
    PYTHONPATH=tests/stubs python3 tests/test_curate.py
"""
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from curate import answers, comparison, config, estimate, measure, pool, report, select  # noqa: E402
from curate.common import read_parquet, write_parquet  # noqa: E402

WORDS = ("apple river train garden window circle number market farmer basket yellow quickly painted triangle "
         "village teacher student bridge mountain lantern violin copper silver orange forest castle engine "
         "harbor pencil rocket meadow candle tunnel planet island marble ladder wizard dragon kettle mirror "
         "saddle feather compass glacier canyon velvet trumpet").split()


def problem(rng, extra=""):
    words = " ".join(rng.choice(WORDS) for _ in range(rng.randint(18, 30)))
    return f"A {words} has {rng.randint(2, 99)} items and gets {rng.randint(2, 99)} more. {extra}How many in total?"


def make_data(tmp: Path):
    rng = random.Random(1)
    evals = [problem(rng) for _ in range(30)]
    write_parquet([{"question": q} for q in evals], tmp / "eval.parquet")
    # source 1: integer answers, a level label; duplicates, contamination and bad answers mixed in
    s1 = []
    for i in range(400):
        s1.append({"q": problem(rng), "a": str(rng.randint(1, 500)), "level": f"Level {1 + i % 5}", "keep": "yes"})
    s1 += [dict(s1[i]) for i in range(10)]                                        # 10 exact duplicates
    s1 += [{"q": s1[i]["q"].replace("How many", "how many altogether,"), "a": s1[i]["a"], "level": "Level 1",
            "keep": "yes"} for i in range(10, 20)]                                  # 10 near duplicates
    s1 += [{"q": evals[i], "a": "5", "level": "Level 2", "keep": "yes"} for i in range(5)]               # exact
    s1 += [{"q": "Note: " + evals[i] + " Answer briefly.", "a": "5", "level": "Level 2", "keep": "yes"}
           for i in range(5, 10)]                                                   # shares 13-grams
    s1 += [{"q": problem(rng), "a": a, "level": "Level 3", "keep": "yes"}
           for a in ["B", "(C)", "Yes", "proof", "2 or 3", "Monday", "", "1, 2, 5"]]  # answer types out
    s1 += [{"q": problem(rng, "As shown in the figure, "), "a": "7", "level": "Level 3", "keep": "yes"}]
    s1 += [{"q": problem(rng), "a": "9", "level": "Level 3", "keep": "no"} for _ in range(4)]   # where filter
    s1 += [{"q": problem(rng), "a": "\\frac{1}{", "level": "Level 4", "keep": "yes"}]           # unparseable
    s1 += [{"q": problem(rng), "a": "66_7", "level": "Level 4", "keep": "yes"}]                 # base number
    with open(tmp / "s1.jsonl", "w") as f:
        for r in s1:
            f.write(json.dumps(r) + "\n")
    # source 2: fractions and closed forms, a "k/8" solve rate, the answer inside a solution's \boxed{}
    s2 = [{"problem": problem(rng), "solution": f"We compute ... so \\boxed{{{a}}}.", "rate": f"{rng.randint(0, 8)}/8"}
          for a in (["\\frac{3}{4}", "2\\sqrt{3}", "\\frac{\\pi}{6}", "-\\frac{1}{2}", "0.75"] * 40)]
    s2.append({"problem": s1[30]["q"], "solution": "\\boxed{1}", "rate": "1/8"})     # cross-source duplicate
    write_parquet(s2, tmp / "s2.parquet")
    # a test set in the source format
    write_parquet([{"q": q, "a": "12"} for q in evals[:20]], tmp / "val.parquet")
    return evals


def make_config(tmp: Path) -> dict:
    cfg = {
        "name": "test", "workdir": str(tmp / "work"), "source_cache": str(tmp / "cache"), "model": str(tmp / "fake-model"),
        "sources": [
            {"name": "s1", "kind": "json", "path": str(tmp / "s1.jsonl"), "problem": "q", "answer": "a",
             "meta": ["level"], "difficulty": {"field": "level", "kind": "level"}, "where": {"keep": "yes"},
             "max_problems": 0, "strata": 5},   # all, so the unscoreable reference reaches the audit
            {"name": "s2", "kind": "parquet", "path": str(tmp / "s2.parquet"), "problem": "problem",
             "answer": "solution", "answer_from": "boxed", "meta": ["rate"],
             "difficulty": {"field": "rate", "kind": "solve_rate"}, "max_problems": 150, "strata": 3},
        ],
        "decontaminate": {"evalsets": [
            {"name": "local_eval", "kind": "parquet", "path": str(tmp / "eval.parquet"), "split": "train",
             "fields": ["question"]},
            {"name": "missing_eval", "kind": "parquet", "path": str(tmp / "nope.parquet"), "split": "train"}]},
        "answers": {"audit_workers": 4},
        "stage_a": {"n": 4},
        "stage_b": {"n": 8, "min_band_prob": 0.25},
        "select": {"target_size": 120, "heldout_size": 20, "max_source_share": 0.7},
        "measure": {"chunk_problems": 40, "shard_problems": 100},
        "test_sets": {"per_set": 10, "sets": [
            {"name": "valset", "kind": "parquet", "path": str(tmp / "val.parquet"), "split": "train",
             "problem": "q", "answer": "a", "verifier": "gsm8k"}]},
    }
    path = tmp / "test.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return config.load(path)


def check(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        check.failures += 1


check.failures = 0


def main():
    tmp = Path(tempfile.mkdtemp(prefix="curate-test-"))
    try:
        make_data(tmp)
        cfg = make_config(tmp)
        wd = config.workdir(cfg)      # the model's folder: measurements, estimates, selection
        pd = config.pooldir(cfg)      # the campaign's folder: the pool
        check(wd == pd / "fake-model", f"per-model folder ({wd})")

        # ---- pool
        st = pool.build(cfg)
        s1, s2 = st["sources"]["s1"], st["sources"]["s2"]
        check(s1["filtered_out"] == 4, f"where filter dropped 4 rows ({s1['filtered_out']})")
        check(s1.get("dup_exact", 0) >= 10, f"exact duplicates found ({s1.get('dup_exact')})")
        check(s1.get("dup_near", 0) >= 8, f"near duplicates found ({s1.get('dup_near')} of 10)")
        check(s2.get("dup_exact", 0) + s2.get("dup_near", 0) >= 1, "cross-source duplicate dropped from the later source")
        cont = sum(s1.get(k, 0) for k in ("contaminated_exact", "contaminated_ngram", "contaminated_near"))
        check(cont == 10, f"10 contaminated problems dropped ({cont})")
        check(s1.get("answer_type_out", 0) == 8 and s1["no_answer"] == 1,
              f"8 references of disallowed types and 1 empty one dropped ({s1.get('answer_type_out')}, {s1['no_answer']})")
        check(s1.get("needs_figure", 0) == 1, "figure problem dropped")
        check(s1.get("reward_unparseable", 0) == 1, f"unparseable reference caught by the reward audit ({s1})")
        check("error" in st["evalsets"]["missing_eval"], "a missing evaluation set is reported, not fatal")
        check(s1["pool"] == 400 and s2["pool"] == 150, f"pool sizes 400 + 150 ({s1['pool']}, {s2['pool']})")
        rows = read_parquet(pd / "pool.parquet")
        lv = [json.loads(r["extra_info"]["meta"])["level"] for r in rows if r["data_source"] == "s1"]
        check(min(lv.count(f"Level {i}") for i in range(1, 6)) >= 70, "s1 keeps all 5 levels")
        from curate.sources import stratified_sample
        cands = [{"difficulty": (i % 5) / 4 if i < 900 else 0.0} for i in range(1000)]   # bin 0 overfull
        pick = stratified_sample(cands, 100, 5, 0)
        per = [sum(min(int(c["difficulty"] * 5), 4) == b for c in pick) for b in range(5)]
        check(len(pick) == 100 and per == [20] * 5, f"stratified sample: even over difficulty bins ({per})")
        check(set(rows[0]["extra_info"]) == {"verifier", "split", "index", "uid", "source", "meta", "verifier_kwargs"}, "row schema")

        # ---- stage A, interrupted: shard 0 of 3 runs (in chunks, the fallback), then a streaming task is killed
        # half-way, then the rest with one shard
        cfg["measure"]["mode"] = "chunks"
        measure.run(cfg, "A", 0, 3, fake=True)
        n_first = len(measure.done_uids(cfg, "A"))
        check(175 <= n_first <= 192, f"shard 0 of 3 measured a third ({n_first})")
        cfg["measure"]["mode"], cfg["measure"]["flush_seconds"] = "stream", 0   # save after every problem
        original = measure.FakeGenerator.stream

        def killed_after_100(self, items, on_done, tick, refs=None):
            done_here = []

            def on_done_counting(uid, answers):
                on_done(uid, answers)
                done_here.append(uid)
                if len(done_here) == 100:
                    import time
                    time.sleep(3)   # minutes pass on a GPU: scoring catches up, the periodic save runs ...
                    tick()
                    raise KeyboardInterrupt   # ... then scancel, in the middle of the stream
            original(self, items, on_done_counting, tick, refs)

        measure.FakeGenerator.stream = killed_after_100
        try:
            measure.run(cfg, "A", 0, 1, fake=True)
        except KeyboardInterrupt:
            pass
        measure.FakeGenerator.stream = original
        n_killed = len(measure.done_uids(cfg, "A")) - n_first
        check(95 <= n_killed <= 100, f"a task killed mid-stream kept the problems it had saved ({n_killed} of 100)")
        measure.run(cfg, "A", 0, 1, fake=True)
        check(len(measure.done_uids(cfg, "A")) == 550, "resume with another shard count measured only the rest")
        recs = [r for f in measure.chunk_files(cfg, "A") for r in measure.read_jsonl_gz(f)]
        check(len(recs) == 550 and all(a["score"] is not None for r in recs for a in r["answers"]),
              "every problem saved once, every answer scored")
        files_before = len(measure.chunk_files(cfg, "A"))
        measure.run(cfg, "A", 0, 1, fake=True)
        check(len(measure.chunk_files(cfg, "A")) == files_before, "a third submission measures nothing")
        measure.status(cfg)

        # ---- plan B, stage B
        plan = estimate.plan_b(cfg)
        ra = {e["uid"]: e for e in read_parquet(wd / "estimates_A.parquet")}
        mixed = [u for u, e in ra.items() if 0 < e["right_a"] < e["n_a"] and e["status"] == "ok"]
        planned = {p["uid"] for p in plan}
        check(all(u in planned for u in mixed), "every mixed stage-A problem goes to stage B")
        allright = [u for u, e in ra.items() if e["right_a"] == e["n_a"]]
        check(sum(u in planned for u in allright) < 0.5 * max(len(allright), 1), "most all-right problems skip stage B")
        def unsupported(self, *args, **kwargs):
            raise measure.StreamUnsupported("simulated older vLLM")

        measure.FakeGenerator.stream = unsupported
        measure.run(cfg, "B", 0, 2, fake=True)   # falls back to chunks
        measure.FakeGenerator.stream = original
        check(len(measure.done_uids(cfg, "B")) >= 0.45 * len(plan), "stage B shard 0 measured in chunks after the fallback")
        measure.run(cfg, "B", 1, 2, fake=True)
        check(len(measure.done_uids(cfg, "B")) == len(plan), "stage B complete")

        # ---- estimate: posteriors track the fake generator's true pass rates
        est = estimate.estimate(cfg)
        both = [e for e in est if e["n"] >= 12 and e["status"] == "ok"]
        err = sum(abs(e["mean"] - measure.FakeGenerator.true_rate(e["uid"]) * 0.97) for e in both) / len(both)
        check(err < 0.15, f"posterior means near the true pass rates (mean abs error {err:.3f} over {len(both)})")
        check(all(0 <= e["signal"] <= 1 for e in est), "signal in [0, 1]")
        check(any(e["hash_format"] for e in est), "#### answers counted")
        m, band, sig = estimate.posterior(1.0, 1.0, 8, 16, 0.05, 0.9, 8)
        check(abs(m - 9 / 18) < 0.01 and band > 0.95 and 0.9 < sig <= 1, f"posterior(8 of 16, flat prior) {m:.3f} {band:.3f} {sig:.3f}")
        a, b = estimate.fit_prior([(0, 4)] * 50 + [(4, 4)] * 50)
        check(a < 1 and b < 1, f"U-shaped stage A gives a U-shaped prior (a={a:.2f}, b={b:.2f})")

        # ---- select
        sel = select.select(cfg)
        train = read_parquet(wd / "train.parquet")
        held = read_parquet(wd / "heldout.parquet")
        base = read_parquet(wd / "random_baseline.parquet")
        tu, hu = {r["extra_info"]["uid"] for r in train}, {r["extra_info"]["uid"] for r in held}
        check(len(train) == 120 and len(held) == 20 and len(base) == 120, f"sizes ({len(train)}, {len(held)}, {len(base)})")
        check(not tu & hu, "held-out problems are not in the training set")
        check(not hu & {r["extra_info"]["uid"] for r in base}, "held-out problems are not in the random baseline")
        estd = {e["uid"]: e for e in est}
        check(all(estd[u]["status"] == "ok" and 0.05 <= estd[u]["mean"] <= 0.9 for u in tu), "training set: audit ok, in band")
        share = max(sel["train_by_source"].values()) / len(train)
        check(share <= 0.7 + 1e-9, f"source cap respected ({share:.2f})")
        em = sel["expected_mixed"]
        check(em["train"] > em["random_baseline"], f"selection has more signal than random ({em['train']:.2f} vs {em['random_baseline']:.2f})")
        check(set(train[0]) == set(held[0]) == set(base[0]) and set(train[0]["extra_info"]) == set(held[0]["extra_info"]),
              "train / heldout / baseline share one schema")

        # ---- group-size scaling: top a sample up to 16 answers, then 24 (reusing the sample)
        from curate import scaling as S
        w, m, r = S.group_shares(4, 1, 2)
        check((w, m, r) == (0.5, 0.5, 0.0), f"group shares, 1 right of 4, groups of 2 ({w}, {m}, {r})")
        check(S.group_shares(32, 0, 8) == (1.0, 0.0, 0.0) and S.group_shares(32, 32, 8) == (0.0, 0.0, 1.0),
              "group shares at the extremes")
        cfg["scaling"] = {"sample_size": 120, "answers": 16, "group_sizes": [1, 2, 4, 8, 16, 32]}
        plan16 = S.plan_c(cfg)
        srcs = {p["source"] for p in plan16}
        check(110 <= len(plan16) <= 125 and srcs == {"s1", "s2"}, f"scaling sample spread over sources ({len(plan16)}, {srcs})")
        check(all(p["n"] in (16 - 4, 16 - 12) for p in plan16), "top-up reuses the 4 or 12 answers measured before")
        measure.run(cfg, "C16", 0, 1, fake=True)
        sc16 = S.scaling(cfg)
        passes = [sc16["overall"][g]["pass"] for g in sc16["group_sizes"]]
        check(sc16["group_sizes"] == [1, 2, 4, 8, 16], "group sizes up to the top-up's answers")
        check(all(b >= a - 1e-12 for a, b in zip(passes, passes[1:])), f"pass@G grows with G ({[round(x, 2) for x in passes]})")
        check(0.15 < sc16["never_solved"] < 0.45, f"never solved near the fake model's 30% ({sc16['never_solved']:.2f})")
        mixed = [sc16["overall"][g]["mixed"] for g in sc16["group_sizes"]]
        check(mixed[0] == 0 and all(0 <= x <= 1 for x in mixed), "a group of 1 is never mixed; shares in [0, 1]")
        plan24 = S.plan_c(cfg, answers=24)
        check({p["uid"] for p in plan24} == {p["uid"] for p in plan16} and all(p["n"] == 8 for p in plan24),
              "a larger top-up reuses the sample and adds only the missing answers")
        measure.run(cfg, "C24", 0, 1, fake=True)
        sc24 = S.scaling(cfg, answers=24)
        check(sc24["group_sizes"][-1] == 16 and sc24["never_solved"] <= sc16["never_solved"] + 1e-12,
              "more answers never raise the never-solved share")
        check(measure.all_stages(cfg) == ["A", "B", "C16", "C24"], f"stages listed ({measure.all_stages(cfg)})")

        # ---- rescore keeps scores when the reward is unchanged
        measure.rescore(cfg, "B")
        check(not any("score_prev" in a for f in measure.chunk_files(cfg, "B") for r in measure.read_jsonl_gz(f)
                      for a in r["answers"]), "rescore with the same reward changes nothing")

        # ---- report, test sets, compare
        text = report.build(cfg)
        for section in ("## Funnel per source", "## Pass rates (stage A)", "## Reward audit", "## Stage B",
                        "## Selection", "## Compute", "missing_eval", "## Group size (top-up to 16 answers)",
                        "## Group size (top-up to 24 answers)"):
            check(section in text, f"report has {section!r}")
        paths = comparison.write_test_sets(cfg)
        vrows = [read_parquet(p) for p in paths]
        check(all(set(v[0]["extra_info"]) == set(train[0]["extra_info"]) for v in vrows), "test sets share the schema")
        big = comparison.write_test_sets(cfg, out=str(tmp / "val_leonardo"), per_set=15)
        check([len(read_parquet(p)) for p in big] == [15, 15] and all(str(p).startswith(str(tmp / "val_leonardo")) for p in big)
              and len(read_parquet(paths[0])) == 10, "test-sets --out/--per-set writes elsewhere, leaves the default files")
        logs = tmp / "logs"
        (logs / "cur-test-curated/rollouts").mkdir(parents=True)
        with open(logs / "cur-test-curated/rollouts/1.jsonl", "w") as f:
            for g in range(4):
                for k in range(8):
                    f.write(json.dumps({"input": f"p{g}", "score": float(k < g * 2)}) + "\n")
        (logs / "cur-test-curated/training.log").write_text(
            "(TaskRunner pid=1) step:20 - val-core/heldout/reward/mean@4:0.41 - val-core/math500/reward/mean@4:0.30\n")
        comparison.compare(["cur-test-curated"], cfg, logs_dir=logs)
        check(comparison.test_rounds(logs / "cur-test-curated/training.log") == {"20": {"heldout": 0.41, "math500": 0.30}},
              "test scores parsed from training.log")

        # ---- a selection variant from the same measurements: base config, own folder, neutral held-out
        (tmp / "test_g16.yaml").write_text(yaml.safe_dump({
            "base": "test.yaml", "target": {"group_size": 16},
            "select": {"variant": "g16", "band": [0.03, 0.95], "heldout_size": 20, "heldout_pool_size": 15}}))
        vcfg = config.load(tmp / "test_g16.yaml")
        for bad, why in (({"base": "test.yaml", "validation": {"per_set": 3}}, "old key"),
                         ({"base": "test.yaml", "selct": {}}, "typo")):
            (tmp / "bad.yaml").write_text(yaml.safe_dump(bad))
            try:
                config.load(tmp / "bad.yaml")
                check(False, f"config with {why} refused")
            except SystemExit as e:
                check("test_sets" in str(e) or "unknown" in str(e), f"config with {why} refused: {e}")
        vcfg["scaling"] = cfg["scaling"]
        vd = config.seldir(vcfg)
        check(vcfg["name"] == "test" and len(vcfg["sources"]) == 2 and vcfg["target"]["group_size"] == 16
              and vcfg["select"]["max_source_share"] == 0.7, "a config with base: inherits everything it doesn't set")
        check(vd == wd / "selections" / "g16" and config.label(vcfg) == "test-fake-model-g16", f"variant folder and label ({vd})")
        before = (wd / "train.parquet").read_bytes()
        vest = estimate.estimate(vcfg, quiet=True)
        vsel = select.select(vcfg)
        check((wd / "train.parquet").read_bytes() == before and (vd / "train.parquet").exists()
              and (vd / "estimates.parquet").exists(), "the variant's estimates and selection leave the campaign's alone")
        sig8 = {e["uid"]: e["signal"] for e in est}
        check(sum(e["signal"] for e in vest) > sum(sig8.values()), "learning signal at G = 16 above G = 8")
        vt = {r["extra_info"]["uid"] for r in read_parquet(vd / "train.parquet")}
        vh = {r["extra_info"]["uid"] for r in read_parquet(vd / "heldout.parquet")}
        vp = {r["extra_info"]["uid"] for r in read_parquet(vd / "heldout_pool.parquet")}
        vb = {r["extra_info"]["uid"] for r in read_parquet(vd / "random_baseline.parquet")}
        check(len(vp) == 15 and vsel["heldout_pool"] == 15 and not vp & (vt | vh | vb),
              "neutral held-out: 15 problems, in neither training file nor the other held-out set")
        vpaths = comparison.write_test_sets(vcfg)
        check([p.name for p in vpaths] == ["heldout.parquet", "heldout_pool.parquet", "valset.parquet"]
              and all(p.parent == vd / "test_sets" for p in vpaths), f"variant test sets ({vpaths})")
        vsc = S.scaling(vcfg, answers=16)
        ms = vsc.get("measured_selection") or {}
        check(ms.get("problems", 0) > 0 and ms["answers_used"] == 4 and set(ms["groups"]) == {1, 2, 4},
              f"selection measured from top-up answers only, G up to the fewest of them ({ms.get('problems')}, {ms.get('answers_used')})")
        mb = vsc.get("measured_random_baseline") or {}
        check(mb.get("problems", 0) > 0 and mb["answers_used"] == 16, "random baseline measured from all its answers")
        check((vd / "scaling_C16.json").exists(), "variant scaling results in the variant's folder")
        vtext = report.build(vcfg)
        check("test-fake-model-g16" in vtext and "Measured on the selection" in vtext and "neutral" in vtext,
              "variant report: label, measured selection, neutral held-out")

        # ---- answer audit helpers
        check(answers.possible_miss("so the answer is 42", "42"), "possible miss: last number equals the reference")
        check(not answers.possible_miss("we get 41", "42"), "no possible miss for a different number")
        check(not answers.possible_miss("So we get \\boxed{3 + 3}.", "3"), "no possible miss when the boxed answer differs")
        # found in the smoke campaign's DeepMath references (Dec 2026)
        types = {"\\left( -\\infty, -\\frac{1}{4} \\right) \\cup (2, \\infty)": "tuple_or_interval", "\\min(m, n)": "expression",
                 "7, -2, \\text{ and } -5": "multi", "1{,}250": "integer", "1204_9": "base_number", "Yes": "yes_no"}
        got = {k: answers.answer_type(k) for k in types}
        check(got == types, f"answer types of smoke-campaign references ({got})")
        check(answers._perturb("\\infty", "closed_form") == "-\\infty", "wrong answer for \\infty is -\\infty, not \\infty + 1")
        # math_v1's reward_suspect problems were mostly multi-part questions (Dec 2026)
        check(answers.several_answers("**Final Answer**\n1. \\boxed{24}  \n2. \\boxed{150}"), "two different boxed answers seen")
        check(not answers.several_answers("so \\boxed{[2, 12)}.\n\n\\boxed{[2,12)}"), "the same answer boxed twice is one answer")
        check(answers.all_boxed("\\boxed{\\frac{1}{2}} and \\boxed{3}") == ["\\frac{1}{2}", "3"], "all_boxed")
        multi = [{"score": 0.0, "cut_off": False, "tokens": 100, "text": f"a) \\boxed{{{i}}} b) \\boxed{{48}}"} for i in range(4)]
        check(estimate._problem_audit(multi, "48")["several_answers"] == 4, "multi-part answers counted per problem")
        # found in math_v1's DeepScaleR references (Dec 2026)
        cleaned = {"\\[ k = 86 \\]": "86", "$\\boxed{ \\frac{1}{667}} .$": "\\frac{1}{667}", "\\[ 10^5 \\]": "10^5",
                   "\\$1,250": "\\$1,250", "y = 2x + 1": "y = 2x + 1", "\\boxed{1} and \\boxed{2}": "\\boxed{1} and \\boxed{2}"}
        got = {k: answers.clean_reference(k) for k in cleaned}
        check(got == cleaned, f"reference wrappers removed, answers kept ({got})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{check.failures} failure(s)")
    raise SystemExit(1 if check.failures else 0)


if __name__ == "__main__":
    main()
