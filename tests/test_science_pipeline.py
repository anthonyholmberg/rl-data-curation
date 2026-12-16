"""The science pipeline end to end on made-up datasets (tests/science_fixtures.py), with the fake generator: pool
(answer kinds, multiple-choice options from a column and from the question text, numeric options turned open,
figure and contamination filters, the reference audit with its unit check), frozen pool re-rendering, stages A and B
scored by grpo/reward.py's science and mcqa verifiers, estimate (science audit, chance correction), selection,
report, summary and compare-models. No GPU, no downloads.

    python tests/test_science_pipeline.py          (PYTHONPATH=tests/stubs where verl isn't installed)
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import yaml  # noqa: E402

import science_fixtures  # noqa: E402

FAILS = 0


def check(ok, msg):
    global FAILS
    print(("OK   " if ok else "FAIL ") + msg)
    FAILS += not ok


def make_config(tmp: Path) -> Path:
    cfg = {
        "name": "scit", "workdir": str(tmp / "work/{name}"), "source_cache": str(tmp / "cache"),
        "model": str(tmp / "fake-model"),
        "sources": [
            {"name": "webinstruct", "kind": "json", "path": str(tmp / "webinstruct.jsonl"), "problem": "question",
             "answer": "answer", "verifier": "science", "meta": ["category", "difficulty"],
             "where": {"category": {"in": ["Physics", "Chemistry"]}, "answer_type": {"not_in": ["Multiple Choice"]}},
             "difficulty": {"field": "difficulty",
                            "map": {"Junior High School": 1, "Senior High School": 2, "University": 3, "PhD": 4}}},
            {"name": "wildsci", "kind": "parquet", "path": str(tmp / "wildsci.parquet"), "problem": "question",
             "options": "options", "answer": "answer", "verifier": "mcqa", "meta": ["discipline"],
             "where": {"voting_type": {"in": ["all_aligned", "majority_aligned"]}}},
            {"name": "wi_mc", "kind": "json", "path": str(tmp / "webinstruct.jsonl"), "problem": "question",
             "answer": "answer", "verifier": "mcqa", "where": {"answer_type": "Multiple Choice"}},
            {"name": "openscience", "kind": "json", "path": str(tmp / "openscience.jsonl"), "problem": "input",
             "answer": "output", "answer_from": "boxed", "verifier": "mcqa", "science": {"mc": {"to_open": True}}}],
        "decontaminate": {"evalsets": [{"name": "ev", "kind": "json", "path": str(tmp / "evals.jsonl"), "split": "train",
                                        "fields": ["question"]}]},
        "stage_a": {"n": 4}, "stage_b": {"n": 8, "min_band_prob": 0.2},
        "select": {"target_size": 20, "heldout_size": 4, "max_source_share": 0.6},
        "measure": {"shard_problems": 100}}
    path = tmp / "scit.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    from curate import config, estimate, measure, pool, report, select
    from curate.common import load_scorer, read_parquet
    from curate.estimate import posterior, posterior_chance
    from curate.summary import compare_models

    tmp = Path(tempfile.mkdtemp(prefix="curate-science-test-"))
    try:
        fx = science_fixtures.write(tmp)
        path = make_config(tmp)
        cfg = config.load(path, site="local")

        # ---- pool
        stats = pool.build(cfg)
        st, types = stats["sources"], stats["answer_types"]
        w, ws, os_ = st["webinstruct"], st["wildsci"], st["openscience"]
        check((w["loaded"], w["filtered_out"], w["needs_figure"]) == (58, 12, 1),
              f"WebInstruct: multiple choice and other categories filtered, the figure question dropped ({w})")
        check(types["webinstruct"] == {"number_unit": 33, "number": 3, "number_other_unit": 1, "expression": 1,
                                       "formula": 2, "equation": 1, "text": 2, "multi": 1, "yes_no": 1},
              f"answer kinds: formulas, an equation, words, two values, an image, yes/no told apart ({types['webinstruct']})")
        check(w["answer_type_out"] == 7 and w["contaminated_exact"] == 1 and w["pool"] == 37,
              "dropped kinds and the copied eval question out: 37 in the pool (a reference of 0 kept)")
        check(w.get("escapes_repaired") == 1, f"a tab that was \\t repaired ({w.get('escapes_repaired')})")
        check(w.get("audit_unit_ok") == 30 and not w.get("audit_unit_fails"),
              f"unit check: every reference with a unit scores 1 rewritten in SI base units ({w.get('audit_unit_ok')})")
        check((ws["filtered_out"], ws["mc_options_count"], ws["mc_answer_not_option"], ws["mc_multi_select"], ws["pool"])
              == (1, 1, 1, 1, 11), f"WildSci: voting filter, 3 options, answer K, select-all dropped ({ws})")
        mc = st["wi_mc"]
        check((mc["loaded"], mc["filtered_out"], mc["mc_no_options"], mc["mc_multi_select"], mc["mc_options_count"], mc["pool"])
              == (58, 48, 1, 1, 1, 7) and types["wi_mc"] == {"mc4": 6, "mc5": 1},
              f"WebInstruct multiple choice: labels alone and out of order, {{eq}} markup, inline A), bullets read; "
              f"no options, several letters, 3 options dropped ({mc}, {types['wi_mc']})")
        check(types["openscience"] == {"mc4": 11, "mc_open": 5} and os_["pool"] == 16,
              f"OpenScience: numeric options turned open unless the question points at them ({types['openscience']})")

        rows = read_parquet(config.pooldir(cfg) / "pool.parquet")
        by = {}
        for r in rows:
            by.setdefault((r["data_source"], r["extra_info"]["verifier"]), []).append(r)
        instr = cfg["science"]["instructions"]
        check(all(r["prompt"][0]["content"].startswith(instr["open"]) for k, rs in by.items() if k[1] == "science" for r in rs)
              and all(r["prompt"][0]["content"].startswith(instr["mc"]) for k, rs in by.items() if k[1] == "mcqa" for r in rs),
              "open and multiple-choice instructions by verifier")
        check(all(r["ability"] == "science" for r in rows), "ability science")
        check(not any("{eq}" in r["prompt"][0]["content"] or "{eq}" in r["reward_model"]["ground_truth"] for r in rows)
              and any("radius $R$ of the orbit" in r["prompt"][0]["content"] for r in rows),
              "{eq} markup turned into $...$ in questions and removed from references")
        orifice = next(r for r in rows if "orifice" in r["prompt"][0]["content"])
        check("5 \\times 10^3 Pa" in orifice["prompt"][0]["content"] and orifice["reward_model"]["ground_truth"] == "9.35\\text{ L/s}",
              "\\times and \\text put back in the question and the reference")
        humans = next(r for r in rows if "modern humans" in r["prompt"][0]["content"])
        check(humans["reward_model"]["ground_truth"] == "D" and "\nD. Homo sapiens" in humans["prompt"][0]["content"],
              "options out of order: each letter keeps its text, written A-D")
        wrow = by["wildsci", "mcqa"][0]
        kw = json.loads(wrow["extra_info"]["verifier_kwargs"])
        check(kw["options"] == 10 and kw["output_regex"] == cfg["science"]["mc"]["output_regex"]
              and "\nA. mechanism a of" in wrow["prompt"][0]["content"] and "\nJ. mechanism j of" in wrow["prompt"][0]["content"],
              "options from a column written under the question; letter regex and option count in the row")
        orow = by["openscience", "mcqa"][0]
        check(json.loads(orow["extra_info"]["verifier_kwargs"])["options"] == 4 and "\nA. " in orow["prompt"][0]["content"]
              and "\nA: " not in orow["prompt"][0]["content"] and orow["reward_model"]["ground_truth"] in "ABCD",
              "options in the question text counted and written in the common format; the letter read from the "
              "solution's \\boxed{}")
        check(any("process which continues on the next line" in r["prompt"][0]["content"] for r in by["openscience", "mcqa"]),
              "an option running onto a second line is read whole")
        opened = by["openscience", "science"]
        check(len(opened) == 5 and all(r["reward_model"]["ground_truth"].endswith(" J") and "\nA:" not in r["prompt"][0]["content"]
                                       for r in opened), "converted questions: options gone, the right option's value is the reference")
        check(json.loads(by["webinstruct", "science"][0]["extra_info"]["verifier_kwargs"]) ==
              {"rel_tol": 0.02, "round_tol": True, "max_round_tol": 0.05, "units": "convert"},
              "the science reward settings travel in the row")

        # the reward on pool rows
        score = load_scorer()
        good = bad = 0
        for r in rows:
            ref, ex = r["reward_model"]["ground_truth"], r["extra_info"]
            if ex["verifier"] == "mcqa":
                good += score("x", f"\\boxed{{{ref}}}", ref, ex)["score"] == 1
                other = "A" if ref != "A" else "B"
                bad += score("x", f"\\boxed{{{other}}}", ref, ex)["score"] == 1
            else:
                good += score("x", f"So \\boxed{{{ref}}}.", ref, ex)["score"] == 1
        check(good == len(rows) and bad == 0, f"reward on pool rows: every reference right, other letters wrong ({good}/{len(rows)})")
        r = next(x for x in by["webinstruct", "science"] if x["reward_model"]["ground_truth"] == "8.4 x 10-2 M")
        d = score("x", "\\boxed{84\\,\\mathrm{mM}}", "8.4 x 10-2 M", r["extra_info"])
        check(d["score"] == 1 and d["science"]["unit"] == "converted", "8.4 x 10-2 M: 84 mM is right (converted)")

        # ---- frozen pool: a new open instruction re-renders the open problems only
        fz = tmp / "frozen.parquet"
        pool.freeze(cfg, fz)
        cfg2 = config.load(path, site="local")
        cfg2["frozen_pool"] = str(fz)
        cfg2["science"]["instructions"] = dict(cfg2["science"]["instructions"], open="NEW OPEN INSTRUCTION\n\n")
        cfg2["workdir"] = str(tmp / "work2/{name}")
        pool.use_frozen(cfg2, fz)
        rows2 = {r["extra_info"]["uid"]: r for r in read_parquet(config.pooldir(cfg2) / "pool.parquet")}
        ok = True
        for r in rows:
            c, c2 = r["prompt"][0]["content"], rows2[r["extra_info"]["uid"]]["prompt"][0]["content"]
            ok &= (c2 == "NEW OPEN INSTRUCTION\n\n" + c[len(instr["open"]):]) if r["extra_info"]["verifier"] == "science" else c2 == c
        check(ok, "frozen pool: open problems re-rendered, multiple choice unchanged")

        # ---- stages A and B with the fake generator
        measure.run(cfg, "A", 0, 1, fake=True)
        recs = [x for f in measure.chunk_files(cfg, "A") for x in measure.read_jsonl_gz(f)]
        answers = [a for x in recs for a in x["answers"]]
        check(len(recs) == 71, f"stage A: 71 problems ({len(recs)})")
        sci = [a for a in answers if "science" in a]
        mc = [a for a in answers if "mcqa" in a]
        check(len(sci) + len(mc) == len(answers), "every answer carries how it was read")
        check(any(a["score"] == 1 and a["science"].get("unit") == "converted" for a in sci),
              "answers in SI base units scored right after conversion")
        check(any(a["science"].get("near_miss") for a in sci) and any(a["science"].get("unit") == "mismatch" for a in sci),
              "near misses and units of another kind recorded")
        check(any(a["mcqa"]["choice"] is None for a in mc) and all(a["score"] == 0 for a in mc if a["mcqa"]["choice"] is None),
              "multiple choice without a boxed letter scores 0, the letter is None")
        estimate.plan_b(cfg)
        measure.run(cfg, "B", 0, 1, fake=True)
        est = estimate.estimate(cfg, quiet=True)
        mce = [e for e in est if e["verifier"] == "mcqa"]
        sce = [e for e in est if e["verifier"] == "science"]
        low = [e for e in mce if e["right"] / e["n"] <= 1 / e["options"] + 0.05]
        check(all(e["mean"] <= e["mean_raw"] + 1e-9 for e in mce) and low
              and all(e["signal"] < e["signal_raw"] for e in low),
              f"chance correction: pass rates lowered; problems near chance lose their signal ({len(low)})")
        check(all(e["tol_right"] and json.loads(e["tol_right"]) for e in sce if e["answer_kind"] != "expression")
              and all(not json.loads(e["tol_right"] or "{}") for e in sce if e["answer_kind"] == "expression"),
              "tolerance counts for numeric references, none for expressions")
        check(all(json.loads(e["tol_right"])["0.1"] >= json.loads(e["tol_right"])["0.005"] for e in sce if e["answer_kind"] != "expression"),
              "more answers right at 10% than at 0.5%")
        check({e["answer_kind"] for e in est} == {"number_unit", "number", "number_other_unit", "expression", "mc10", "mc4", "mc5", "mc_open"},
              "answer kinds carried into the estimates")

        # posterior: a model at chance level has (almost) no knowledge left
        m, band, sig, mraw, sraw = posterior_chance(1.0, 1.0, 25, 100, 0.05, 0.9, 8, 0.25)
        check(m < 0.05 and sig < 0.4 < sraw, f"25 of 100 right with 4 options: q ~ 0 ({m:.3f}), signal {sig:.2f} vs raw {sraw:.2f}")
        check(abs(mraw - posterior(1.0, 1.0, 25, 100, 0.05, 0.9, 8)[0]) < 1e-9, "raw mean as the plain posterior")
        import random as _r
        from curate.report_science import spread
        g = _r.Random(3)
        same = [{"right": sum(g.random() < 0.45 for _ in range(12)), "n": 12} for _ in range(400)]
        apart = [{"right": sum(g.random() < p for _ in range(12)), "n": 12} for p in [g.choice([0.05, 0.45, 0.9]) for _ in range(400)]]
        check(spread(same) < 0.05 and spread(apart) > 0.3, f"spread: problems alike {spread(same):.3f}, apart {spread(apart):.3f}")

        cfg["select"]["require_mixed"] = True
        sel = select.select(cfg)
        check(sel["train"] == 20, f"selection of 20 ({sel['train']})")
        chosen = read_parquet(config.seldir(cfg) / "train.parquet") + read_parquet(config.seldir(cfg) / "heldout.parquet")
        metas = [json.loads(r["extra_info"]["meta"]) for r in chosen]
        check(all(0 < m["right"] < m["n"] for m in metas), "require_mixed: every chosen problem seen right and wrong")
        check(sum(sel["train_by_evidence"].values()) == 20 and "unverified_eligible" in sel, "selection: evidence counts")
        report.write(cfg)
        text = (config.seldir(cfg) / "report.md").read_text()
        for part in ("## Science: answer kinds and references", "## Science: pass rates by answer kind",
                     "## Science: tolerance", "## Science: units", "## Multiple choice: chance correction",
                     "Examples of science near misses"):
            check(part in text, f"report: {part.strip('# ')}")
        check("instruction (math)" not in text and "possible reward misses" not in text,
              "report: no math-only lines for a science campaign")
        summ = json.loads((config.seldir(cfg) / "summary.json").read_text())
        ps = summ["per_source"]
        check(set(summ["instructions"]) == {"science open", "science mc"}, f"summary.json: the instructions used ({list(summ['instructions'])})")
        check({"(kind mc10)", "(kind mc4)", "(kind number_unit)"} <= set(ps) and ps["wildsci"].get("mc_at_chance") is not None
              and ps["webinstruct"].get("sci_unit_missing") is not None, "summary.json: science metrics per source and per kind")
        cm = compare_models(cfg)
        check("multiple choice: expected mixed groups without chance correction" in cm and "(kind mc_open)" in cm,
              "compare-models shows the science metrics")

        # chance correction off: the selection sees the raw values
        cfg3 = config.load(path, site="local")
        cfg3["science"]["mc"]["chance_correction"] = False
        est3 = estimate.estimate(cfg3, quiet=True)
        check(all(abs(e["mean"] - e["mean_raw"]) < 1e-12 for e in est3 if e["verifier"] == "mcqa"),
              "chance_correction: false keeps the raw values")

        # a source with an answer format science doesn't support stops the pool
        bad = config.load(path, site="local")
        bad["sources"] = [dict(bad["sources"][0], name="wi_bad", answer_from="gsm8k")]
        bad["workdir"] = str(tmp / "work4/{name}")
        try:
            pool.build(bad)
            check(False, "answer_from gsm8k on a science source stops the pool")
        except SystemExit as e:
            check("answer_from" in str(e), "answer_from gsm8k on a science source stops the pool, saying why")
        del fx
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{FAILS} failure(s)")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    os.environ.setdefault("USER", "test")
    main()
