"""The code pipeline end to end on made-up datasets (tests/code_fixtures.py), with the fake generator: pool (tests
converted, filtered, decontaminated on statements, reference audit), frozen pool re-rendering, stages A and B
(answers run by grpo/code_runner.py through the reward), estimate (code audit), selection, report, summary and
compare-models. No GPU, no downloads.

    python tests/test_code_pipeline.py          (PYTHONPATH=tests/stubs where verl isn't installed)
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

import code_fixtures  # noqa: E402

FAILS = 0


def check(ok, msg):
    global FAILS
    print(("OK   " if ok else "FAIL ") + msg)
    FAILS += not ok


def make_config(tmp: Path) -> Path:
    cfg = {
        "name": "codet", "workdir": str(tmp / "work/{name}"), "source_cache": str(tmp / "cache"),
        "model": str(tmp / "fake-model"), "problems": {"max_chars": 6000},
        "code": {"time_limit": 2.0, "min_time": 0.5, "max_time": 3.0, "cap": 3, "total_time": 30},
        "sources": [
            {"name": "stdio", "kind": "json", "path": str(tmp / "stdio.jsonl"), "problem": "question",
             "answer_from": "tests", "verifier": "code",
             "tests": {"field": "input_output", "time_limit_field": "time_limit_ms", "time_limit_unit": "ms"},
             "gold": "solutions", "wrong": "wrong", "interactive": "interactive",
             "difficulty": {"field": "level", "map": {"EASY": 1, "MEDIUM": 2, "HARD": 3}}, "meta": ["level"],
             "code": {"time_factor": 0.5}},   # the 1 s limit x 0.5: the 3 s reference times out
            {"name": "lcb", "kind": "parquet", "path": str(tmp / "lcb.parquet"), "problem": "problem",
             "answer_from": "tests", "verifier": "code", "tests": {"field": "tests", "fn_name_field": "metadata.func_name"},
             "starter": "starter_code"},
            {"name": "leetcode", "kind": "json", "path": str(tmp / "leetcode.jsonl"), "problem": "problem_description",
             "answer_from": "tests", "verifier": "code",
             "tests": {"format": "assert", "field": "test", "entry_point_field": "entry_point", "prelude_field": "prompt",
                       "time_limit_field": "no_such_column"},   # optional and missing: a note, not an error
             "starter": "starter_code", "gold": "completion", "meta": ["completion"]},
            {"name": "lcb_fn_only", "kind": "parquet", "path": str(tmp / "lcb.parquet"), "problem": "problem",
             "answer_from": "tests", "verifier": "code", "enabled": False,
             "tests": {"field": "tests", "fn_name_field": "metadata.func_name", "only": "function"}}],
        "decontaminate": {"statement_only": True,
                          "evalsets": [{"name": "ev", "kind": "json", "path": str(tmp / "evals.jsonl"), "split": "train",
                                        "fields": ["question"]}]},
        "stage_a": {"n": 4}, "stage_b": {"n": 8, "min_band_prob": 0.2},
        "select": {"target_size": 20, "heldout_size": 5, "max_source_share": 0.6},
        "measure": {"shard_problems": 100}}
    path = tmp / "codet.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def main():
    from curate import config, estimate, measure, pool, report, select
    from curate.common import load_scorer, read_parquet
    from curate.summary import compare_models

    tmp = Path(tempfile.mkdtemp(prefix="curate-code-test-"))
    try:
        code_fixtures.write(tmp)
        path = make_config(tmp)
        cfg = config.load(path, site="local")

        # ---- pool
        st = pool.build(cfg)["sources"]
        s, lc, lt = st["stdio"], st["lcb"], st["leetcode"]
        check(s.get("tests_interactive") == 1 and s.get("tests_same_output") == 1,
              f"interactive and same-output problems dropped while converting ({s})")
        check(s.get("contaminated_exact") == 1 and not s.get("contaminated_ngram"),
              "the copied statement is contaminated; shared input/output boilerplate is not (statement_only)")
        check(s.get("reward_gold_fails") == 1 and s.get("reward_gold_timeout") == 1 and s.get("reward_wrong_passes") == 1,
              "reference audit: broken tests, a too slow reference and a passing wrong solution caught")
        check(s.get("audit_gold_unusable") == 1, "a Python 2 reference says nothing about the tests: problem kept")
        check((s["pool"], lc["pool"], lt["pool"]) == (24, 20, 12), f"pool 24 + 20 + 12 ({s['pool']}, {lc['pool']}, {lt['pool']})")
        check(lc.get("audit_no_gold") == 20 and lt.get("audit_gold_ok") == 12, "reference coverage counted")
        rows = read_parquet(config.pooldir(cfg) / "pool.parquet")
        by = {}
        for r in rows:
            meta = json.loads(r["extra_info"]["meta"])
            by.setdefault((r["data_source"], meta["tests_kind"]), []).append(r)
        check(set(by) == {("stdio", "stdio"), ("lcb", "stdio"), ("lcb", "function"), ("leetcode", "assert")},
              f"kinds of tests ({sorted(by)})")
        check(all(r["ability"] == "code" and r["extra_info"]["verifier"] == "code" for r in rows), "code rows")
        kw = json.loads(by["stdio", "stdio"][0]["extra_info"]["verifier_kwargs"])
        check(kw["cap"] == 3 and kw["time_factor"] == 0.5 and kw["language"] == "python",
              "the reward settings travel in the row (campaign + the source's overrides)")
        gt = json.loads(by["stdio", "stdio"][0]["reward_model"]["ground_truth"])
        check(gt.get("time_limit") == 1.0, "the dataset's time limit (ms) carried into the tests")
        instr = cfg["code"]["instructions"]
        check(all(r["prompt"][0]["content"].startswith(instr["stdio"]) for k, rs in by.items() if k[1] == "stdio" for r in rs)
              and all(r["prompt"][0]["content"].startswith(instr["function"]) for r in by["lcb", "function"]),
              "the instruction follows the kind of tests, also within one source")
        check("```python\nclass Solution:" in by["lcb", "function"][0]["prompt"][0]["content"], "starter code shown")

        # a function problem without starter code is told the function's name
        from curate.sources import _code_candidates
        counts = {}
        out = _code_candidates({"name": "x", "problem": "p", "tests": {"field": "t"}, "_code": cfg["code"]},
                               [{"p": "Add one to n.", "t": json.dumps({"inputs": [[1]], "outputs": [2], "fn_name": "inc"})}],
                               counts)
        check(out and "function named `inc`" in out[0]["problem"], "no starter code: the function is named")

        # the reward on a pool row: the dataset's reference passes, a wrong program fails
        score = load_scorer()
        r = by["leetcode", "assert"][0]
        gold = json.loads(r["extra_info"]["meta"])["completion"]
        d = score("leetcode", f"```python\n{gold}\n```", r["reward_model"]["ground_truth"], r["extra_info"])
        d2 = score("leetcode", "```python\nclass Solution:\n    def transform(self, nums):\n        return None\n```",
                   r["reward_model"]["ground_truth"], r["extra_info"])
        check(d["score"] == 1.0 and d2["score"] == 0.0 and d2["code"]["fail"] == "wrong_answer",
              f"reward on a pool row: reference 1, wrong 0 ({d2['code']['fail']})")

        # ---- frozen pool: other instructions re-render the prompts, the problems stay
        fz = tmp / "frozen.parquet"
        pool.freeze(cfg, fz)
        cfg2 = config.load(path, site="local")
        cfg2["frozen_pool"] = str(fz)
        cfg2["code"]["instructions"] = dict(cfg2["code"]["instructions"], stdio="NEW STDIO INSTRUCTION\n\n")
        cfg2["workdir"] = str(tmp / "work2/{name}")
        pool.use_frozen(cfg2, fz)
        rows2 = {r["extra_info"]["uid"]: r for r in read_parquet(config.pooldir(cfg2) / "pool.parquet")}
        ok = True
        for r in rows:
            c, c2 = r["prompt"][0]["content"], rows2[r["extra_info"]["uid"]]["prompt"][0]["content"]
            kind = json.loads(r["extra_info"]["meta"])["tests_kind"]
            if kind == "stdio":
                ok &= c2 == "NEW STDIO INSTRUCTION\n\n" + c[len(instr["stdio"]):]
            else:
                ok &= c2 == c
        check(ok, "frozen pool: stdio prompts re-rendered with the new instruction, the others unchanged")

        # ---- stages A and B with the fake generator, estimate, select, report
        measure.run(cfg, "A", 0, 1, fake=True)
        recs = [x for f in measure.chunk_files(cfg, "A") for x in measure.read_jsonl_gz(f)]
        answers = [a for x in recs for a in x["answers"]]
        check(len(recs) == 56 and all("code" in a for a in answers), "stage A: every answer run, details kept")
        fails = {a["code"]["fail"] for a in answers if a["score"] < 1}
        check({"no_code", "wrong_language", "wrong_answer"} <= fails, f"failure reasons recorded ({sorted(fails)})")
        check(any(a["score"] >= 1 for a in answers) and any(a.get("code_detail") for a in answers),
              "some answers right; wrong ones say why")
        estimate.plan_b(cfg)
        measure.run(cfg, "B", 0, 1, fake=True)
        est = estimate.estimate(cfg, quiet=True)
        code = [e for e in est if e["verifier"] == "code"]
        check(len(code) == 56 and all(e["right_cap"] >= e["right_all"] for e in code),
              "estimates: passing the cap longest tests >= passing all")
        check(all(e["right"] == e["right_all"] for e in code), "scored with all tests: right = right_all")
        check(sum(e["right_cap"] - e["right_all"] for e in code) > 0, "some answers pass the cap but not all tests")
        check(all(e["status"] in ("ok", "reward_suspect", "mostly_cut_off") for e in code), "code statuses")
        sel = select.select(cfg)
        check(sel["train"] == 20, f"selection of 20 ({sel['train']})")
        report.write(cfg)
        text = (config.seldir(cfg) / "report.md").read_text()
        for part in ("## Code: tests and references", "## Code: pass rates by kind of tests",
                     "## Code: 3 longest tests or all tests", "## Code: how wrong answers failed"):
            check(part in text, f"report: {part[3:]}")
        check("\\boxed" not in text.split("## Reward audit")[1].split("## Stage B")[0],
              "report: no math-only lines for a code campaign")
        summ = json.loads((config.seldir(cfg) / "summary.json").read_text())
        ps = summ["per_source"]
        check({"(tests stdio)", "(tests function)", "(tests assert)"} <= set(ps) and ps["stdio"].get("pass_rate_all") is not None,
              "summary.json: code metrics per source and per kind of tests")
        cm = compare_models(cfg)
        check("code: pass rate on all tests" in cm and "(tests function)" in cm, "compare-models shows the code metrics")

        # an optional column a dataset doesn't have: noted, not fatal (the leetcode source above); a required one is
        bad = config.load(path, site="local")
        bad["sources"] = [dict(bad["sources"][1], name="lcb_bad", tests={"field": "no_such_tests"})]
        bad["workdir"] = str(tmp / "work3/{name}")
        try:
            pool.build(bad)
            check(False, "a missing tests column stops the pool")
        except SystemExit as e:
            check("no_such_tests" in str(e), "a missing tests column stops the pool, naming it")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{FAILS} failure(s)")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    os.environ.setdefault("USER", "test")
    main()
