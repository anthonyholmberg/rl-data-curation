"""Near copies across code datasets, on made-up data: a PrimeIntellect-like source wraps copies of another
source's statements in its own instruction and adds math markup.
- the pool's dedup compares statements without wrappers and markup, so it drops the copies;
- with dedup weakened (copies get through), tools/check_code_selection.py finds them, and
  select.exclude_near_copies keeps the held-out problems' twins out of training and the random baseline;
- --write strips the wrapper from the selection files, and only from the wrapped prompts.

    python tests/test_check_code_selection.py      (PYTHONPATH=tests/stubs where verl isn't installed)
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "tests")]

import yaml  # noqa: E402

import code_fixtures  # noqa: E402
from test_code_pipeline import make_config  # noqa: E402

FAILS = 0
HEAD = "Solve the following coding problem using the programming language python:\n\n"
TAIL = ("\n\nThe input will be given via stdin and the output should be printed to stdout by your code.\n\n"
        "Now solve the problem by providing the code.")


def check(ok, msg):
    global FAILS
    print(("OK   " if ok else "FAIL ") + msg)
    FAILS += not ok


def main():
    from curate import config, estimate, measure, pool, select
    from curate.common import read_parquet

    tmp = Path(tempfile.mkdtemp(prefix="curate-check-test-"))
    try:
        code_fixtures.write(tmp)
        path = make_config(tmp)
        cfg = yaml.safe_load(path.read_text())
        stdio = [json.loads(line) for line in open(tmp / "stdio.jsonl")]
        with open(tmp / "pi.jsonl", "w") as f:   # wrapped copies of 12 statements, numbers in $...$
            for r in stdio[10:22]:
                q = r["question"].replace(" 1 ", " $1$ ").replace("(1 <= t <= 10^4)", "($1 \\le t \\le 10^4$)")
                f.write(json.dumps(dict(r, question=HEAD + q + TAIL, wrong=[], solutions=[])) + "\n")
        pi = dict(cfg["sources"][0], name="pi", path=str(tmp / "pi.jsonl"), code={})
        cfg["sources"] = [s for s in cfg["sources"] if s["name"] in ("stdio", "lcb", "leetcode")] + [pi]
        cfg["decontaminate"] = {"statement_only": True, "evalsets": []}
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        st = pool.build(config.load(path, site="local"))["sources"]["pi"]
        check(st.get("dup_exact", 0) + st.get("dup_near", 0) >= 11 and st["pool"] <= 1,
              f"the pool's dedup drops the wrapped copies ({st.get('dup_exact', 0)} exact, {st.get('dup_near', 0)} near, "
              f"{st['pool']} left)")

        cfg["dedup"] = {"near_threshold": 0.999, "bands": 64}   # weak dedup: the copies get through
        cfg["select"] = {"target_size": 30, "heldout_size": 15, "max_source_share": 0.9, "min_signal": 0.0,
                         "band": [0.0, 1.0], "exclude_near_copies": False}
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        g16 = tmp / "codet_g16.yaml"
        g16.write_text(yaml.safe_dump({"base": path.name, "target": {"group_size": 16},
                                       "select": {"variant": "g16", "target_size": 30, "heldout_size": 15,
                                                  "heldout_pool_size": 5}}))
        c = config.load(path, site="local")
        pool.build(c)
        rows = read_parquet(config.pooldir(c) / "pool.parquet")
        n_pi = sum(r["data_source"] == "pi" for r in rows)
        check(n_pi >= 6, f"wrapped copies got past the pool's (weakened) dedup ({n_pi})")
        measure.run(c, "A", 0, 1, fake=True)
        estimate.plan_b(c)
        measure.run(c, "B", 0, 1, fake=True)
        for p in (path, g16):
            cc = config.load(p, site="local")
            estimate.estimate(cc, quiet=True)
            select.select(cc)

        g16_cfg = yaml.safe_load(g16.read_text())
        env = dict(os.environ, CURATE_SITE="local")
        cmd = [sys.executable, str(REPO / "tools/check_code_selection.py"), str(path), str(g16)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO)
        print(out.stdout[-2500:], out.stderr[-2000:])
        text = out.stdout
        check(out.returncode == 0, "the check runs")
        line = next((x for x in text.splitlines() if x.startswith("== duplicates left")), "")
        found = int(line.split(": ")[1].split()[0]) if line else 0
        check(found >= n_pi, f"every wrapped copy found as a duplicate ({found} pairs, {n_pi} copies)")
        check("pi / stdio" in text, "pairs reported by source")
        check("heldout problems with a near copy in train" in text and "codet-fake-model-g16" in text,
              "train / held-out crossings reported for both selections")
        check(f"statements wrapped in a dataset's own instruction: {n_pi} (pi {n_pi})" in text,
              "the wrapped statements counted, only in their source")
        check("ending not recognized (left in place): 0" in text, "the wrapper's endings recognized")
        leaks = sum(int(x.split(": ")[1].split()[0]) for x in text.splitlines() if "with a near copy in" in x)
        check(leaks > 0, f"without exclude_near_copies some held-out problems have a twin in training ({leaks})")

        out = subprocess.run(cmd + ["--write"], capture_output=True, text=True, env=env, cwd=REPO)
        check(out.returncode == 0, "--write runs")
        sd = config.seldir(c)
        new = read_parquet(sd / "no_wrapper" / "train.parquet")
        old = {r["extra_info"]["uid"]: r for r in read_parquet(sd / "train.parquet")}
        changed = [r for r in new if r["prompt"][0]["content"] != old[r["extra_info"]["uid"]]["prompt"][0]["content"]]
        check(all(r["data_source"] == "pi" for r in changed), "only the wrapped source's prompts change")
        check(all("Solve the following coding problem" not in r["prompt"][0]["content"]
                  and "Now solve the problem" not in r["prompt"][0]["content"] for r in new), "no wrapper left")
        check(all(r["prompt"][0]["content"].startswith(c["code"]["instructions"]["stdio"]) for r in changed),
              "our instruction kept at the start")
        check(all(new_r["reward_model"] == old[new_r["extra_info"]["uid"]]["reward_model"] for new_r in new)
              and len(new) == len(old), "tests and rows otherwise unchanged")
        check((config.seldir(config.load(g16, site="local")) / "no_wrapper" / "heldout_pool.parquet").exists(),
              "the G=16 variant's files written too")

        # the same selections with exclude_near_copies: no held-out problem has a twin in training or the baseline
        cfg["select"]["exclude_near_copies"] = True
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        g16_cfg["select"]["exclude_near_copies"] = True
        g16.write_text(yaml.safe_dump(g16_cfg))
        stats = [select.select(config.load(p, site="local")) for p in (path, g16)]
        out = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=REPO)
        lines = [x for x in out.stdout.splitlines() if "with a near copy in" in x]
        print("\n".join(lines))
        check(len(lines) == 6 and all(" 0 of " in x for x in lines),
              "exclude_near_copies: no held-out problem has a near copy in training or the random baseline")
        check(all(s["near_copies_excluded"] > 0 for s in stats), "the excluded twins counted in selection_stats")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{FAILS} failure(s)")
    raise SystemExit(1 if FAILS else 0)


if __name__ == "__main__":
    os.environ.setdefault("USER", "test")
    main()
