"""The code sections of report.md (stage `report`), for campaigns with code sources (verifier: code).

- tests and reference audit per source: kinds of tests, how many, how many problems a working reference
  solution vouches for (the rest were checked only against trivial programs)
- pass rates by kind of tests (stdin/stdout programs, functions, assert checks): smoke question (b), whether
  one format teaches the model more than the other
- the cap experiment: the same answers scored on the `cap` longest tests and on every test (smoke question (a)):
  how many answers pass the first and fail the second, and how many problems change from mixed to not
- how wrong answers failed, per source: wrong output, crash, timeout, no code block, ...
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict

FAILS = ["wrong_answer", "runtime_error", "timeout", "memory", "output_limit", "syntax_error", "compile_error",
         "no_code", "wrong_language", "harness_error"]
POOL_KEYS = [("audit_gold_ok", "reference passes"), ("audit_gold_unusable", "reference unusable"),
             ("audit_no_gold", "no reference"), ("reward_gold_fails", "dropped: reference fails"),
             ("reward_gold_timeout", "dropped: reference too slow"), ("reward_wrong_passes", "dropped: wrong passes"),
             ("reward_too_lenient", "dropped: trivial passes"), ("reward_harness_error", "dropped: runner error")]
TEST_DROPS = [("tests_interactive", "interactive"), ("tests_needs_checker", "needs checker"),
              ("tests_unparseable_tests", "unparseable"), ("tests_no_tests", "no tests"),
              ("tests_too_few_tests", "too few"), ("tests_same_output", "same output"),
              ("tests_tests_too_big", "too big"), ("tests_other_kind", "other kind (only:)")]


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def _mixed(right, n):
    return 0 < right < n


def pool_lines(cfg: dict, stats: dict) -> list[str]:
    """Tests and the reference audit, from pool_stats.json."""
    code = {s["name"] for s in cfg["sources"] if s.get("verifier") == "code"}
    srcs = {k: v for k, v in stats["sources"].items() if k in code}
    if not srcs:
        return []
    L = ["## Code: tests and references", "",
         "Problems dropped while converting their tests (interactive problems and ones needing a special checker "
         "are not supported yet; `same output`: every expected output equal, one constant answer passes), and the "
         "reference audit: a dataset's own solution must pass our tests within the time limit, its known-wrong "
         "solutions and trivial programs must fail. Problems with no usable reference were checked against the "
         "trivial programs only.", ""]
    drops = [(k, t) for k, t in TEST_DROPS if any(v.get(k) for v in srcs.values())]
    if drops:
        L += _table(["source"] + [t for _, t in drops], [[n] + [v.get(k, 0) for k, _ in drops] for n, v in srcs.items()])
        L.append("")
    keys = [(k, t) for k, t in POOL_KEYS if any(v.get(k) for v in srcs.values())]
    L += _table(["source"] + [t for _, t in keys] + ["pool"],
                [[n] + [v.get(k, 0) for k, _ in keys] + [v.get("pool", 0)] for n, v in srcs.items()])
    kinds = {n: v for n, v in stats.get("answer_types", {}).items() if n in srcs}
    if kinds:
        ks = sorted({t for v in kinds.values() for t in v})
        L += ["", "Kinds of tests per source (before the audit):", ""]
        L += _table(["source"] + [k.replace("tests_", "") for k in ks], [[n] + [v.get(k, 0) for k in ks] for n, v in kinds.items()])
    return L + [""]


def estimate_lines(cfg: dict, est: list[dict]) -> list[str]:
    code = [e for e in est if e.get("verifier") == "code" and e["n"]]
    if not code:
        return []
    g = cfg["target"]["group_size"]
    cap = int(cfg["code"]["cap"])
    L = ["## Code: pass rates by kind of tests", "",
         "`stdio`: a program reading standard input; `function`: a function called with the test's arguments; "
         "`assert`: the dataset's own check(candidate) asserts. All answers of stages A and B. If one kind gives "
         "much more learning signal per problem, weight the next campaign towards it.", ""]
    by = defaultdict(list)
    for e in code:
        by[e.get("tests_kind") or "?"].append(e)
    rows = []
    for k, es in sorted(by.items()):
        n = sum(e["n"] for e in es)
        rows.append([k, len(es), f"{sum(e['right'] for e in es) / n:.2f}",
                     f"{sum(_mixed(e['right'], e['n']) for e in es) / len(es):.0%}",
                     f"{sum(e['signal'] for e in es) / len(es):.2f}",
                     f"{sum(e['mean_tokens'] for e in es) / len(es):.0f}",
                     f"{sum(e['no_code'] for e in es) / n:.1%}", f"{sum(e['timeout'] for e in es) / n:.1%}"])
    L += _table(["tests", "problems", "pass rate", "mixed", f"E[mixed@{g}]", "mean tokens", "no code", "timeouts"],
                rows) + [""]
    per_src = defaultdict(Counter)
    for e in code:
        per_src[e["source"], e.get("tests_kind") or "?"]["n"] += 1
    if len({s for s, _ in per_src}) < len(per_src):
        L += ["Some sources hold more than one kind; per source and kind:", ""]
        rows = []
        for (s, k), _ in sorted(per_src.items()):
            es = [e for e in code if e["source"] == s and (e.get("tests_kind") or "?") == k]
            n = sum(e["n"] for e in es)
            rows.append([s, k, len(es), f"{sum(e['right'] for e in es) / n:.2f}",
                         f"{sum(e['signal'] for e in es) / len(es):.2f}"])
        L += _table(["source", "tests", "problems", "pass rate", f"E[mixed@{g}]"], rows) + [""]

    # the cap experiment
    big = [e for e in code if (e.get("n_tests") or 0) > cap]
    L += [f"## Code: {cap} longest tests or all tests", "",
          f"Every answer runs the {cap} tests with the longest inputs first, then the rest, so one run gives both "
          f"verdicts. Scored now with `{cfg['code']['score_with']}`. {len(big)} of {len(code)} problems have more "
          f"than {cap} tests; on the others the two verdicts are the same.", ""]
    if big:
        n = sum(e["n"] for e in big)
        cap_only = sum(e["right_cap"] - e["right_all"] for e in big)
        m_all = sum(_mixed(e["right_all"], e["n"]) for e in big)
        m_cap = sum(_mixed(e["right_cap"], e["n"]) for e in big)
        lost = sum(_mixed(e["right_cap"], e["n"]) and not _mixed(e["right_all"], e["n"]) for e in big)
        gained = sum(_mixed(e["right_all"], e["n"]) and not _mixed(e["right_cap"], e["n"]) for e in big)
        L += _table(["", f"{cap} longest", "all tests"],
                    [["pass rate", f"{sum(e['right_cap'] for e in big) / n:.3f}", f"{sum(e['right_all'] for e in big) / n:.3f}"],
                     ["problems with mixed answers", m_cap, m_all]])
        L += ["", f"{cap_only} answers ({cap_only / n:.1%}) pass the {cap} longest tests and fail a shorter one: "
              f"edge cases the longest tests miss. Scoring with the cap would make {lost} problems mixed that are "
              f"not mixed with all tests, and {gained} the other way. Few such answers: the cap costs little "
              "precision and saves test time; many: score with all tests.", ""]
    else:
        L.append("")

    # failure reasons
    fails = defaultdict(Counter)
    for e in code:
        fails[e["source"]].update(json.loads(e.get("code_fails") or "{}"))
    cols = [f for f in FAILS if any(c.get(f) for c in fails.values())] + \
           sorted({f for c in fails.values() for f in c} - set(FAILS))
    if cols:
        L += ["## Code: how wrong answers failed", "",
              "Share of each source's wrong answers. `no_code` / `wrong_language`: no Python code block, an "
              "instruction-following problem rather than a coding one; `harness_error`: the test runner failed "
              "(problems with many are left out as reward_error).", ""]
        rows = []
        for s, c in sorted(fails.items()):
            tot = max(sum(c.values()), 1)
            rows.append([s, sum(c.values())] + [f"{c.get(f, 0) / tot:.0%}" for f in cols])
        L += _table(["source", "wrong answers"] + cols, rows) + [""]
    near = sum(e["near_miss"] for e in code)
    if near:
        L += [f"{near} wrong answers differ from the expected output only by letter case or whitespace; problems "
              f"where that is common are marked reward_suspect (the statement may allow either).", ""]
    return L


def summary_metrics(es: list[dict], cap: int) -> dict:
    """Code metrics of a group of estimates, for summary.json and compare-models."""
    code = [e for e in es if e.get("verifier") == "code" and e["n"]]
    if not code:
        return {}
    n = sum(e["n"] for e in code)
    big = [e for e in code if (e.get("n_tests") or 0) > cap]
    nb = sum(e["n"] for e in big)
    return {"pass_rate_all": sum(e["right_all"] for e in code) / n,
            "pass_rate_cap": sum(e["right_cap"] for e in code) / n,
            "cap_only": sum(e["right_cap"] - e["right_all"] for e in big) / nb if nb else None,
            "no_code": sum(e["no_code"] for e in code) / n,
            "timeouts": sum(e["timeout"] for e in code) / n}
