"""Machine-readable results of a campaign for one model (summary.json, written with the report), and
`compare-models`: the same campaign side by side for several models, e.g. the smoke sets measured for the
9B, the 30B and the 80B model (smoke/README.md).
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

from .common import read_parquet, write_json
from .config import label, pooldir, seldir, workdir
from .report_code import summary_metrics
from .report_science import summary_metrics as science_metrics


def _instructions(cfg: dict) -> dict:
    """The instructions this campaign's problems start with, by verifier (a source's own instruction by its name)."""
    out = {}
    for s in cfg.get("sources", []):
        if not s.get("enabled", True):
            continue
        own = (s.get("prompt") or {}).get("instruction")
        v = s.get("verifier", "math")
        if own:
            out[f"source {s['name']}"] = own
        elif v == "code":
            out.update({f"code {k}": t for k, t in cfg["code"]["instructions"].items()})
        elif v in ("science", "mcqa"):
            key = "mc" if v == "mcqa" else "open"
            out[f"science {key}"] = cfg["science"]["instructions"][key]
            if v == "mcqa" and (s.get("science") or {}).get("mc", {}).get("to_open"):
                out["science open"] = cfg["science"]["instructions"]["open"]
        else:
            out["math"] = cfg["prompt"]["instruction"]
    return out


def build(cfg: dict) -> dict:
    sd = seldir(cfg)
    out = {"campaign": cfg["name"], "label": label(cfg), "variant": cfg["select"].get("variant") or "",
           "model": cfg["model_name"], "model_path": cfg["model"], "params_b": cfg["model_profile"].get("params_b"),
           "group_size": cfg["target"]["group_size"], "generated": time.strftime("%Y-%m-%d %H:%M"),
           "sampling": cfg["sampling"], "instructions": _instructions(cfg)}
    stats = pooldir(cfg) / "pool_stats.json"
    if stats.exists():
        st = json.loads(stats.read_text())
        out["pool"] = {"problems": st.get("pool_size"), "frozen": st.get("frozen")}
    runs = workdir(cfg) / "measure" / "A" / "runs.jsonl"
    if runs.exists():
        lines = []
        for x in runs.read_text(errors="replace").splitlines():   # skip lines damaged by concurrent appends
            try:
                lines.append(json.loads(x))
            except ValueError:
                pass
        out["provenance"] = lines[-1] if lines else None
        out["sites"] = sorted({x.get("site") for x in lines})
    est_path = sd / "estimates.parquet"
    if est_path.exists():
        est = read_parquet(est_path)
        by = defaultdict(list)
        for e in est:
            if e["n_a"]:
                by[e["source"]].append(e)
                by["(all)"].append(e)
        per = {}
        for s, es in by.items():
            na = sum(e["n_a"] for e in es)
            n = sum(e["n"] for e in es)
            per[s] = {"problems": len(es),
                      "pass_rate_a": sum(e["right_a"] for e in es) / max(na, 1),
                      "none_right_a": sum(e["right_a"] == 0 for e in es) / len(es),
                      "all_right_a": sum(e["right_a"] == e["n_a"] for e in es) / len(es),
                      "mixed_a": sum(0 < e["right_a"] < e["n_a"] for e in es) / len(es),
                      "expected_mixed": sum(e["signal"] for e in es) / len(es),
                      "mean_tokens": sum(e["mean_tokens"] for e in es) / len(es),
                      "cut_off": sum(e["cut_off"] for e in es) / max(n, 1),
                      "audit_ok": sum(e["status"] == "ok" for e in es) / len(es)}
            per[s].update(summary_metrics(es, int(cfg["code"]["cap"])))
            per[s].update(science_metrics(es))
        for e in est:   # code: also per kind of tests, so compare-models shows stdio against function problems;
            if e["n_a"] and e.get("verifier") == "code":   # science: per kind of answer (number_unit, mc4, ...)
                by[f"(tests {e.get('tests_kind') or '?'})"].append(e)
            if e["n_a"] and e.get("verifier") in ("science", "mcqa"):
                by[f"(kind {e.get('answer_kind') or '?'})"].append(e)
        for s, es in by.items():
            if s.startswith("(tests ") or s.startswith("(kind "):
                n = sum(e["n"] for e in es)
                per[s] = {"problems": len(es), "pass_rate_a": sum(e["right_a"] for e in es) / max(sum(e["n_a"] for e in es), 1),
                          "mixed_a": sum(0 < e["right_a"] < e["n_a"] for e in es) / len(es),
                          "expected_mixed": sum(e["signal"] for e in es) / len(es),
                          "mean_tokens": sum(e["mean_tokens"] for e in es) / len(es),
                          "cut_off": sum(e["cut_off"] for e in es) / max(n, 1)}
                per[s].update(summary_metrics(es, int(cfg["code"]["cap"])))
                per[s].update(science_metrics(es))
        out["per_source"] = per
    sel = sd / "selection_stats.json"
    if sel.exists():
        out["selection"] = json.loads(sel.read_text()).get("expected_mixed")
    scal = sorted(sd.glob("scaling_C*.json"), key=lambda f: int(f.stem[9:]) if f.stem[9:].isdigit() else 0)
    if scal:
        sc = json.loads(scal[-1].read_text())
        out["scaling"] = {"answers": sc.get("answers"), "never_solved": sc.get("never_solved"),
                          "overall": sc.get("overall")}
    from .measure import all_stages, rates

    out["compute"] = {s: rates(cfg, s) for s in all_stages(cfg) if rates(cfg, s)}
    return out


def write(cfg: dict) -> Path:
    path = seldir(cfg) / "summary.json"
    write_json(build(cfg), path)
    return path


METRICS = [("pass_rate_a", "pass rate (stage A answers)", "{:.2f}"),
           ("none_right_a", "share 0 right in stage A", "{:.0%}"),
           ("mixed_a", "share mixed in stage A", "{:.0%}"),
           ("all_right_a", "share all right in stage A", "{:.0%}"),
           ("expected_mixed", "expected mixed groups at G", "{:.2f}"),
           ("mean_tokens", "mean answer tokens", "{:.0f}"),
           ("cut_off", "answers cut off", "{:.1%}"),
           # code sources (and "(tests stdio)" / "(tests function)" / "(tests assert)" rows)
           ("pass_rate_all", "code: pass rate on all tests (A+B)", "{:.2f}"),
           ("pass_rate_cap", "code: pass rate on the cap longest tests (A+B)", "{:.2f}"),
           ("cap_only", "code: answers passing the cap but not all tests", "{:.1%}"),
           ("no_code", "code: answers without a code block", "{:.1%}"),
           ("timeouts", "code: answers timing out", "{:.1%}"),
           # science sources (verifier science / mcqa)
           ("sci_pass_tol_0.01", "science: pass rate at 1% relative error (numeric references)", "{:.2f}"),
           ("sci_pass_tol_0.05", "science: pass rate at 5% relative error (numeric references)", "{:.2f}"),
           ("sci_unit_missing", "science: answers without a unit", "{:.1%}"),
           ("sci_unit_mismatch", "science: answers with a unit of another kind", "{:.1%}"),
           ("sci_near_miss", "science: near misses", "{:.1%}"),
           ("sci_no_final", "science: answers without a final answer", "{:.1%}"),
           ("sci_right_unboxed", "science: answers right without a box", "{:.1%}"),
           ("spread", "science: spread of the problems' pass rates (0: all alike)", "{:.2f}"),
           ("mc_expected_mixed_raw", "multiple choice: expected mixed groups without chance correction", "{:.2f}"),
           ("mc_at_chance", "multiple choice: problems at or below chance", "{:.0%}")]


def compare_models(cfg: dict, models: list[str] | None = None) -> str:
    """A markdown table per metric: rows = sources, columns = models (every model folder of the campaign with a
    summary.json for this config's variant, or the ones named)."""
    root = pooldir(cfg)
    v = cfg["select"].get("variant") or ""
    found = {}
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        f = (d / "selections" / v if v else d) / "summary.json"
        if f.exists() and (not models or d.name in models):
            found[d.name] = json.loads(f.read_text())
    if not found:
        raise SystemExit(f"no summary.json under {root}/<model>/ (run `report` for each model first)")
    names = list(found)
    L = [f"# {cfg['name']}{'-' + v if v else ''}: models side by side", "",
         "| model | params (B) | sites | pool | frozen pool | G | answers/GPU-h (A) |", "|---|---|---|---|---|---|---|"]
    for m in names:
        s = found[m]
        comp = (s.get("compute") or {}).get("A") or {}
        fr = ((s.get("pool") or {}).get("frozen") or {})
        L.append(f"| {m} | {s.get('params_b') or ''} | {', '.join(x for x in s.get('sites', []) if x)} | "
                 f"{(s.get('pool') or {}).get('problems', '')} | {fr.get('name', '')} {fr.get('sha256', '')[:8]} | "
                 f"{s.get('group_size')} | {comp.get('answers_per_gpu_hour', 0):.0f} |")
    pools = {((found[m].get("pool") or {}).get("frozen") or {}).get("sha256") for m in names}
    if len(pools) > 1:
        L += ["", "**Note:** the models were measured on different pools; compare per source with care."]
    sources = sorted({s for m in names for s in (found[m].get("per_source") or {})}, key=lambda s: (s != "(all)", s))
    for key, title, fmt in METRICS:
        if not any(((found[m].get("per_source") or {}).get(src) or {}).get(key) is not None
                   for m in names for src in sources):
            continue   # e.g. the code metrics of a math campaign
        L += ["", f"## {title}", "", "| source | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for src in sources:
            cells = []
            for m in names:
                val = ((found[m].get("per_source") or {}).get(src) or {}).get(key)
                cells.append(fmt.format(val) if val is not None else "")
            L.append(f"| {src} | " + " | ".join(cells) + " |")
    if any(found[m].get("scaling") for m in names):
        gs = sorted({int(g) for m in names for g in ((found[m].get("scaling") or {}).get("overall") or {})})
        L += ["", "## Mixed groups at G (measured, scaling top-up)", "", "| G | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]
        for g in gs:
            cells = []
            for m in names:
                ov = (found[m].get("scaling") or {}).get("overall") or {}
                e = ov.get(str(g)) or ov.get(g)
                cells.append(f"{e['mixed']:.2f}" if e else "")
            L.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"
