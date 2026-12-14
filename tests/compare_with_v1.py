"""Regression check against the first version of the repo: the same measured answers must give the same estimates
and the same selection. CPU only, no new measuring.

    cp -r <old repo>/data/curation/math_v1 data/curation/math_v1          # copy, don't move (old runs keep theirs)
    bin/curate migrate curate/configs/math_v1.yaml                          # -> data/curation/math_v1/prelude-9b/
    cp -r data/curation/math_v1/prelude-9b data/v1_outputs_math_v1          # keep the old outputs (inside the repo: the container sees it)
    bin/curate estimate curate/configs/math_v1.yaml && bin/curate select curate/configs/math_v1.yaml
    bin/curate run python3 tests/compare_with_v1.py data/v1_outputs_math_v1 data/curation/math_v1/prelude-9b

Prints per check OK/FAIL; exit code 1 on any difference.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curate.common import read_parquet  # noqa: E402


def main(old: Path, new: Path) -> int:
    fails = 0

    def check(ok, msg):
        nonlocal fails
        print(("OK   " if ok else "FAIL ") + msg)
        fails += not ok

    eo = {e["uid"]: e for e in read_parquet(old / "estimates.parquet")}
    en = {e["uid"]: e for e in read_parquet(new / "estimates.parquet")}
    check(set(eo) == set(en), f"same problems estimated ({len(eo)} old, {len(en)} new)")
    both = set(eo) & set(en)
    for key in ("right", "n", "mean", "p_band", "signal"):
        diff = max((abs((eo[u][key] or 0) - (en[u][key] or 0)) for u in both), default=0)
        check(diff < 1e-9, f"{key}: largest difference {diff:.2e}")
    st = sum(eo[u]["status"] != en[u]["status"] for u in both)
    check(st == 0, f"audit status differs for {st} problems")
    for f in ("train", "heldout", "random_baseline", "heldout_pool"):
        po, pn = old / f"{f}.parquet", new / f"{f}.parquet"
        if not po.exists() and not pn.exists():
            continue
        uo = [r["extra_info"]["uid"] for r in read_parquet(po)] if po.exists() else None
        un = [r["extra_info"]["uid"] for r in read_parquet(pn)] if pn.exists() else None
        check(uo == un, f"{f}.parquet: same problems in the same order ({len(uo or [])} old, {len(un or [])} new)")
    so, sn = old / "selection_stats.json", new / "selection_stats.json"
    if so.exists() and sn.exists():
        mo, mn = json.loads(so.read_text())["expected_mixed"], json.loads(sn.read_text())["expected_mixed"]
        check(all(abs(mo[k] - mn[k]) < 1e-9 for k in mo if k in mn), f"expected mixed shares {mo} vs {mn}")
    print(f"\n{fails} difference(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
