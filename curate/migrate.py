"""`curate migrate`: move a campaign folder from the old layout (one model, everything in data/curation/<name>/)
to the new one (pool in data/curation/<name>/, the rest in data/curation/<name>/<model>/). For campaigns copied
over from the first version of this repo (e.g. math_v1, smoke). Copy the old folder first; this moves files.
"""
from __future__ import annotations

import shutil

from .config import model_names, pooldir, workdir

POOL_FILES = {"pool.parquet", "pool_stats.json", "pool_dropped_examples.jsonl.gz"}


def migrate(cfg: dict, dry_run: bool = False) -> list[str]:
    pd, md = pooldir(cfg), workdir(cfg)
    if not (pd / "measure").exists():
        raise SystemExit(f"{pd} has no measure/ folder at the top: not the old layout (or already migrated)")
    if (md / "measure").exists():
        raise SystemExit(f"{md}/measure exists already; move by hand")
    keep = POOL_FILES | set(model_names()) | {md.name}
    moved = []
    for p in sorted(pd.iterdir()):
        if p.name in keep:
            continue
        moved.append(p.name)
        if not dry_run:
            md.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(md / p.name))
    print(("would move" if dry_run else "moved") + f" {len(moved)} entries from {pd} to {md}: {', '.join(moved)}")
    return moved
