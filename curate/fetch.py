"""`curate fetch`: download everything a campaign needs, on a machine with internet (a login node): the
sources, evaluation sets and test sets into data/source/, and the model profile's checkpoint into its path.
Afterwards `pool` and the jobs run offline (many clusters' compute nodes have no internet; sites can set
HF_HUB_OFFLINE=1 for jobs in site.yaml env).
"""
from __future__ import annotations

import json
from pathlib import Path

from .config import source_cache


def fetch(cfg: dict, data: bool = True, model: bool = True) -> None:
    cache = source_cache(cfg)
    if data:
        from .pool import load_evalset
        from .sources import raw_rows

        for spec in cfg["sources"]:
            if spec.get("enabled", True):
                n = len(raw_rows(spec, cache))
                print(f"source {spec['name']}: {n} rows cached")
        for spec in cfg["decontaminate"]["evalsets"]:
            try:
                print(f"evaluation set {spec['name']}: {len(load_evalset(spec, cache))} problems cached")
            except Exception as e:   # noqa: BLE001 (pool reports it too; a missing set is not fatal)
                print(f"evaluation set {spec['name']}: NOT cached ({type(e).__name__}: {e})"[:300])
        for spec in cfg["test_sets"]["sets"]:
            n = len(raw_rows(dict(spec, load_cap=0), cache))
            print(f"test set {spec['name']}: {n} rows cached")
    if model:
        fetch_model(cfg["model_profile"])


def fetch_model(prof: dict) -> None:
    path = Path(prof["path"])
    if (path / "config.json").exists():
        print(f"model {prof['name']}: already at {path}")
        return
    if not prof.get("hf_id"):
        raise SystemExit(f"model {prof['name']}: no {path} and no hf_id to download it from")
    from huggingface_hub import HfApi, snapshot_download

    rev = prof.get("revision")
    sha = HfApi().model_info(prof["hf_id"], revision=rev).sha
    path.mkdir(parents=True, exist_ok=True)
    snapshot_download(prof["hf_id"], revision=sha, local_dir=str(path))
    (path / ".curate_model.json").write_text(json.dumps({"hf_id": prof["hf_id"], "requested": rev, "revision": sha},
                                                        indent=1))
    print(f"model {prof['name']}: {prof['hf_id']} @ {sha[:10]} downloaded to {path}"
          + ("" if rev else f" (pin it: revision: {sha} in models/{prof['name']}.yaml)"))
