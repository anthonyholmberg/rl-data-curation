"""python -m curate <command> <campaign.yaml> [--site S] [--model M] [options]

Normally through bin/curate, which runs the command in the site's runtime (container, Apptainer, venv) and turns
`submit-measure` into a scheduler job. Commands: curate/__init__.py; walkthrough: README.md.
"""
import argparse
import os

from . import config

COMMANDS = [
    ("fetch", "download the campaign's datasets and the model (login node, internet)"),
    ("pool", "build the candidate pool: load, filter, dedup, decontaminate, audit references (CPU)"),
    ("freeze", "save the pool as a frozen pool (smoke sets: the same problems for every model and cluster)"),
    ("measure", "sample and score answers (GPU; through bin/curate submit-measure)"),
    ("status", "measurement progress and time left (CPU)"),
    ("compact", "merge a stage's answer files into one (CPU; when no task of the stage runs)"),
    ("plan-b", "choose the problems that get stage B's extra answers (CPU)"),
    ("estimate", "pass-rate posteriors, learning signal and answer audit (CPU)"),
    ("rescore", "score saved answers again with the current reward (CPU)"),
    ("select", "choose the training set, held-out set(s) and random baseline (CPU)"),
    ("report", "write report.md and summary.json (CPU)"),
    ("compare-models", "the campaign side by side for every measured model (CPU)"),
    ("plan-c", "group-size check: sample problems to top up to --answers answers each (CPU)"),
    ("scaling", "group-size check: pass@G and mixed groups@G, measured vs predicted (CPU)"),
    ("test-sets", "write the test sets for comparison runs (CPU)"),
    ("compare", "learning signal and test scores of comparison runs (CPU)"),
    ("doctor", "check the site, the runtime and (with a campaign) the model; --in-job: GPUs and vLLM"),
    ("migrate", "move an old-layout campaign folder to the per-model layout"),
    ("submit", "write the job file for a GPU stage (used by bin/curate)"),
    ("paths", "helper for the comparison-run scripts"),
]


def main():
    p = argparse.ArgumentParser(prog="python -m curate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")
    for name, help_ in COMMANDS:
        sp = sub.add_parser(name, help=help_)
        if name == "submit":
            sp.add_argument("what", choices=["measure", "doctor"])
        sp.add_argument("config", nargs="?" if name == "doctor" else None,
                        help="campaign config, e.g. curate/configs/smoke_math.yaml")
        sp.add_argument("--site", help="site profile in sites/ (default: $CURATE_SITE)")
        sp.add_argument("--model", help="model profile in models/ or a model folder (default: $CURATE_MODEL, "
                                        "else the campaign's model)")
        if name in ("measure", "rescore", "compact", "submit"):
            sp.add_argument("--stage", required=name != "submit", help="A, B, or C<answers> (top-up stage, e.g. C32)")
        if name == "measure":
            sp.add_argument("--shard", type=int, help="default: $SLURM_ARRAY_TASK_ID, else 0")
            sp.add_argument("--num-shards", type=int, default=1)
        if name in ("measure", "submit"):
            sp.add_argument("--fake", action="store_true", help="no GPU: made-up answers (tests, dry runs)")
        if name == "submit":
            sp.add_argument("--max-tasks", type=int, help="tasks at once (default: the site's measure.max_tasks)")
            sp.add_argument("--time", help="time limit per task (default: the site's measure.time)")
        if name == "compare":
            sp.add_argument("runs", nargs="+", help="run names, e.g. cur-math_v1-prelude-9b-curated")
        if name in ("plan-c", "scaling"):
            sp.add_argument("--answers", type=int, help="answers per problem (default scaling.answers)")
        if name == "test-sets":
            sp.add_argument("--out", help="folder for the files (default <selection folder>/test_sets)")
            sp.add_argument("--per-set", type=int, help="problems per set (default test_sets.per_set)")
        if name == "fetch":
            sp.add_argument("--no-model", action="store_true", help="only the datasets")
            sp.add_argument("--no-data", action="store_true", help="only the model")
        if name == "freeze":
            sp.add_argument("--out", help="where to save it (default: the campaign's frozen_pool)")
        if name == "compare-models":
            sp.add_argument("--models", nargs="+", help="only these model folders")
            sp.add_argument("--out", help="also write the table to this file")
        if name == "doctor":
            sp.add_argument("--in-job", action="store_true", help="inside a GPU job: check GPUs and vLLM too")
        if name == "migrate":
            sp.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    if a.cmd == "doctor" and not a.config:
        from .doctor import doctor
        raise SystemExit(doctor(None, config.load_site(a.site), in_job=a.in_job))
    cfg = config.load(a.config, site=a.site, model=a.model)
    if a.cmd == "fetch":
        from .fetch import fetch
        fetch(cfg, data=not a.no_data, model=not a.no_model)
    elif a.cmd == "pool":
        from .pool import build
        build(cfg)
    elif a.cmd == "freeze":
        from .pool import freeze
        freeze(cfg, a.out)
    elif a.cmd == "measure":
        from .measure import run
        shard = a.shard if a.shard is not None else int(os.environ.get("SLURM_ARRAY_TASK_ID") or 0)
        run(cfg, a.stage, shard, a.num_shards, fake=a.fake)
    elif a.cmd == "status":
        from .measure import status
        status(cfg)
    elif a.cmd == "compact":
        from .measure import compact
        compact(cfg, a.stage)
    elif a.cmd == "plan-b":
        from .estimate import plan_b
        plan_b(cfg)
    elif a.cmd == "estimate":
        from .estimate import estimate
        estimate(cfg)
    elif a.cmd == "rescore":
        from .measure import rescore
        rescore(cfg, a.stage)
    elif a.cmd == "select":
        from .select import select
        select(cfg)
    elif a.cmd == "report":
        from .report import write
        write(cfg)
    elif a.cmd == "compare-models":
        from .summary import compare_models
        text = compare_models(cfg, a.models)
        print(text)
        if a.out:
            with open(a.out, "w") as f:
                f.write(text)
    elif a.cmd == "plan-c":
        from .scaling import plan_c
        plan_c(cfg, a.answers)
    elif a.cmd == "scaling":
        from .scaling import scaling
        scaling(cfg, a.answers)
    elif a.cmd == "test-sets":
        from .comparison import write_test_sets
        write_test_sets(cfg, out=a.out, per_set=a.per_set)
    elif a.cmd == "compare":
        from .comparison import compare
        compare(a.runs, cfg)
    elif a.cmd == "doctor":
        from .doctor import doctor
        raise SystemExit(doctor(cfg, cfg["site"], in_job=a.in_job))
    elif a.cmd == "migrate":
        from .migrate import migrate
        migrate(cfg, dry_run=a.dry_run)
    elif a.cmd == "submit":
        from . import launch
        if a.what == "measure":
            if not a.stage:
                raise SystemExit("submit measure needs --stage")
            path = launch.submit_measure(cfg, a.stage, a.max_tasks, a.time, fake=a.fake)
        else:
            path = launch.submit_doctor(cfg)
        if path:
            print(f"SUBMIT={path}")
    elif a.cmd == "paths":
        # for the shell scripts: selection folder, answer cap, group size, run label (<name>-<model>[-<variant>]),
        # model folder
        print(config.seldir(cfg), cfg["sampling"]["max_tokens"], cfg["target"]["group_size"], config.label(cfg),
              cfg["model"])


if __name__ == "__main__":
    main()
