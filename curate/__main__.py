"""python -m curate <command> <config.yaml> [options]     (commands: curate/__init__.py; walkthrough: README.md)"""
import argparse

from . import config

COMMANDS = [
    ("pool", "build the candidate pool: load, filter, dedup, decontaminate, audit references (CPU)"),
    ("measure", "sample and score answers (GPU; normally through curate/submit_measure.sh)"),
    ("status", "measurement progress and time left (CPU)"),
    ("plan-b", "choose the problems that get stage B's extra answers (CPU)"),
    ("estimate", "pass-rate posteriors, learning signal and answer audit (CPU)"),
    ("rescore", "score saved answers again with the current reward (CPU)"),
    ("select", "choose the training set, held-out set(s) and random baseline (CPU)"),
    ("report", "write report.md (CPU)"),
    ("plan-c", "group-size check: sample problems to top up to --answers answers each (CPU)"),
    ("scaling", "group-size check: pass@G and mixed groups@G, measured vs predicted (CPU)"),
    ("test-sets", "write the test sets for comparison runs (CPU)"),
    ("compare", "learning signal and test scores of comparison runs (CPU)"),
    ("plan-shards", "helper for curate/submit_measure.sh"),
    ("paths", "helper for curate/submit_comparison.sh"),
]


def main():
    p = argparse.ArgumentParser(prog="python -m curate", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True, metavar="command")
    for name, help_ in COMMANDS:
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("config", help="campaign config, e.g. curate/configs/smoke.yaml")
        if name in ("measure", "rescore", "plan-shards"):
            sp.add_argument("--stage", required=True, help="A, B, or C<answers> (top-up stage, e.g. C32)")
        if name == "measure":
            sp.add_argument("--shard", type=int, default=0)
            sp.add_argument("--num-shards", type=int, default=1)
            sp.add_argument("--fake", action="store_true", help="no GPU: made-up answers (tests, dry runs)")
        if name == "compare":
            sp.add_argument("runs", nargs="+", help="run names, e.g. cur-math_v1-curated cur-math_v1-random")
        if name in ("plan-c", "scaling"):
            sp.add_argument("--answers", type=int, help="answers per problem (default scaling.answers)")
        if name == "test-sets":
            sp.add_argument("--out", help="folder for the files (default <selection folder>/test_sets)")
            sp.add_argument("--per-set", type=int, help="problems per set (default test_sets.per_set)")
    a = p.parse_args()
    cfg = config.load(a.config)
    if a.cmd == "pool":
        from .pool import build
        build(cfg)
    elif a.cmd == "measure":
        from .measure import run
        run(cfg, a.stage, a.shard, a.num_shards, fake=a.fake)
    elif a.cmd == "status":
        from .measure import status
        status(cfg)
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
    elif a.cmd == "plan-shards":
        from .measure import plan_shards
        plan_shards(cfg, a.stage)
    elif a.cmd == "paths":
        # for the shell scripts: selection folder, answer cap, group size, run label (<name> or <name>-<variant>)
        print(config.seldir(cfg), cfg["sampling"]["max_tokens"], cfg["target"]["group_size"], config.label(cfg))


if __name__ == "__main__":
    main()
