"""Checks on a code campaign's pool and selections (CPU, reads only unless --write):

1. duplicates the pool's dedup missed, comparing statements without a dataset's wrapper, starter code and math
   markup (curate/near_dups.py): pairs within and across sources, and held-out problems with a near copy in the
   training set or the random baseline of each selection (select.exclude_near_copies prevents those);
2. PrimeIntellect's own instruction around its statements: how many, one prompt before and after. With --write,
   copies of every selection file without it go to <selection>/no_wrapper/ (prompts only; the measured pass
   rates were for the prompts with it).

    bin/curate run python3 tools/check_code_selection.py curate/configs/code_v1.yaml curate/configs/code_v1_g16.yaml
    ... --write
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curate import config  # noqa: E402
from curate.common import instructions, read_parquet, write_parquet  # noqa: E402
from curate.near_dups import JACCARD, near_pairs, partners, statement_of, strip_source_wrapper, tokens, wrapped  # noqa: E402

FILES = ("train", "heldout", "heldout_pool", "random_baseline")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    if not args:
        raise SystemExit(__doc__)
    cfgs = [config.load(a) for a in args]
    cfg = cfgs[0]
    instrs = instructions(cfg)
    pool = read_parquet(config.pooldir(cfg) / "pool.parquet")
    src = {r["extra_info"]["uid"]: r["data_source"] for r in pool}
    text = {r["extra_info"]["uid"]: statement_of(r["prompt"][0]["content"], instrs) for r in pool}
    print(f"pool: {len(pool)} problems ({', '.join(f'{k} {v}' for k, v in Counter(src.values()).items())})")

    # 1. duplicates
    pairs = near_pairs({u: tokens(t) for u, t in text.items()})
    same = sum(1 for j in pairs.values() if j >= 1.0)
    print(f"\n== duplicates left in the pool (Jaccard >= {JACCARD} on word shingles, statements without wrappers, "
          f"starter code and math markup): {len(pairs)} pairs, {same} of them identical")
    kinds = Counter("same source" if src[a] == src[b] else "across sources" for a, b in pairs)
    print("  " + (", ".join(f"{k} {v}" for k, v in kinds.items()) or "none"))
    for k, v in Counter(" / ".join(sorted((src[a], src[b]))) for a, b in pairs).most_common():
        print(f"  {k}: {v}")
    for (a, b), j in sorted(pairs.items(), key=lambda x: -x[1])[:3]:
        print(f"\n  example (Jaccard {j:.2f})\n    {src[a]}: {text[a][:150]!r}\n    {src[b]}: {text[b][:150]!r}")
    part = partners(pairs)
    for c in cfgs:
        sd = config.seldir(c)
        files = {p.stem: {r["extra_info"]["uid"] for r in read_parquet(p)} for p in sorted(sd.glob("*.parquet"))
                 if p.stem in FILES}
        print(f"\n== {config.label(c)}: " + ", ".join(f"{k} {len(v)}" for k, v in files.items()))
        for a, b in [("train", "heldout"), ("train", "heldout_pool"), ("random_baseline", "heldout"),
                     ("random_baseline", "heldout_pool")]:
            if a in files and b in files:
                leak = {u for u in files[b] if part.get(u, set()) & files[a]}
                print(f"  {b} problems with a near copy in {a}: {len(leak)} of {len(files[b])}")

    # 2. PrimeIntellect's instruction
    wr = {u for u, t in text.items() if wrapped(t)}
    print(f"\n== statements wrapped in a dataset's own instruction: {len(wr)} "
          f"({', '.join(f'{k} {v}' for k, v in Counter(src[u] for u in wr).items()) or 'none'})")
    left = sum(1 for u in wr if "Now solve the problem" in strip_source_wrapper(text[u]))
    print(f"  ending not recognized (left in place): {left}")
    if wr:
        u = sorted(wr)[0]
        after = strip_source_wrapper(text[u])
        print(f"\n  before: {text[u][:200]!r}\n   ...{text[u][-160:]!r}\n  after:  {after[:200]!r}\n   ...{after[-160:]!r}")
    if write:
        for c in cfgs:
            sd = config.seldir(c)
            out = sd / "no_wrapper"
            out.mkdir(exist_ok=True)
            for p in sorted(sd.glob("*.parquet")):
                if p.stem not in FILES:
                    continue
                rows, n = read_parquet(p), 0
                for r in rows:
                    c0 = r["prompt"][0]["content"]
                    st = statement_of(c0, instrs)
                    new = strip_source_wrapper(st)
                    if new != st:
                        r["prompt"][0]["content"] = c0.replace(st, new, 1)
                        n += 1
                write_parquet(rows, out / p.name)
                print(f"wrote {out / p.name}: {n} of {len(rows)} prompts without the dataset's instruction")


if __name__ == "__main__":
    main()
