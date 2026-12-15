"""Checks on a code campaign's pool and selections (CPU, reads only unless --write):

1. duplicates the pool's dedup missed, after removing what sources wrap around a statement (PrimeIntellect's
   "Solve the following coding problem using the programming language python:" ... "Now solve the problem by
   providing the code.") and math markup ($, backslashes): pairs within and across sources, and pairs that cross
   training and held-out files of each selection (a held-out problem with a near copy in training scores too high);
2. PrimeIntellect's own instruction inside the statements: how often, its variants, one prompt before and after.
   With --write, copies of every selection file without it go to <selection>/no_wrapper/ (prompts only; the
   measured pass rates were for the prompts with it).

    bin/curate run python3 tools/check_code_selection.py curate/configs/code_v1.yaml curate/configs/code_v1_g16.yaml
    ... --write
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from curate import config  # noqa: E402
from curate.common import instructions, read_parquet, write_parquet  # noqa: E402

HEAD = re.compile(r"^\s*Solve the following coding problem using the programming language \w+:?\s*", re.I)
TAIL = re.compile(r"\s*(The input will be (given via|read from) stdin[^\n]*|The function should[^\n]*|"
                  r"Now solve the problem by providing the code\.?|Read the inputs from stdin[^\n]*)\s*$", re.I)
SHINGLE, MAX_DOCS, JACCARD = 6, 30, 0.6


def strip_wrapper(text: str) -> str:
    text = HEAD.sub("", text)
    for _ in range(4):   # the tail has a few sentences, each on its own line
        new = TAIL.sub("", text)
        if new == text:
            break
        text = new
    return text.strip()


def statement(content: str, instrs: list[str]) -> str:
    for i in instrs:   # longest first
        if i and content.startswith(i):
            content = content[len(i):]
            break
    content = re.split(r"\n\n(?:Starter code:|Write your solution as a function named )", content)[0]
    return content.strip()


def tokens(text: str) -> list[str]:
    text = strip_wrapper(text).replace("$", " ").replace("\\", " ").lower()
    return re.findall(r"[a-z0-9]+", text)


def near_pairs(docs: dict[str, list[str]]) -> dict[tuple[str, str], float]:
    """Pairs with Jaccard >= JACCARD on word shingles, leaving out shingles found in more than MAX_DOCS problems
    (input/output boilerplate) on both sides of the ratio."""
    sh = {u: {hash(tuple(t[i:i + SHINGLE])) for i in range(max(1, len(t) - SHINGLE + 1))} for u, t in docs.items()}
    index = defaultdict(list)
    for u, s in sh.items():
        for h in s:
            index[h].append(u)
    common = {h for h, us in index.items() if len(us) > MAX_DOCS}
    own = {u: s - common for u, s in sh.items()}
    shared = Counter()
    for h, us in index.items():
        if 1 < len(us) <= MAX_DOCS:
            for i in range(len(us)):
                for j in range(i + 1, len(us)):
                    shared[tuple(sorted((us[i], us[j])))] += 1
    out = {}
    for (a, b), n in shared.items():
        jac = n / max(1, len(own[a]) + len(own[b]) - n)
        if jac >= JACCARD:
            out[a, b] = jac
    return out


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
    text = {r["extra_info"]["uid"]: statement(r["prompt"][0]["content"], instrs) for r in pool}
    print(f"pool: {len(pool)} problems ({', '.join(f'{k} {v}' for k, v in Counter(src.values()).items())})")

    # 1. duplicates
    exact = defaultdict(list)
    for u, t in text.items():
        exact[" ".join(tokens(t))].append(u)
    ex_pairs = {tuple(sorted((g[0], u))): 1.0 for g in exact.values() if len(g) > 1 for u in g[1:]}
    pairs = near_pairs({u: tokens(t) for u, t in text.items()})
    pairs.update(ex_pairs)
    kinds = Counter("same source" if src[a] == src[b] else "across sources" for a, b in pairs)
    by_src = Counter(" / ".join(sorted((src[a], src[b]))) for a, b in pairs)
    print(f"\n== duplicates left in the pool (Jaccard >= {JACCARD} on {SHINGLE}-word shingles after removing "
          f"wrappers and math markup): {len(pairs)} pairs, {len(ex_pairs)} of them identical")
    print("  " + ", ".join(f"{k} {v}" for k, v in kinds.items()) if pairs else "  none")
    for k, v in by_src.most_common():
        print(f"  {k}: {v}")
    for (a, b), j in sorted(pairs.items(), key=lambda x: -x[1])[:3]:
        print(f"\n  example (Jaccard {j:.2f})\n    {src[a]}: {text[a][:150]!r}\n    {src[b]}: {text[b][:150]!r}")
    partner = defaultdict(set)
    for a, b in pairs:
        partner[a].add(b)
        partner[b].add(a)

    for c in cfgs:
        sd = config.seldir(c)
        files = {p.stem: {r["extra_info"]["uid"] for r in read_parquet(p)} for p in sorted(sd.glob("*.parquet"))
                 if p.stem in ("train", "heldout", "heldout_pool", "random_baseline")}
        print(f"\n== {config.label(c)}: " + ", ".join(f"{k} {len(v)}" for k, v in files.items()))
        for a, b in [("train", "heldout"), ("train", "heldout_pool"), ("random_baseline", "heldout"),
                     ("random_baseline", "heldout_pool")]:
            if a in files and b in files:
                leak = {u for u in files[b] if partner[u] & files[a]}
                print(f"  {b} problems with a near copy in {a}: {len(leak)} of {len(files[b])}")

    # 2. PrimeIntellect's instruction
    wrapped = {u for u, t in text.items() if HEAD.search(t) or TAIL.search(t)}
    print(f"\n== statements with a source's own instruction: {len(wrapped)} "
          f"({', '.join(f'{k} {v}' for k, v in Counter(src[u] for u in wrapped).items())})")
    tails = Counter(m.group(1).strip()[:90] for u in wrapped for m in [TAIL.search(text[u])] if m)
    for t, n in tails.most_common(6):
        print(f"  {n:6d}  ...{t}")
    left = sum(1 for u in wrapped if re.search(r"\bpython\b", strip_wrapper(text[u]), re.I))
    print(f"  still naming Python after stripping: {left}")
    if wrapped:
        u = sorted(wrapped)[0]
        print(f"\n  before: {text[u][:300]!r}\n  ...{text[u][-200:]!r}\n  after:  {strip_wrapper(text[u])[:300]!r}\n"
              f"  ...{strip_wrapper(text[u])[-200:]!r}")
    if write:
        for c in cfgs:
            sd = config.seldir(c)
            out = sd / "no_wrapper"
            out.mkdir(exist_ok=True)
            for p in sorted(sd.glob("*.parquet")):
                if p.stem not in ("train", "heldout", "heldout_pool", "random_baseline"):
                    continue
                rows, n = read_parquet(p), 0
                for r in rows:
                    c0 = r["prompt"][0]["content"]
                    st = statement(c0, instrs)
                    new = strip_wrapper(st)
                    if new != st:
                        r["prompt"][0]["content"] = c0.replace(st, new, 1)
                        n += 1
                write_parquet(rows, out / p.name)
                print(f"wrote {out / p.name}: {n} of {len(rows)} prompts without the source's instruction")


if __name__ == "__main__":
    main()
