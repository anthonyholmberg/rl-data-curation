"""Science references whose unit text v3.7 reads differently: a substance after the unit ("52.9 g Al"), mm Hg /
in Hg / cm H2O written apart, J/g C. Before v3.7 these were read as compound units (g·A·L, gram-henry², mm·H·g,
per coulomb), so a right answer in plain grams, mmHg or J/(g K) scored 0.

    bin/curate run python3 -m curate.diag_units data/curation/science_v1/pool.parquet
"""
import re
import sys
from collections import Counter, defaultdict

from curate.common import load_reward_module, read_parquet

_OTHER = re.compile(r"\b(?:mm|cm|in)\s+(?:of\s+)?(?:Hg|mercury|H_?2O|water)\b|\bk?g\s*[·*.]?\s*°?\s*C\b")


def main(path: str) -> None:
    rw = load_reward_module()
    rows = [r for r in read_parquet(path) if r["extra_info"].get("verifier") == "science"]
    counts, examples = defaultdict(Counter), defaultdict(list)
    for r in rows:
        src, ref = r["data_source"], r["reward_model"]["ground_truth"]
        q = rw.sci_quantity(ref)
        counts[src]["science refs"] += 1
        why = "substance label" if q and q.get("substance") else "mm Hg / cm H2O / J/g C" if _OTHER.search(ref) else None
        if why:
            counts[src][why] += 1
            if len(examples[why]) < 12:
                examples[why].append(f"[{src}] {ref!r} -> unit {q['unit'] if q else None!r}")
    for src, c in sorted(counts.items()):
        print(f"{src:20s} " + ", ".join(f"{k} {v}" for k, v in c.items()))
    for why, ex in examples.items():
        print(f"\n{why}:")
        print("\n".join(f"  {e}" for e in ex))


if __name__ == "__main__":
    main(sys.argv[1])
