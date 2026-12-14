# Smoke sets

A smoke set is a small, **frozen** campaign: the same few hundred problems, prompt and sampling every time. It has
two jobs:

- **a new cluster or setup:** it runs the whole pipeline end to end in about one GPU-hour and measures answers per
  GPU-hour, which sizes a real campaign there; measured on two clusters it is the cross-site check (docs/sites.md);
- **a new model** (Prelude 9B now, the 30B and 80B+ models later): the standard first measurement. Because the
  problems are frozen, the results line up with every model measured before (`compare-models`), and they answer
  the questions a campaign for that model has to settle first: which sources are too easy or too hard for it, how
  long its answers are, how many are cut off, how its learning signal grows with the group size.

## What is frozen

`smoke/sets/<name>.parquet` is a pool, saved by `bin/curate freeze`; `<name>.json` next to it records its sha256,
the sources with the dataset commit each was downloaded at, the instruction, and the funnel. A campaign that sets
`frozen_pool:` measures exactly these problems on any cluster, without downloading the sources; a changed file is
refused. If the campaign's instruction differs from the frozen one, the prompts are re-rendered (the problems stay).

The prompt, sampling and group size are fixed by the campaign config. Changing them makes a new smoke version
(`smoke_math_v2`): results of different versions don't compare.

| Set | Campaign | Problems | Status |
|---|---|---|---|
| `smoke_math_v1` | `curate/configs/smoke_math.yaml` | 300 (DAPO 150, DeepMath 150) | to freeze: first `pool` on the GB10s, then `bin/curate freeze curate/configs/smoke_math.yaml` |
| `smoke_code_v1` | `curate/configs/smoke_code.yaml` | 300 (TACO stdio 75, TACO function 75, PrimeIntellect 75, LeetCode 75) | to freeze: first `pool` on the GB10s, then `bin/curate freeze curate/configs/smoke_code.yaml`. Answers the two code questions (docs/code.md) |
| `smoke_science_v1` | `curate/configs/smoke_science.yaml` | 300 (WebInstruct numbers 155, expressions 45, multiple choice 20; WildSci 25 + 25; OpenScience 30) | to freeze: first `pool` on the GB10s, then `bin/curate freeze curate/configs/smoke_science.yaml`. Answers the science questions (docs/science.md) |

## Protocol, per model and cluster

```bash
C=curate/configs/smoke_math.yaml
M=prelude-9b                                  # a profile in models/
bin/curate fetch $C --model $M                # login node: model (and data, if the set isn't frozen yet)
bin/curate doctor $C --model $M --gpu         # does it load and generate?
bin/curate pool $C                            # the frozen set
bin/curate submit-measure $C A --model $M
bin/curate plan-b $C --model $M  &&  bin/curate submit-measure $C B --model $M
bin/curate estimate $C --model $M
bin/curate plan-c $C --model $M               # the whole set topped up to 32 answers (scaling: in the campaign)
bin/curate submit-measure $C C32 --model $M
bin/curate scaling $C --model $M
bin/curate select $C --model $M
bin/curate report $C --model $M               # report.md + summary.json in data/curation/smoke_math/<model>/
bin/curate compare-models $C --out smoke/results_math_v1.md   # every model measured so far, side by side
```

The same for code with `C=curate/configs/smoke_code.yaml` (and `--out smoke/results_code_v1.md`), and for science
with `C=curate/configs/smoke_science.yaml` (`--out smoke/results_science_v1.md`). Its `pool`
also runs the reference audit on the CPUs (a few minutes), and its report adds the code sections (docs/code.md).

Each measurement task records what it ran with (`measure/<stage>/runs.jsonl`: site, model revision, GPUs, vLLM and
torch versions, a hash of the code and of the reward), and `summary.json` carries it, so a result can always be
traced to the exact setup.

## Reading the comparison

- **pass rate and the 0-right / all-right shares per source:** a bigger model moves problems from "0 right" to
  "mixed" to "all right". A source that is mostly all-right for a model gives it little signal: leave it out or
  lower its `max_problems` in that model's campaign.
- **expected mixed groups at G** and the measured **mixed groups at G** (scaling): how much signal a random problem
  of each source gives; with the measured curve, the group size worth training with.
- **mean answer tokens, cut off:** whether `max_tokens` fits the model (thinking models need more).
- **answers per GPU-hour:** what a full campaign costs for this model on this cluster.
