# smoke_science_v1: the science smoke set on Prelude-SFT-Propella-Excellent-v0.2 (Dec 2026)

The first science measurement: 287 problems of seven kinds, measured on the Dell GB10s to decide what science_v1
curates. Config `curate/configs/smoke_science.yaml`, frozen set `smoke/sets/smoke_science_v1.parquet`. Numbers from
the v3.6 reward (answers of v3.5 rescored).

**In short:** numbers with units (WebInstruct physics and chemistry) and WildSci's 10-option questions give real,
selectable signal; expressions, biology/engineering, WebInstruct's own multiple choice and OpenScience's 4-option
questions much less. Tolerance 2% fits. One in six open answers gives no final answer the reward can read.

## Setup

- Model: `openeurollm/Prelude-SFT-Propella-Excellent-v0.2` (9B), thinking off, temperature 1.0, top-p 1.0, answers
  up to 4,096 tokens. Stage A 4 answers per problem, stage B 8 more for 251 of 287.
- Prompts: "Solve the following science problem. Explain your reasoning and put the final answer in \boxed{}, with
  its unit if it has one." / "Answer the following multiple-choice question. Explain your reasoning and put only the
  letter of the correct option in \boxed{}."
- Reward: `grpo/reward.py` science (number and unit, converted, 2% relative error or the reference's own rounding,
  at most 5%) and mcqa (the boxed letter).
- Decontaminated against GPQA (extended), MMLU-Pro, MMLU, SuperGPQA, SciBench, OlympiadBench physics, WebInstruct's
  test split: 13-gram, exact and near matches.

| source | license | what | pool |
|---|---|---|---|
| TIGER-Lab/WebInstruct-verified, Physics / Chemistry / Biology+Engineering+Other STEM | apache-2.0 | numbers (with units) | 85 / 55 / 15 |
| same, Physics+Chemistry, Expression | apache-2.0 | symbolic answers (math-verify) | 32 (13 of 45 references unparseable) |
| same, Multiple Choice | apache-2.0 | 4-6 options in the question | 20 |
| JustinTX/WildSci, all_aligned / majority_aligned | CC BY 4.0 | 10 options | 25 / 25 |
| nvidia/OpenScience, OS-Q2.5-32B-4 | CC BY 4.0 | 4 options, R1 labels | 30 (1 turned open) |

## Results

All answers of stages A and B. (The spreads here are from the v3.6 estimator, about 9% low; see
[science_v1.md](science_v1.md).) `spread`: how much the problems' true pass rates differ (variance of the measured
rates beyond binomial noise, over p(1-p)); near 0 every problem has about the same pass rate, so a mixed group is
luck and the selection can't tell problems apart.

| source | problems | pass rate | E[mixed@8] | spread | tokens | science_v1 |
|---|---|---|---|---|---|---|
| wi_chemistry | 55 | 0.47 | 0.65 | 0.42 | 766 | yes |
| wildsci_majority | 25 | 0.49 | 0.59 | 0.42 | 426 | yes |
| wi_physics | 85 | 0.29 | 0.63 | 0.32 | 883 | yes |
| wildsci_all | 25 | 0.79 | 0.59 | 0.30 | 399 | yes |
| openscience | 30 | 0.41 | 0.84 (raw 0.98) | 0.16 | 396 | no |
| wi_bio_eng | 15 | 0.10 | 0.54 | 0.13 | 642 | no |
| wi_mc | 20 | 0.34 | 0.55 (raw 0.90) | 0.07 | 561 | no |
| wi_expression | 32 | 0.10 | 0.26 | 0.00 | 843 | no |

Selection of 100: expected mixed groups 0.82, random baseline 0.57, measured pool 0.60.

**Multiple choice.** With k options a model that knows nothing is right 1/k of the time; the selection uses the
knowledge part q = (p - 1/k)/(1 - 1/k). For OpenScience the correction removed no problem (29 eligible either way):
it works on posteriors shrunk to the source's mean, and its problems sit close to it (spread 0.16). The spread is
the better test. WildSci's 10 options behave like open problems (spread 0.30-0.42, answers ~400 tokens). No
position bias in the letters picked; 2 problems where most answers agree on one wrong letter.

**Tolerance.** Pass rate at 0.5% / 1% / 2% / 5% / 10% relative error: 0.277 / 0.312 / 0.336 / 0.357 / 0.371. Up to
2% are answers with other constants or rounding; beyond it mostly wrong answers (near misses such as 4.2e-9 for
4.4e-9 J, 0.78 m for 73.3 cm). Kept at 2% with the rounding allowance (3 answers right only through it).

**Units** (complete open answers): same unit 44%, converted 5.6%, no unit 36% (read in the reference's unit; 26% for
references with a unit), unknown unit 4%, a unit of another kind 2% (scored 0), not a number 5%.

**Final answers** (complete open answers): boxed 72%, closing "answer is" line 3.6%, after "Final Answer:" 3.3%,
`####` 0.7%, several different values 3.2%, none 17% (prose conclusions without a marker). 69 answers scored right
without a box.

**Expressions.** Mostly wrong answers, but the reward also misses some right ones (`v(t) = a t` for `v = at`,
`s(t) = 4\cos t - ...` for `s(t)=4cos(t)-...`), and a third of the references are plain-text formulas math-verify
can't read (`Bωl²/2`).

**Compute.** Stage A 3,510 answers per GPU-hour, stage B 4,654 (whole stages, so below mid-run rates).

## What the pool build fixed (v3.3 -> v3.5)

- 13-gram decontamination hashed to 32 bits: ~6% of long problems were flagged by chance (WildSci 659 of 11.7k, all
  checked examples collisions). Now 64-bit; affects math and code pools too.
- WebInstruct `{eq}...{/eq}` markup, more multiple-choice option formats, references of 0, WildSci's four vote
  categories (only all_aligned and majority_aligned used).

## Decisions for science_v1

WebInstruct physics (14k) and chemistry (8k) numbers with units, WildSci all_aligned and majority_aligned (6k each):
34k candidates, selection of 8,000 for G = 8 (and a G = 16 variant). Tolerance 2%, units converted.
