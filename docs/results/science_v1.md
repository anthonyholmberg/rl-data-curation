# science_v1: science GRPO data for Prelude-SFT-Propella-Excellent-v0.2 (Dec 2026)

The first full science curation: 34,000 candidate problems measured on the Dell GB10s, from which 8,000 were
selected for a GRPO run with groups of 16. Configs `curate/configs/science_v1.yaml` (G = 8) and
`curate/configs/science_v1_g16.yaml` (G = 16, the one to train on). Numbers from the v3.7.1 code: the answers of
stages A and B rescored with the v3.7 reward, selection with `select.require_mixed`.

**In short:** the selection's expected share of mixed groups of 16 is 0.96 against 0.78 for a random draw of the
same pool (an upper bound, see below). Chemistry and physics numbers with units carry most of the signal; WildSci's
10-option questions are easier and less varied. The measurement found a reward bug (substances after units, `52.9 g
Al`), a biased spread estimator, and a selection that filled its top band with problems never seen wrong; all three
are fixed and the numbers here are after the fixes.

## Setup

- Model: `openeurollm/Prelude-SFT-Propella-Excellent-v0.2` (9B), thinking off, temperature 1.0, top-p 1.0, answers
  up to 4,096 tokens (cut-off answers score 0). vLLM, one GPU per instance, 3 GB10s via Slurm.
- Stage A: 4 answers for each of the 34,000 problems (5 WildSci problems skipped as too long for the prompt limit).
  Stage B: 8 more for 15,000 problems, the ones most likely mixed (`skip_all_right`).
- Prompts and reward as in [smoke_science_v1.md](smoke_science_v1.md): science (number and unit, converted, 2%
  relative error or the reference's own rounding, at most 5%) and mcqa (the boxed letter, chance-corrected in the
  selection).
- Decontaminated against GPQA, MMLU-Pro, MMLU, SuperGPQA, SciBench, OlympiadBench physics and WebInstruct's test
  split (13-gram, exact and near): 488 problems dropped, 452 of them physics.

| source | license | what | clean | measured |
|---|---|---|---|---|
| TIGER-Lab/WebInstruct-verified, Physics | apache-2.0 | numbers (with units) | 36,387 | 14,000 |
| same, Chemistry | apache-2.0 | numbers (with units) | 14,409 | 8,000 |
| JustinTX/WildSci, all_aligned | CC BY 4.0 | 10 options | 13,549 | 6,000 |
| JustinTX/WildSci, majority_aligned | CC BY 4.0 | 10 options | 11,719 | 6,000 |

Symbolic answers, text, multi-part answers and very long references were dropped from WebInstruct (1,228 physics,
463 chemistry); WildSci needed 638 LaTeX commands put back that JSON escaping had broken (`\times` as tab + `imes`).

## Results

Stage A, 4 answers per problem. `spread`: how much the problems' true pass rates differ (intraclass correlation,
0 = every problem alike, a mixed group is luck); from stage A only, since stage B picked its problems.

| source | problems | pass rate | 0/4 | mixed | 4/4 | E[mixed@16] | spread | tokens | cut off |
|---|---|---|---|---|---|---|---|---|---|
| wi_chemistry | 8,000 | 0.38 | 36% | 51% | 13% | 0.79 | 0.40 | 939 | 6.5% |
| wi_physics | 14,000 | 0.24 | 51% | 44% | 4% | 0.72 | 0.33 | 1,066 | 8.7% |
| wildsci_all | 5,999 | 0.75 | 5% | 50% | 45% | 0.79 | 0.27 | 432 | 0.4% |
| wildsci_majority | 5,996 | 0.54 | 14% | 65% | 20% | 0.87 | 0.27 | 492 | 0.5% |

**Selection (G = 16).** 8,000 training problems of 16,577 eligible (posterior pass rate in [0.03, 0.95], expected
mixed share at least 0.4, seen both right and wrong, audit ok), 500 held out from the eligible problems, 500 held
out from the whole pool (neutral), and a random baseline of 8,000.

| | expected mixed groups of 16 |
|---|---|
| selection | 0.96 |
| random baseline | 0.78 |
| whole measured pool | 0.77 |

The selection's figure is an upper bound: problems picked for looking mixed regress towards their source's mean.

| source | problems | share | | posterior pass rate | problems |
|---|---|---|---|---|---|
| wi_physics | 3,600 | 45% (cap) | | 0.00-0.25 | 2,000 |
| wi_chemistry | 2,141 | 27% | | 0.25-0.50 | 2,000 |
| wildsci_majority | 1,778 | 22% | | 0.50-0.75 | 3,049 |
| wildsci_all | 481 | 6% | | 0.75-1.00 | 951 |

7,998 of the chosen problems rest on 12 answers, 2 on 4 (mixed in stage A, past stage B's cap). Mean answer length
840 tokens. The top band is short because only 951 problems above 0.75 had been seen wrong; its places went to
0.50-0.75.

**Multiple choice.** Chance correction barely matters with 10 options. No position bias (each letter picked 9-11%,
references 10%). 149 problems where at least 60% of the answers agree on one wrong letter: a misconception or a
wrong model-written label.

**Tolerance.** Pass rate of the 21,999 numeric problems at 0.5% / 1% / 2% / 5% / 10% relative error: 0.272 /
0.312 / 0.351 / 0.386 / 0.407 (smoke: 0.277 / 0.312 / 0.336 / 0.357 / 0.371). Scored now (2% plus the rounding
allowance): 0.358. The rise past 2% is steeper than in the smoke set, but the near misses read are wrong answers
(109.5° for 120°, 2.85 for 3.04e-18 C); kept at 2%. Problems with many near misses are marked reward_suspect and
left out (747 chemistry, 540 physics).

**Final answers** (complete open answers): boxed 84.5%, closing answer line 2.0%, after "Final Answer:" 1.8%,
`####` 0.3%, several different values 2.4%, none 8.9% (smoke: 17%).

**Units:** same unit 52%, converted 7.3%, no unit 33% (read in the reference's unit), unknown unit 1.4%, another
kind of unit 2.1% (scored 0), not a number 3.1%.

**Difficulty labels.** WebInstruct's own difficulty tracks the pass rate: physics 0.46 / 0.35 / 0.17 and
chemistry 0.57 / 0.49 / 0.27 from easier to harder labels. Usable to prefilter a later campaign.

**Compute.** Stage A 135,980 answers, 112M tokens, 29.1 GPU-hours; stage B 120,000 answers, 98M tokens, 24.4
GPU-hours (planned 25.7). About 1,100 tokens/s per GPU, 4,700-4,900 answers per GPU-hour.

## What the measurement fixed (v3.7 -> v3.7.1)

- **Reward: a substance after the unit.** `52.9 g Al` was read as g·A·L, `4.0 g H2` as gram-henry², `12 g C` as
  gram-coulomb, `2.5 mol O2` not as a number; `760 mm Hg` as mm·henry·gram and `J/g C` as per coulomb. A right
  answer in plain grams, moles or mmHg scored 0. Found through a near miss in the report (`53.00 g` for `52.9 g Al`,
  "unit mismatch"); the pool's checks missed it because the reference was misread the same way on both sides.
  Rescoring changed little (reward_suspect 773 -> 747 chemistry), but training uses the same reward.
- **Spread estimator.** Subtracting p(1-p)/n as noise left var(p_i)(1 - 1/n): 25% low at 4 answers, 8% at 12. Now
  unbiased (checked on simulated problems). The smoke report's spreads are about 9% low.
- **Spread from stage A only.** Pooling A with B, which went to problems mixed in A, shrank the variance (physics
  0.23 pooled against 0.33).
- **`select.require_mixed`.** Stage B skips problems with all 4 answers right, so the top pass-rate band filled with
  them: 1,183 of the first g16 selection were chosen on 4 answers and the source's prior. Now only problems seen both
  right and wrong are eligible.

## Notes for the next campaign

- **Stage B never reached the 0/4 problems.** About 17,000 problems were mixed in stage A, more than the 15,000 cap,
  so whether the 0/4 problems (51% of physics) are hard but learnable is unmeasured. Reserve part of stage B for them.
- **WildSci all_aligned is mostly easy** (45% at 4/4): measure less of it; majority_aligned has the best E[mixed@16]
  of all four sources (0.87).
- Physics is capped at 45% with plenty left over (36k clean); WebInstruct's difficulty label can steer what is
  measured.
- Still to do: put back LaTeX commands broken into `\n` (`\nu`, `\nabla`, `\neq`), pin `model_revision` in
  `models/prelude-9b.yaml`.
- The training run must use this repo's `grpo/reward.py` from v3.7 on; `reward_sha` in summary.json records stage
  A's original reward, since rescoring keeps the provenance.

Files: `data/curation/science_v1/prelude-9b/selections/g16/` (train, heldout, heldout_pool, random_baseline,
report.md, summary.json).
