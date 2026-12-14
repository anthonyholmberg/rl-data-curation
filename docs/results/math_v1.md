# math_v1: math for Prelude-SFT-Propella-Excellent-v0.2 (Dec 2026)

The first campaign: math training data for an OpenEuroLLM GRPO run, measured on three Dell GB10s.
Configs: `curate/configs/smoke.yaml` (now `smoke_math.yaml`), `curate/configs/math_v1.yaml`, `curate/configs/math_v1_g16.yaml`.
Measured with the first version of this repo (one model, GB10 only); its folders map to `data/curation/<name>/prelude-9b/` now (`bin/curate migrate`).

**In short:** the pipeline's predictions held up in training (85% mixed groups predicted for the selection,
84% seen; 57% vs 58% for a random sample). In a 60-step comparison, the curated run improved on all three test sets
while the random run stayed flat. With larger groups the curation's lead shrinks but stays large: predicted 94% vs
71% mixed groups at G = 16, and 98% vs 80% at G = 32.

## Setup

- Model: `openeurollm/Prelude-SFT-Propella-Excellent-v0.2` (9B, Qwen3 architecture).
- Prompt: "Solve the following math problem. Explain your reasoning and put the final answer in \boxed{}.",
  chat template with thinking off. Sampling at temperature 1.0, top-p 1.0, answers up to 4,096 tokens.
- Reward: `grpo/reward.py` (math-verify based).
- Decontaminated against GSM8K test, MATH-500, AIME 24/25, AMC 23, GSM-Symbolic (main, P1, P2), MGSM-en,
  OlympiadBench, Minerva, and a local copy of the INTELLECT-3 test set.

| Source | Size | Answers | Difficulty label | License | Measured |
|---|---|---|---|---|---|
| open-r1/DAPO-Math-17k-Processed (en) | 14.1k | integers | - | Apache-2.0 (see original) | 4,000 |
| agentica-org/DeepScaleR-Preview-Dataset | 40.3k | short LaTeX | - | MIT | 3,965 |
| zwhe99/DeepMath-103K | 103k | short LaTeX | difficulty levels ~3-9 | MIT | 5,830 |
| SynthLabsAI/Big-Math-RL-Verified (gated) | 251k | closed form | Llama-3.1-8B solve rate | Apache-2.0 | 7,615 (no GSM8K) |
| POLARIS-Project/Polaris-Dataset-53K | 53k | mixed | R1-Distill-7B pass rate (k/8) | Apache-2.0 | 3,796 |
| DigitalLearningGmbH/MATH-lighteval | 7.5k train | boxed in solution | level 1-5 | MIT | 4 (levels 3-5, after dedup and decontamination) |
| open-r1/OpenR1-Math-220k | 94k | mixed | - | Apache-2.0 | 3,786 word problems |
| nvidia/AceReason-Math | 49.6k | short | - | CC BY 4.0 | off: mostly duplicates of the above |
| apple/ml-macereason-math (14 languages) | 140k | short | - | CC BY-NC-ND 4.0 | off: license |

The sources overlap a lot (AIME, AMC, Omni-MATH and olympiad problems appear in several). The only ready-made
multilingual set found is non-commercial with no derivatives, so translated problems would need our own translation.

## Smoke campaign (300 problems, DAPO and DeepMath)

- Prelude solved 25% of DAPO answers (53% of problems 0/4) and 44% of DeepMath's.
- Of the problems with 0/4 in stage A, 43 of 127 were mixed in stage B: a 0/4 screen alone would have discarded a
  third of the hard but learnable problems.
- Possible reward misses: 0.2% of answers, nearly all final answers without a box.
- DeepMath's difficulty label separates only its easiest bin (pass rate 0.59 vs ~0.35-0.39).

## Measurement

| Stage | Problems x answers | Node-hours | Throughput |
|---|---|---|---|
| A | 28,997 x 4 | 14.2 | ~1,550 tokens/s per node (vLLM streaming, 512 sequences at once) |
| B | 15,000 x 8 | 13.9 | same |

Pass rates in stage A (share of answers right): Big-Math 0.66, DeepMath 0.42, DeepScaleR 0.30, OpenR1 0.29, DAPO 0.23,
Polaris 0.21.

- 1,258 of 2,931 stage-B problems with 0/4 in stage A turned out mixed.
- Most problems first flagged `reward_suspect` were multi-part questions whose reference holds one part's answer
  (the model answers every part). They now get their own status, `multi_part`, from the model's answers.
- Big-Math's Llama-8B solve rate tracks Prelude's pass rate (0.89 for the easiest fifth down to 0.25 for the
  hardest): a usable prefilter next time. Polaris' label doesn't.

## Selection for groups of 8

15,586 problems eligible (posterior mean pass rate 0.05-0.9, expected share of mixed groups at least 0.4). Selected
8,000, leaning towards harder problems (bin shares 0.3 / 0.3 / 0.25 / 0.15 over pass rate 0-0.25-0.5-0.75-1), at most
35% from one source. Predicted share of mixed groups of 8: selection 0.85, random baseline 0.57.

## 60-step comparison (LoRA GRPO on the GB10s)

Both runs: 60 steps of 24 problems x 8 answers, LoRA rank 32, lr 1e-5, three nodes, same test sets (128 problems
each, 4 answers at temperature 0.6 / top-p 0.95).

| | Curated | Random |
|---|---|---|
| Mixed groups, mean over 60 steps (predicted) | **84%** (85%) | 58% (57%) |
| All wrong / all right | 9% / 6% | 28% / 14% |
| Held-out, step 0 -> 60 | 52.5% -> 58.8% (**+6.3**) | 57.2% -> 56.4% (-0.8) |
| MATH-500, step 0 -> 60 | 73.4% -> 75.0% (+1.6) | 72.1% -> 72.5% (+0.4) |
| GSM8K, step 0 -> 60 | 86.5% -> 89.6% (+3.1) | 87.7% -> 86.9% (-0.8) |

The step-0 scores of both runs come from the same untrained model, yet held-out differed by 4.7 points: single
numbers carry that much noise with 128 problems. The pattern is what convinces: the signal matched the prediction
in both runs, all three test sets favour the curated run, and its held-out score rose at every round. Caveat: the
held-out set is drawn from the eligible problems, so it resembles the curated data; the later G = 16 run adds a
neutral held-out set.

## Group size (2,000 problems topped up to 32 answers)

A random sample of the measured pool, spread over sources like the pool. Exact shares for every G from the 32
answers; "predicted" is what the pipeline estimated from stages A/B (4-12 answers) for the same problems.

| G | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Solved at least once | 41% | 52% | 63% | 71% | 78% | 84% |
| Mixed groups, random problems: measured | 0% | 23% | 43% | 58% | 71% | 80% |
| Mixed groups, random problems: predicted | 0% | 23% | 42% | 57% | 69% | 77% |
| Mixed groups, selection (G = 8): predicted | 0% | 37% | 67% | 85% | 94% | 98% |

- Each doubling of G helps less (+12, +10, +9, +7, +6 points solved). About 12-16% of the pool is out of reach.
- Never solved in 32 answers: 16% overall; Polaris 27%, DAPO 26%, DeepScaleR and OpenR1 20%, DeepMath 11%,
  Big-Math 5%. Always solved: 4%.
- Wasted answers (groups that aren't mixed) at G = 8 / 16 / 32: random 42% / 29% / 20%, curated (predicted)
  15% / 6% / 2%. The gap in points shrinks with G, but the ratio grows (3x, 5x, 10x less waste).
- The predictions stay within 3 points of the measurement up to G = 32, slightly low at large G.

## Selection for groups of 16 (`math_v1_g16`)

Same measurements, `target.group_size: 16`, band 0.03-0.95, 500-problem held-out set plus a 500-problem neutral
held-out set. 23,114 problems eligible; 8,000 selected. Predicted share of mixed groups of 16: selection 0.94, random
baseline 0.68, neutral held-out 0.70 (the whole pool: 0.68).

A 200-step comparison at G = 16 (12 problems x 16 answers per step, test sets of 500) started on 9 Dec 2026.

## Lessons for running on the GB10s

- vLLM in measurement: eager mode (torch.compile hung), Triton attention (FlashAttention kernels crashed with the
  driver), 512 sequences at once, streaming engine: ~4x faster than fixed chunks.
- Scoring runs in threads, and vLLM starts before the reward is imported (forked CUDA fails).
- Comparison runs with 4,096-token answers ran out of memory on two nodes with vLLM at 45%. Three nodes with vLLM at
  35% peaked at 101 GB on the head node (the two-node run crashed at 117 GB): about 7.5 minutes per step.
