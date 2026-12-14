# Method

What each stage does and why. The commands are in the [README](../README.md); every setting is in
[configuration.md](configuration.md).

## The learning signal

GRPO samples G answers per problem, scores them, and pushes the model towards the answers that scored above the
group's mean. If all G answers are right, or all wrong, every answer equals the mean and the group teaches
nothing. For a problem the model solves with probability p, a group of G answers is mixed with probability

    signal(p) = 1 - p^G - (1 - p)^G

At G = 8 that is near 1 for p between about 0.2 and 0.8, and it falls quickly towards p = 0 and p = 1.
Larger groups widen the useful range: a problem solved 1 time in 20 gives a mixed group 34% of the time at G = 8,
56% at G = 16 and 81% at G = 32. So the selection has to be made for the target run's group size
(`target.group_size`).

## Two measuring stages

Measuring every candidate with 12-16 answers would cost 3-4 times more than needed: after 4 answers, most
problems are clearly too easy or too hard. Stage A gives every problem 4 answers. `plan-b` then picks the problems
where more answers could change the decision (posterior chance of being in the learnable band at least
`stage_b.min_band_prob`, most likely first, up to `stage_b.max_problems`), and stage B gives them 8 more.

## A posterior instead of k/n

A problem the model solves 1 time in 10 gets 0 right out of 4 a third of the time: exactly the hard but learnable
problems a 0/4 rule would throw away. In math_v1, 1,258 of 2,931 problems with 0/4 in stage A turned out mixed
in stage B. So each problem's pass rate gets a Beta posterior. Its prior is fitted per source from stage A
(empirical Bayes): in a source where the model is usually hopeless, a 0/4 is shrunk towards 0; in one where it is
often half right, it isn't. From the posterior:

- `mean`: the expected pass rate (the selection's band and difficulty bins use it);
- `p_band`: the chance that the pass rate is inside the learnable band (picks stage B, orders the selection);
- `signal`: the expected chance that a group of G answers is mixed (the selection requires `select.min_signal`).

The posteriors are calibrated: on 2,000 problems with 32 answers each, the predicted share of mixed groups was
within 3 points of the measured one for every G from 2 to 32, and slightly pessimistic at large G
([results](results/math_v1.md)).

## Rewards that can be trusted, before any GPU time

In `pool` (`curate/answers.py`):

- Reference answer types: multiple choice and yes/no are out by default (a guess is right 25-50% of the time, so
  the reward is mostly noise), and so are text answers, several answers in one ("2 or 3"), proofs, empty or very
  long references, and numbers with a base subscript (math-verify reads `66_7` as 66).
- Every sampled reference goes through the real reward, `grpo/reward.py`: the boxed reference must score 1,
  math-verify must be able to parse it (the reward's exact-text fallback would otherwise let a broken reference
  like `\frac{1}{` through, and then only a verbatim copy could ever score), and a nearby wrong answer and a
  non-answer must score 0.

## And after sampling

In `estimate`, per problem:

- **possible reward misses:** complete answers that scored 0 although their boxed value (or last number, if
  nothing is boxed) equals the reference. Above `audit.max_miss_rate`, the problem is `reward_suspect`;
- **mostly cut off:** most answers hit the length cap (`mostly_cut_off`);
- **multi-part:** most answers box several different values, typically a multi-part question whose reference
  holds one part's answer (`multi_part`).

All three are left out of the selection. The report shows examples. If they reveal a reward bug, fix the reward,
add a test case, and `rescore` the saved answers without new sampling. The report also counts answers in GSM8K's
`####` format per source, a sign that the model trained on GSM8K.

## Contamination

Problems that share any 13-word sequence with a problem of an evaluation set, or are near duplicates of one
(MinHash), are removed (`decontaminate.evalsets`). A set that fails to load is listed at the top of the report,
not silently skipped. Add your project's own evaluation suite to the list.

## Selection

From the problems the audit kept, the eligible ones have a posterior mean pass rate inside `select.band` and a
learning signal of at least `select.min_signal`. In this order:

1. **held-out set:** `select.heldout_size` eligible problems, spread over sources. It resembles the selection,
   which slightly favours the curated run in a comparison;
2. **neutral held-out set** (optional, `select.heldout_pool_size`): drawn from every problem the audit kept, like
   the random baseline, so it favours neither run;
3. **training set:** `select.target_size` problems, filled per difficulty bin (`bin_edges`, `bin_shares`), no source
   above `max_source_share`, and within a bin the most surely learnable problems first;
4. **random baseline:** as many problems drawn at random from the pool, minus the held-out sets and the
   problems the audit rejected.

The selection's predicted share of mixed groups is an upper bound: problems chosen because they looked mixed
regress a little towards their source's average. In math_v1 the difference was 1 point.

## Matching the target run

A pass rate only means something for the prompt, chat template, sampling settings and length cap it was measured
with. `prompt` and `sampling` in the config must be the training run's. Answers cut off at `max_tokens` score 0,
as they do in training. If the training run uses another prompt, temperature, cap, reward or model checkpoint,
measure again.

## Shared clusters

Measurement runs as an array of tasks, one vLLM instance each (the model profile's tensor x pipeline parallelism
in GPUs, on one node), at most the site's `measure.max_tasks` at once. Each task gives all its
problems to vLLM's engine, which refills the batch as answers finish, and saves finished problems every
`measure.flush_seconds`. Tasks skip problems already measured, so a time limit, `scancel` or a node taken back
costs a few minutes of work. Sampling seeds are per problem, so results don't depend on how the work was split.
