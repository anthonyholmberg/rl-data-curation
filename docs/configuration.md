# Configuration

One YAML file per campaign, merged over the defaults in `curate/config.py` (which comments every key). A key
the config doesn't set keeps its default; an unknown top-level key is an error, so typos don't pass silently.
Values may use environment variables (`$USER`).

```yaml
name: math_v1                     # campaign name: data/curation/<name>/ (default: the file name)
model: /shared/$USER/models/Prelude-SFT-Propella-Excellent-v0.2   # the checkpoint the training run starts from

prompt:                           # must be the training run's
  instruction: "Solve the following math problem. Explain your reasoning and put the final answer in \\boxed{}.\n\n"
  chat_template_kwargs: {enable_thinking: false}
  max_prompt_tokens: 1024
sampling: {temperature: 1.0, top_p: 1.0, max_tokens: 4096}   # the training run's sampling and length cap
target: {group_size: 8}           # the training run's answers per problem (rollout.n)

sources: [...]                    # datasets, see below
decontaminate: {evalsets: [...]}  # benchmarks the training data must not overlap
stage_a: {n: 4}
stage_b: {n: 8, band: [0.05, 0.9], min_band_prob: 0.25, max_problems: 15000, skip_all_right: true}
select: {target_size: 8000, heldout_size: 256, band: [0.05, 0.9], min_signal: 0.4, ...}
measure: {max_nodes: 3, time: "06:00:00", ...}
test_sets: {per_set: 128, sets: [...]}   # for comparison runs
```

## Sources

A Hugging Face dataset, or a local JSON/Parquet file, is one entry; no code needed:

```yaml
- name: deepmath                      # unique; becomes data_source of each problem
  kind: hf                            # hf (default), json or parquet
  path: zwhe99/DeepMath-103K          # hf: dataset id; json/parquet: file path(s) or URL(s)
  config: null                        # hf subset, optional
  split: train
  problem: question                   # field with the problem text (dots for nested fields: prompt.0.content)
  answer: final_answer                # field with the reference answer
  answer_from: field                  # field (default) | boxed (last \boxed{} of the answer field, e.g. a MATH
                                      # solution) | gsm8k (the number after "####")
  verifier: math                      # grpo/reward.py verifier: math (default) or gsm8k
  meta: [difficulty, topic]           # fields kept with each problem, for the report
  difficulty: {field: difficulty, kind: level}   # optional; level (higher = harder) or solve_rate (share of
                                      # some model's answers that were right; "k/n" or percentages work too)
  where: {topic: {not_in: [...]}}     # optional filters: a value, {in: [...]}, {not_in: [...]}, {min: }, {max: }
  load_cap: 100000                    # random subset right after loading, keeps dedup fast (0 = all)
  max_problems: 6000                  # problems kept for measuring, after dedup and decontamination
  strata: 5                           # spread those over this many difficulty bins (needs `difficulty`)
  enabled: true
```

Order matters: when two sources contain the same problem, the earlier one keeps it. The first load stores the
needed columns in `data/source/<name>.parquet`, shared by all campaigns, so later runs work offline and on the same
data. Delete the file to download again. The report's "Measured pass rate by the source's own difficulty label" table shows whether a
dataset's own difficulty label predicts your model's pass rate. If it does, a later campaign can prefilter with
`where` and measure less.

Decontamination sets (`decontaminate.evalsets`) use the same loading keys plus `fields`: the text fields to
compare against.

## Settings worth knowing

| Key | Default | Meaning |
|---|---|---|
| `target.group_size` | 8 | the training run's group size; the learning signal is computed for it |
| `stage_a.n`, `stage_b.n` | 4, 12 | answers per problem in each stage (math_v1: 4 and 8) |
| `stage_b.band` | [0.05, 0.9] | "learnable" pass rates, for choosing stage B problems |
| `stage_b.min_band_prob`, `max_problems`, `skip_all_right` | 0.25, 0 (no cap), false | which problems get stage B, and the budget |
| `select.band`, `min_signal` | [0.05, 0.9], 0.4 | eligible problems: posterior mean pass rate, expected share of mixed groups |
| `select.target_size` | 8000 | size of the training set |
| `select.bin_edges`, `bin_shares` | 4 equal bins | mix over posterior pass rate (math_v1 leans towards harder problems) |
| `select.max_source_share` | 0.35 | no source above this share of the selection |
| `select.heldout_size`, `heldout_pool_size` | 256, 0 | held-out test sets: like the selection, and like the whole pool |
| `select.variant` | "" | another selection from the same measurements (below) |
| `audit.max_miss_rate`, `max_cut_off_rate`, `max_multi_answer_rate` | 0.25, 0.5, 0.5 | per-problem audit thresholds |
| `measure.max_nodes`, `shard_problems`, `time` | 3, 2000, 6 h | tasks running at once, problems per task, task time limit |
| `measure.max_num_seqs` | vLLM's default | answers generated at once (512 used on the GB10s) |
| `scaling.sample_size`, `answers`, `group_sizes` | 2000, 32, 1-32 | the group-size check (`plan-c`, `scaling`) |
| `test_sets.per_set`, `sets` | 128, [] | test sets for comparison runs: held-out set(s) plus these |

## Selection variants

A selection for another group size, band or size, from the same measurements and without GPU time:

```yaml
base: math_v1.yaml                # everything not set here is math_v1's, including name and measurements
target: {group_size: 16}
select: {variant: g16, band: [0.03, 0.95], heldout_size: 500, heldout_pool_size: 500}
test_sets: {per_set: 500}
```

`estimate` and `select` with this config write to `data/curation/math_v1/selections/g16/`. The campaign's own
selection stays untouched. Comparison runs on it are named `cur-math_v1-g16-<run>`.

## A new model or dataset

Copy a config, give it a new `name`, set `model` (and `prompt` and `sampling` to the new training run's), and add or
remove sources. Run the smoke campaign first on a new cluster or model: its report shows answers per hour, which
tells you how many problems a campaign can measure in the time you have.
