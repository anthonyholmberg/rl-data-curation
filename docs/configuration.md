# Configuration

Three kinds of YAML file meet at every command (`curate/config.py`, which comments every key):

- a **campaign** (`curate/configs/<name>.yaml`): what to measure and how: sources, prompt, sampling, reward,
  selection. The same on every cluster. This page is mostly about it.
- a **model profile** (`models/<name>.yaml`): which checkpoint, and how vLLM runs it (parallelism, dtype).
  See [models/README.md](../models/README.md).
- a **site** (`sites/<site>/site.yaml`): where: scheduler, GPUs and CPUs per node, paths, time limits, and the vLLM
  settings that depend on the hardware. See [sites.md](sites.md).

Each is merged over its defaults: a key a file doesn't set keeps its default; an unknown key is an error, so typos
don't pass silently. Values may use environment variables (`$USER`). Hardware keys that used to be in a campaign's
`measure:` (`gpu_memory`, `attention_backend`, `compile`, `max_num_seqs`, `max_nodes`, `time`, `score_workers`)
are refused there with a pointer to where they live now.

```yaml
name: math_v1                     # campaign name: data/curation/<name>/ (default: the file name)
model: prelude-9b                 # a profile in models/ (or a model folder); --model overrides it per command
frozen_pool: null                 # a frozen pool to use instead of building one (smoke sets, smoke/README.md)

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
measure: {shard_problems: 2000, ...}   # problems per task; hardware settings are the site's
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

Code sources (`verifier: code`, `answer_from: tests`) take their tests from a field instead of an answer, plus
reference solutions for the audit, starter code and per-source `code:` settings; see [code.md](code.md).

Science sources (`verifier: science` for open answers, `verifier: mcqa` for multiple choice) add `options:` (a column
with the options), `unit:` (a column with the reference's unit), `kinds:` (open-answer kinds kept) and per-source
`science:` settings (tolerance, units, the multiple-choice chance correction); see [science.md](science.md).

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
| `select.require_mixed` | false | only problems with at least one right and one wrong answer measured (science_v1: true) |
| `select.heldout_size`, `heldout_pool_size` | 256, 0 | held-out test sets: like the selection, and like the whole pool |
| `select.variant` | "" | another selection from the same measurements (below) |
| `audit.max_miss_rate`, `max_cut_off_rate`, `max_multi_answer_rate` | 0.25, 0.5, 0.5 | per-problem audit thresholds |
| `science.rel_tol`, `round_tol`, `units` | 0.02, true, convert | how science answers are compared (science.md) |
| `science.mc.chance_correction`, `to_open` | true, false | multiple choice: select on the knowledge part of the pass rate; numeric options to open questions |
| `measure.shard_problems` | 2000 | problems per measurement task |
| `frozen_pool` | none | a frozen pool (`bin/curate freeze`) that `pool` uses instead of building one |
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

A new model: a profile in `models/` (models/README.md), then `--model <profile>` on the same campaign, or set
`model:` in a copy. If the new model's training run uses another prompt or sampling, that is a new campaign (copy
the config, new `name`). Run the smoke set first for every new model and on every new cluster
([smoke/README.md](../smoke/README.md)): its report shows answers per GPU-hour, which tells you how many problems a
campaign can measure in the time you have, and `compare-models` puts it next to the models measured before.

A new dataset: add a source entry; pin `revision:` for anything that must be rebuilt identically later.

## Site settings (sites/<site>/site.yaml)

| Key | Meaning |
|---|---|
| `scheduler` | `slurm`, or `none` (tasks run one after the other on this machine) |
| `gpus_per_node`, `cpus_per_node`, `gpu_memory_gb` | the node; decide how many instances share a node and the CPUs per task |
| `shared_fs` | a path every node sees; the repo must be under it |
| `paths.models` | `{models}` in model profiles |
| `slurm.partition`, `account`, `qos`, `extra` | sbatch options |
| `slurm.gpu_request`, `cpus_request` | how this cluster asks for GPUs and CPUs (`--gres=gpu:{gpus}`, `--gpus-per-node={gpus}`, ...) |
| `slurm.exclusive` | `auto` (whole node when a task takes all its GPUs), `true`, `false` |
| `measure.max_tasks`, `time`, `score_workers` | tasks at once, time limit per task, scoring threads per task |
| `vllm.gpu_memory_utilization`, `attention_backend`, `enforce_eager`, `max_num_seqs` | hardware-dependent vLLM settings; a model profile can override them |
| `env` | environment variables for jobs (e.g. `HF_HUB_OFFLINE: "1"`) |

The shell side (`site.sh`): `RUNTIME` (`docker`, `apptainer`, `venv`) and that runtime's variables (image, mounts,
environment); see [sites.md](sites.md).
