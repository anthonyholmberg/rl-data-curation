# rl-data-curation

A pipeline that picks training problems for reinforcement learning with verifiable rewards (GRPO and its
relatives), **for one specific model**: problems the model solves sometimes but not always, with reference
answers the reward can check reliably. Built for [OpenEuroLLM](https://openeurollm.eu)'s post-training, for models
of any size (Prelude 9B now; 30B and 80B+ next) and any Slurm GPU cluster: three Dell GB10s with Docker today,
Leonardo and LUMI as they are ported. Generation runs on vLLM; the reward is the one the training run
([verl](https://github.com/verl-project/verl)) uses. Math, code (Python for now, other languages by
configuration: [docs/code.md](docs/code.md)) and science problems (numbers with units and multiple choice:
[docs/science.md](docs/science.md)).

**Why.** GRPO samples a group of G answers per problem and learns only from groups where some answers are right
and some wrong ("mixed"). A problem the model always or never solves gives a group with no learning signal and
wastes the compute spent on it. Which problems are mixed depends on the model, so the pipeline measures the
model itself on every candidate problem.

**Does it work?** In our first campaign (`math_v1`: 29,000 math problems from 7 public datasets, model
Prelude-SFT-Propella-Excellent-v0.2), the pipeline predicted 85% mixed groups for its selection and 57% for a
random sample of the same pool. In 60 training steps on each, the runs saw 84% and 58%. The curated run also
improved on all three test sets, while the random one stayed flat. Details: [docs/results/math_v1.md](docs/results/math_v1.md).

## How it works

```
 Hugging Face datasets ──pool──> candidate problems ──measure A──> 4 answers each ──plan-b──> likely learnable?
  (one YAML config)      filters, dedup, decontamination,                                        │
                         reference audit with the reward                         measure B: 8 more answers
                                                                                                 │
   compare <── comparison runs <── select: train / held-out / random baseline <── estimate: pass rate,
   (curated vs random GRPO)                                                       learning signal, audit
```

1. **pool**: loads the datasets in the config, keeps answer types the reward can check, removes duplicates and
   problems that overlap evaluation benchmarks, and tests every reference answer against the actual reward.
2. **measure A**: samples 4 answers per problem with vLLM (the target run's prompt and sampling) and scores them.
3. **measure B**: samples 8 more answers, only for the problems where 4 weren't enough to decide.
4. **estimate**: gives each problem a pass-rate estimate (a Bayesian posterior, so "0 of 4" isn't read as
   "never"). From it comes the learning signal: the chance that a group of G answers is mixed. It also flags
   problems whose rewards look unreliable.
5. **select**: picks the training set by learning signal, spread over difficulty and sources, plus held-out
   test sets and a random baseline of the same size. **report** writes a readable summary of everything.
6. **comparison runs** (optional): short GRPO runs on the curated set and on the random baseline, to check
   that the selection trains better.

Why each step works the way it does: [docs/method.md](docs/method.md).

## Three configs: what, which model, where

| | file | holds |
|---|---|---|
| **campaign** | `curate/configs/<name>.yaml` | data sources, prompt, sampling, reward, selection: the same on every cluster |
| **model profile** | `models/<name>.yaml` | checkpoint and revision, parallelism (GPUs per vLLM instance), dtype |
| **site** | `sites/<site>/site.yaml` + `site.sh` | scheduler, GPUs and CPUs per node, paths, time limits, vLLM workarounds, runtime (Docker, Apptainer, venv) |

Every command combines one of each: `bin/curate --site gb10 status curate/configs/math_v1.yaml --model prelude-9b`.
The site usually comes from `site.local` (one line, per checkout), the model from the campaign. The pool belongs to
the campaign; measurements and selections belong to the campaign *and* the model, so a 30B model can be measured
on the same problems next to the 9B (`data/curation/<campaign>/<model>/`). Nothing in `curate/` knows about a
particular cluster: [docs/sites.md](docs/sites.md) explains the split and how to port to a new cluster.

## Setup (once per cluster)

```bash
cd <a folder every node sees>          # GB10s: /shared/$USER
tar xzf rl-data-curation.tar.gz && cd rl-data-curation    # or git clone
echo gb10 > site.local                 # which site this checkout is on (sites/: gb10, local; leonardo, lumi: to port)

# site-specific setup: sites/<site>/README.md. For the GB10s:
cp sites/gb10/cluster.env.example sites/gb10/cluster.env      # nodes, network interface, image name
bash sites/gb10/build_image.sh                                 # the Docker image (vLLM + verl); skip if built

# Hugging Face token (read access), for gated datasets and models; keep it private
echo "<your token>" > ~/.hf_token && chmod 600 ~/.hf_token

bin/curate fetch curate/configs/smoke_math.yaml   # the model (models/prelude-9b.yaml) and the smoke set's data
bin/curate doctor curate/configs/smoke_math.yaml --gpu   # checks here, then a short GPU job (vLLM loads, generates)
bin/curate run python3 tests/test_curate.py       # ~1 min each, end with "0 failure(s)"
bin/curate run python3 tests/test_sites.py
bin/curate run python3 tests/test_reward.py
```

`bin/curate <command>` runs a pipeline command in the site's runtime (on the GB10s a throwaway container as you,
CPU only). GPU stages go to the scheduler with `bin/curate submit-measure`.

## Quick start: the math smoke set

300 problems from two datasets, about one GPU-hour. On a new cluster it checks the whole setup and measures how
fast the GPUs are, which tells you how big a real campaign can be; for a new model it is the standard first
measurement, comparable across models ([smoke/README.md](smoke/README.md)).

```bash
C=curate/configs/smoke_math.yaml
bin/curate pool $C                    # the frozen smoke set if smoke/sets/ has it, else built (then: bin/curate freeze $C)
bin/curate submit-measure $C A        # scheduler jobs; follow them with:
bin/curate status $C                  # progress and time left
bin/curate plan-b $C                  # when stage A is done
bin/curate submit-measure $C B
bin/curate estimate $C
bin/curate select $C
bin/curate report $C                  # data/curation/smoke_math/prelude-9b/report.md and summary.json
```

Read `report.md`: the funnel (what each filter removed), pass rates per source, the reward audit, the selection,
and under "Compute" the answers per GPU-hour.

For long campaigns, `bin/run-campaign` runs every step unattended (pool, A, plan-b, B, selections), e.g.
overnight under nohup; see its header.

The code smoke set is the same commands with `C=curate/configs/smoke_code.yaml`; its report adds the code sections
(tests and references, stdio vs function problems, the 15 longest tests vs all tests, how wrong answers failed).
The science smoke set (`C=curate/configs/smoke_science.yaml`) adds the science sections: answer kinds, the
tolerance, units, and whether multiple-choice signal survives a chance correction.

## A real campaign

Copy a config (`curate/configs/math_v1.yaml` is a full example with comments), set `name`, `model` (a profile in
`models/`), the prompt and sampling of the training run the data is for, and your sources. Every setting is
explained in [docs/configuration.md](docs/configuration.md). Then:

**1. Pool and stage A.** Check `status` for the time estimate before measuring. Lower `max_problems` per source if
it's too long.

```bash
C=curate/configs/<yours>.yaml
bin/curate fetch $C                   # on a machine with internet (HPC compute nodes often have none)
bin/curate pool $C
bin/curate report $C                  # look at the funnel before spending GPU time
bin/curate submit-measure $C A        # --max-tasks 1 leaves GPUs to colleagues; --time 12:00:00
```

Measurement runs as an array of tasks, each one vLLM instance (as many GPUs as the model profile's parallelism),
at most the site's `measure.max_tasks` at once. It saves every two minutes: after a time limit, `scancel` or a
crash, submit the same command again and it continues where it stopped.

**2. Stage B, estimate, select, report.**

```bash
bin/curate plan-b $C
bin/curate submit-measure $C B
bin/curate estimate $C
bin/curate select $C
bin/curate report $C
```

**3. Check the reward.** The report's reward audit lists answers scored 0 that look right. If the reward is wrong:
fix `grpo/reward.py`, add the case to `tests/test_reward.py`, then score the saved answers again (no GPU needed):
`bin/curate rescore $C --stage A` (and `B`), and run `estimate` again.

**4. Optional: check the group size.** If the training run will use larger groups (16, 32...), measure a sample
of 2,000 problems up to 32 answers each and see how the learning signal changes with G:

```bash
bin/curate plan-c $C --answers 32
bin/curate submit-measure $C C32
bin/curate scaling $C
```

To select for another group size from the same measurements, make a selection variant: a config with
`base: <yours>.yaml`, `target: {group_size: 16}` and `select: {variant: g16}`. Example:
`curate/configs/math_v1_g16.yaml`.

**5. Another model.** The same campaign for another model profile: add `--model <profile>` to every command (or
`export CURATE_MODEL=<profile>`). The pool is shared; everything else goes to the model's own folder. Side by side:
`bin/curate compare-models $C`.

**6. Optional: comparison runs.** Short GRPO runs on the curated set and on the random baseline, with the same
settings and test sets. They are site-specific (the training stack differs per cluster): on the GB10s, LoRA GRPO
with verl over the three nodes:

```bash
STEPS=60 bash sites/gb10/comparison/submit_comparison.sh $C
bin/curate compare $C cur-<name>-<model>-curated cur-<name>-<model>-random
```

`compare` shows the share of mixed groups per step next to the pipeline's prediction, and the test scores per
round. The first test round of both runs scores the same untrained model, so the gap between them shows the
noise. Full fine-tuning on Leonardo through oellm_grpo: [sites/leonardo/README.md](sites/leonardo/README.md).

**7. Hand over.** The selection's `train.parquet` is in verl's format, with the prompt, the reference and the
verifier name. Train with the same reward (`grpo/reward.py`), prompt and sampling settings, and the same
checkpoint the data was measured with; otherwise the measured pass rates don't apply.

## Where things are

The pool is in `data/curation/<campaign>/`; everything measured for a model is in
`data/curation/<campaign>/<model>/`, and a selection variant in `.../<model>/selections/<variant>/`.

| File | What |
|---|---|
| `<campaign>/pool.parquet`, `pool_stats.json` | candidate problems; what each filter removed (or which frozen pool) |
| `<model>/measure/<stage>/` | every sampled answer with its score (`.jsonl.gz`), throughput, and `runs.jsonl` (what each task ran with: site, model revision, GPUs, versions, reward hash) |
| `<model>/estimates.parquet` | per problem: answers, right answers, pass-rate estimate, learning signal, audit status |
| `<model>/train.parquet` | **the selection**, ready for verl |
| `<model>/heldout.parquet`, `heldout_pool.parquet` | test sets: like the selection, and like the whole pool |
| `<model>/random_baseline.parquet` | a random sample of the pool, same size as the selection, for comparison runs |
| `<model>/selection_stats.json`, `report.md`, `summary.json` | the summary (summary.json: for compare-models) |

Logs: `logs/slurm/<run>/` holds each job's `submit.sh` (exactly what was submitted; run it again to resubmit), its
output, and on the GB10s the nodes' memory logs. Run names are `measure-<campaign>-<model>-<stage>` for measurement
and `cur-<campaign>-<model>-<run>` for comparison runs.

```
bin/curate          the entry point on every cluster
curate/             the pipeline (python -m curate <command> <campaign>); jobs/task.sh runs one job task
curate/configs/     campaigns: smoke_math, smoke_code, smoke_science (smoke sets), math_v1 (full example),
                    math_v1_g16 (selection variant), code_v1, science_v1 (templates)
models/             model profiles
sites/              one folder per cluster (gb10; leonardo, lumi: placeholders; local: no scheduler) + runtimes/
grpo/reward.py      the reward (measurement and training: math, science, multiple choice, code); grpo/code_runner.py
                    runs code answers on their tests
smoke/              frozen smoke sets, the same problems for every model and cluster
tests/              pipeline, sites/launcher, reward; simulate_gb10.sh dry-runs the GB10 job path
docs/               method, configuration, code, science, sites (porting), results of past campaigns
```

## License

Apache 2.0 (`LICENSE`). The datasets the configs point to have their own licenses, listed in
`curate/configs/math_v1.yaml` and docs/science.md. Check them before training a model you will release.
