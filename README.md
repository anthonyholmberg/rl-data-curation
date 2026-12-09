# rl-data-curation

A pipeline that picks training problems for reinforcement learning with verifiable rewards (GRPO and its
relatives), **for one specific model**: problems the model solves sometimes but not always, with reference
answers the reward can check reliably. Built for [OpenEuroLLM](https://openeurollm.eu)'s post-training. It runs
on a small Slurm GPU cluster: three Dell GB10s here, with vLLM and [verl](https://github.com/verl-project/verl)
in Docker.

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

## Requirements

- A Slurm cluster with NVIDIA GPUs, Docker on every node, and a shared folder all nodes see at `/shared`.
  Developed on three Dell GB10s (ARM, Blackwell, 128 GB unified memory). Other NVIDIA machines need a
  different base image in `docker/Dockerfile` and maybe other memory settings: [docs/cluster.md](docs/cluster.md).
- A Hugging Face account. Some datasets are gated: accept their terms on the dataset page.
- The model you want to curate for, as a local folder (Hugging Face format).

## Setup (once)

```bash
mkdir -p /shared/$USER && cd /shared/$USER
git clone https://github.com/<org>/rl-data-curation.git && cd rl-data-curation

cp cluster/cluster.env.example cluster/cluster.env    # then fill in your nodes' addresses and network interface
bash cluster/build_image.sh                           # the Docker image (vLLM + verl); skip if your cluster has it

# Hugging Face token (read access), used for gated datasets and models; keep it private
echo "<your token>" > ~/.hf_token && chmod 600 ~/.hf_token
bash cluster/download_model.sh openeurollm/Prelude-SFT-Propella-Excellent-v0.2   # -> /shared/$USER/models/...

cluster/in_container.sh python tests/test_curate.py   # ~1 min, ends with "0 failure(s)"
cluster/in_container.sh python tests/test_reward.py
```

`cluster/in_container.sh` runs a command in the image as you (CPU only, no Slurm job). GPU work always goes
through Slurm, via the `submit_*.sh` scripts.

## Quick start: the smoke campaign

300 problems from two datasets on one node, about an hour. It checks the whole setup and measures how fast your
nodes are, which tells you how big a real campaign can be.

```bash
C=curate/configs/smoke.yaml
cluster/in_container.sh python -m curate pool $C
bash curate/submit_measure.sh $C A                    # a Slurm job; follow it with:
cluster/in_container.sh python -m curate status $C    # progress and time left
cluster/in_container.sh python -m curate plan-b $C    # when stage A is done
bash curate/submit_measure.sh $C B
cluster/in_container.sh python -m curate estimate $C
cluster/in_container.sh python -m curate select $C
cluster/in_container.sh python -m curate report $C    # writes data/curation/smoke/report.md
```

Read `report.md`: the funnel (what each filter removed), pass rates per source, the reward audit, the selection,
and under "Compute" the answers per hour per node.

## A real campaign

Copy a config (`curate/configs/math_v1.yaml` is a full example with comments), set `name`, `model`, the prompt
and sampling of the training run the data is for, and your sources. Every setting is explained in
[docs/configuration.md](docs/configuration.md). Then:

**1. Pool and stage A.** Check `status` for the time estimate before measuring. Lower `max_problems` per source if
it's too long.

```bash
C=curate/configs/<yours>.yaml
cluster/in_container.sh python -m curate pool $C
cluster/in_container.sh python -m curate report $C    # look at the funnel before spending GPU time
bash curate/submit_measure.sh $C A
```

Measurement runs as a Slurm array of one-node tasks, at most `measure.max_nodes` at a time (`MAX_NODES=1` leaves
nodes free for colleagues). It saves every two minutes: after a time limit, `scancel` or a crash, submit the same
command again and it continues where it stopped.

**2. Stage B, estimate, select, report.**

```bash
cluster/in_container.sh python -m curate plan-b $C
bash curate/submit_measure.sh $C B
cluster/in_container.sh python -m curate estimate $C
cluster/in_container.sh python -m curate select $C
cluster/in_container.sh python -m curate report $C
```

**3. Check the reward.** The report's reward audit lists answers scored 0 that look right. If the reward is wrong:
fix `grpo/reward.py`, add the case to `tests/test_reward.py`, then score the saved answers again (no GPU needed):
`python -m curate rescore $C --stage A` (and `B`), and run `estimate` again.

**4. Optional: check the group size.** If the training run will use larger groups (16, 32...), measure a sample
of 2,000 problems up to 32 answers each and see how the learning signal changes with G:

```bash
cluster/in_container.sh python -m curate plan-c $C --answers 32
bash curate/submit_measure.sh $C C32
cluster/in_container.sh python -m curate scaling $C
```

To select for another group size from the same measurements, make a selection variant: a config with
`base: <yours>.yaml`, `target: {group_size: 16}` and `select: {variant: g16}`. Example:
`curate/configs/math_v1_g16.yaml`.

**5. Optional: comparison runs.** Short LoRA GRPO runs on the curated set and on the random baseline, with the
same settings and test sets. They run one after the other on all nodes, and resubmitting resumes:

```bash
STEPS=60 bash curate/submit_comparison.sh $C
cluster/in_container.sh python -m curate compare $C cur-<name>-curated cur-<name>-random
```

`compare` shows the share of mixed groups per step next to the pipeline's prediction, and the test scores per
round. The first test round of both runs scores the same untrained model, so the gap between them shows the
noise. For runs on another cluster with full fine-tuning (we use Leonardo), see [docs/leonardo.md](docs/leonardo.md).

**6. Hand over.** The selection's `train.parquet` is in verl's format, with the prompt, the reference and the
verifier name. Train with the same reward (`grpo/reward.py`), prompt and sampling settings the data was measured
with; otherwise the measured pass rates don't apply.

## Where things are

Everything a campaign writes goes to `data/curation/<name>/`; a selection variant writes to
`data/curation/<name>/selections/<variant>/`.

| File | What |
|---|---|
| `pool.parquet`, `pool_stats.json` | candidate problems; what each filter removed |
| `measure/<stage>/` | every sampled answer with its score (`.jsonl.gz`), and throughput |
| `estimates.parquet` | per problem: answers, right answers, pass-rate estimate, learning signal, audit status |
| `train.parquet` | **the selection**, ready for verl |
| `heldout.parquet`, `heldout_pool.parquet` | test sets: like the selection, and like the whole pool |
| `random_baseline.parquet` | a random sample of the pool, same size as the selection, for comparison runs |
| `selection_stats.json`, `report.md` | the summary |

Logs: `logs/slurm/<run>/` holds each job's output and the nodes' memory logs. Run names are `measure-<config>-<stage>`
for measurement and `cur-<name>-<run>` for comparison runs. Comparison runs also write `logs/<run>/training.log`
and `checkpoints/<run>/`.

```
curate/             the pipeline (python -m curate <command> <config>) and its submit scripts
curate/configs/     campaign configs: smoke (test), math_v1 (full example), math_v1_g16 (selection variant)
grpo/               the reward, and the GRPO launch for comparison runs (verl, LoRA)
cluster/            Slurm + Docker plumbing: containers on every node, Ray, cleanup, memory logs
docker/             the image (NVIDIA's vLLM container + verl)
tests/              tests for the pipeline and the reward
docs/               method, configuration, cluster, Leonardo, results of past campaigns
```

## License

Apache 2.0 (`LICENSE`). The datasets the configs point to have their own licenses, listed in
`curate/configs/math_v1.yaml`. Check them before training a model you will release.
