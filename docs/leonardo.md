# Curated data on a large cluster (Leonardo)

The GB10s measure and select; the real training happens on a large cluster, for OpenEuroLLM on Leonardo (CINECA)
with OpenEuroLLM's [oellm_grpo](https://github.com/AnnLo/oellm_grpo) (verl, full fine-tuning). This page covers
two steps there: comparison runs with full fine-tuning (curated vs random, long enough to see a difference), then
what to decide before the real run. Both go through oellm_grpo's `run_grpo.sh` sbatch script; this repo only adds
overrides (`curate/leonardo/submit_comparison.sh`).

Below, `<project>` is your compute project (Slurm account), `<work>` your project work folder, and `<venv>`
the Python environment oellm_grpo runs in.

## 1. Check the model first

The pass rates belong to the checkpoint that was measured (`model` in the campaign config). If oellm_grpo's
`run_grpo.sh` starts from a different checkpoint, either train from the measured one (`MODEL=<path>` below) or
measure again on the one the run starts from.

## 2. Copy the files

On the curation cluster, write bigger test sets for the long runs, in their own folder: 500 problems per set,
about four times the GB10 runs' 128, so the test noise halves. Then pack what the runs need:

```bash
C=curate/configs/math_v1.yaml           # or a selection variant, e.g. math_v1_g16.yaml
D=data/curation/math_v1                 # its folder (a variant: data/curation/math_v1/selections/g16)
cluster/in_container.sh python -m curate test-sets $C --out $D/test_sets_big --per-set 500
tar czf ~/curation_transfer.tar.gz curate grpo/reward.py \
  $D/{train,heldout,random_baseline}.parquet $D/heldout_pool.parquet $D/selection_stats.json $D/test_sets_big
```

(Leave out `heldout_pool.parquet` if the selection has none.) Copy the archive to the large cluster, for example
through your laptop with `scp`. Then, in your oellm_grpo checkout there:

```bash
cd <work>/oellm_grpo
tar xzf ~/curation_transfer.tar.gz
mv grpo/reward.py reward_curation.py && rmdir grpo
```

**The reward.** `reward_curation.py` is the reward the measurement used. It is oellm_grpo's `reward.py` plus a
text fallback when math-verify can't parse a single boxed answer that equals the reference, digit-based comparison
for tiny numbers, and a `gsm8k` verifier (the GSM8K test set needs it). Training with a different reward would
score some edge cases differently from the measurement.

## 3. Trial run (debug queue, ~15 min)

One run, one node, two tiny steps: checks data paths, reward and test sets before spending real hours.

```bash
source <venv>/bin/activate
RUNS=curated NODES=1 STEPS=2 TEST_FREQ=2 BATCH=8 SBATCH_EXTRA="--account=<project> --qos=<debug qos> --time=00:30:00" \
  bash curate/leonardo/submit_comparison.sh \
  actor_rollout_ref.rollout.n=4 data.max_response_length=1024 data.val_max_samples=64 \
  actor_rollout_ref.rollout.val_kwargs.n=1 trainer.logger='[console]' trainer.save_freq=-1
tail -f logs/cmp-math_v1-curated/training.log     # look for "step:2" and test scores per set
rm -rf logs/cmp-math_v1-curated checkpoints/cmp-math_v1-curated   # so the real run starts fresh
```

## 4. Comparison runs

```bash
SBATCH_EXTRA="--account=<project>" bash curate/leonardo/submit_comparison.sh   # both runs at once, 4 nodes each
```

For a selection variant, add `VARIANT=g16` (and set `actor_rollout_ref.rollout.n=16` to match its group size).

| Setting | Default | Why |
|---|---|---|
| `STEPS` | 200 | x 32 problems = 6,400: less than one pass over 8,000 problems, so no problem is seen twice |
| `BATCH` | 32 | oellm_grpo's tested batch size |
| `NODES` | 4 | oellm_grpo's tested setup; resuming needs the same number |
| `TEST_FREQ` | 20 | 11 test rounds |
| everything else | oellm_grpo's | full fine-tuning, lr 1e-6, group of 8, answers up to 4,096 tokens, temperature 1 / top-p 1, thinking off: the measurement's settings |

A run that hits the time limit resumes when you submit the same command again (checkpoints every 50 steps).
Compare on a login node, in the same environment:

```bash
python -m curate compare curate/configs/math_v1.yaml cmp-math_v1-curated cmp-math_v1-random
```

## 5. Before the real run

1. **Model:** the checkpoint the run starts from must be the one the curation measured (section 1).
2. **Group size G** (`actor_rollout_ref.rollout.n`): larger groups turn more hard and easy problems into signal.
   Select for the group size the run uses: a selection variant (configuration.md), no new measuring. The
   group-size check (`plan-c`, `scaling`) shows how much the selection still gains at that G.
3. **Size of the training set** = steps x batch / passes over the data. For example 300 steps x 64 problems =
   19,200 problem uses: about 10,000 problems for two passes. Set `select.target_size` and run `select` again (CPU,
   minutes).
4. **Reward:** train with the reward the data was measured with.
5. **Other domains:** this curation is math only. Science or code need their own sources and verifiers.
6. **Optional:** asymmetric clipping (DAPO's clip-higher, e.g. 0.2 / 0.28) helps keep answers diverse in long runs.
