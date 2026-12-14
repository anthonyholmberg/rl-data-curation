#!/bin/bash
# LoRA GRPO with verl for comparison runs on the GB10s
# (sites/gb10/comparison/submit_comparison.sh -> submit_run.sh -> here).
# Runs INSIDE the gb10-verl container on the job's first node.
#
# Settings, tested on a 3-node GB10 cluster: LoRA rank 32 / alpha 32 on all linear layers, learning rate 1e-5
# (about 10x what full fine-tuning uses), weights merged into vLLM after each step, FSDP2, fp32 trainer weights,
# vLLM at 35% of memory (45% ran out of memory with 4096-token answers on two nodes), no KL term, sampling at
# temperature 1 / top-p 1 (verl's defaults), test answers at temperature 0.6 / top-p 0.95 (4 per problem),
# fixed data order (data.seed=0), thinking off, LoRA-only checkpoints every SAVE_FREQ steps.
# The prompt is the one stored in the training files (the curation's instruction and chat template).
#
# Resubmitting with the same EXPERIMENT resumes from checkpoints/$EXPERIMENT (on /shared).
# Hydra overrides given to submit.sh are appended and win over the values below.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../../.." && pwd)
MODEL=${MODEL:?MODEL not set (submit_run.sh passes it)}
EXPERIMENT=${EXPERIMENT:?EXPERIMENT not set (submit_run.sh passes it)}
NNODES=${NNODES:-3}
# Data and length of a run, set by submit.sh (environment variables, not Hydra overrides, so a value is
# never given twice).
TRAIN_FILES=${TRAIN_FILES:?TRAIN_FILES not set}
VAL_FILES=${VAL_FILES:?VAL_FILES not set (the test sets, from python -m curate test-sets)}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-4096}
TOTAL_STEPS=${TOTAL_STEPS:-60}
TEST_FREQ=${TEST_FREQ:-20}
PROJECT=${PROJECT:-curation}
ROLLOUT_N=${ROLLOUT_N:-8}          # answers per problem (GRPO group size)
TRAIN_BATCH=${TRAIN_BATCH:-24}     # problems per step
MINI_BATCH=${MINI_BATCH:-6}        # problems per optimizer update (TRAIN_BATCH / MINI_BATCH updates per step)
SAVE_FREQ=${SAVE_FREQ:-10}         # checkpoint every this many steps (resume point after a crash)

cd "$REPO"
# Create the checkpoint folder now, minutes before anyone needs it: the trainer ranks on three nodes
# creating folders at the same moment over NFS can fail. The per-save folders below it are
# handled by the patched verl in the image (docker/patches/nfs_mkdir.py).
mkdir -p "logs/$EXPERIMENT" "checkpoints/$EXPERIMENT"
exec > >(tee -a "logs/$EXPERIMENT/training.log") 2>&1

if [ -n "${WANDB_API_KEY:-}" ]; then
  LOGGER='[console,wandb]'
  export WANDB_DIR=$REPO/logs/$EXPERIMENT
else
  LOGGER='[console]'
  echo "WANDB_API_KEY not set (no ~/.wandb_api_key on this node): logging to console only"
fi

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_FILES" \
  data.val_files="$VAL_FILES" \
  data.train_batch_size="$TRAIN_BATCH" \
  data.seed=0 \
  data.max_prompt_length=1024 \
  data.max_response_length="$MAX_RESPONSE_LENGTH" \
  data.filter_overlong_prompts=True \
  +data.apply_chat_template_kwargs.enable_thinking=False \
  actor_rollout_ref.model.path="$MODEL" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.lora_rank=32 \
  actor_rollout_ref.model.lora_alpha=32 \
  actor_rollout_ref.model.target_modules=all-linear \
  ++actor_rollout_ref.model.lora.merge=True \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-5 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$MINI_BATCH" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.n="$ROLLOUT_N" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.agent.num_workers=3 \
  actor_rollout_ref.rollout.max_model_len=$((1024 + MAX_RESPONSE_LENGTH)) \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
  actor_rollout_ref.rollout.val_kwargs.n=4 \
  actor_rollout_ref.rollout.val_kwargs.do_sample=True \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  reward.custom_reward_function.path="$REPO/grpo/reward.py" \
  reward.num_workers=3 \
  "trainer.logger=$LOGGER" \
  trainer.project_name="$PROJECT" \
  trainer.experiment_name="$EXPERIMENT" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes="$NNODES" \
  trainer.total_training_steps="$TOTAL_STEPS" \
  trainer.val_before_train=True \
  trainer.test_freq="$TEST_FREQ" \
  trainer.save_freq="$SAVE_FREQ" \
  trainer.max_actor_ckpt_to_keep=2 \
  +actor_rollout_ref.actor.checkpoint.save_lora_only=True \
  trainer.resume_mode=auto \
  trainer.default_local_dir="$REPO/checkpoints/$EXPERIMENT" \
  trainer.rollout_data_dir="$REPO/logs/$EXPERIMENT/rollouts" \
  trainer.validation_data_dir="$REPO/logs/$EXPERIMENT/tests" \
  "$@"
