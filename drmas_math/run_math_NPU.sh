#!/usr/bin/env bash
# NPU version of drmas_math/run_math.sh (the H200 launcher) for Dr.MAS math training with Qwen3-4B.
# Tested on Ascend 950DT with the image
#   drmas-verl0.9.1-qwen3-4b-torch2.11-cann9.2.1:20261217-mbs1
# The settings below finished a 50-step training run without error on 4 cards.
#
# Activate the Ascend environment first or set ASCEND_ENV_SCRIPT.
# Set DEVICES, RUN_ID, STEPS and MBS as needed. See math_paths.sh for paths.
set -euo pipefail
if [[ -n ${ASCEND_ENV_SCRIPT:-} ]]; then
    source "$ASCEND_ENV_SCRIPT"
fi
export TRAINER_DEVICE=npu
source "$(dirname -- "${BASH_SOURCE[0]}")/math_paths.sh"
export ROLLOUT_BACKEND=vllm
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_RT_MEMORY_POOL=high
export VLLM_USE_V1=1
# VLLM_BATCH_INVARIANT=1 is NOT usable on this NPU stack. It forces
# apply_top_k_top_p_triton, whose bishengir compile fails on Ascend950DT:
#   ld.lld: error: undefined symbol _mlir_ciface_cumsum_1d_bool_dim0
# Run npu-20261203-133122 died on this at 21:37. Do NOT re-enable.
export GLOO_SOCKET_IFNAME=lo
if [[ -n "${DEVICES:-}" ]]; then export ASCEND_RT_VISIBLE_DEVICES="$DEVICES"; fi
set -x

STEPS=${STEPS:-40}
RUN_ID=${RUN_ID:-npu-$(date +%Y%m%d-%H%M%S)}
VAL_DATA="$DATA_DIR/test_sampled.parquet"
check_math_inputs
mkdir -p -- "$RUNS"

experiment_name=drmas_qwen3_4b_950
CHECKPOINT_DIR="$CKPT_ROOT/$experiment_name/$RUN_ID"
TENSORBOARD_DIR="${TENSORBOARD_ROOT:-$RUNS/tensorboard}/$experiment_name/$RUN_ID"
mkdir -p "$CHECKPOINT_DIR" "$TENSORBOARD_DIR"
export TENSORBOARD_DIR
echo "RUN_ID=$RUN_ID  STEPS=$STEPS"
echo "checkpoints: $CHECKPOINT_DIR"
echo "tensorboard: $TENSORBOARD_DIR"

if [[ ${STEPS} -gt 0 ]]; then
    STEP_ARGS=(trainer.total_training_steps=${STEPS})
else
    STEP_ARGS=(trainer.total_epochs=2)
fi

# Supported per-device microbatch sizes for the NPU run.
if [ "${MBS:-1}" != "1" ] && [ "${MBS:-1}" != "2" ]; then
    echo "ERROR: MBS=${MBS:-1} is not 1 or 2" >&2
    exit 1
fi
echo "GPU-align check: train_batch_size=32 rollout.n=8 val_batch_size=110 val_n=1 max_loop_num=2 MBS=${MBS:-1} MEMUTIL=${MEMUTIL:-0.3}"

python3 -m drmas_math.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    "data.train_files=\"$TRAIN_DATA\"" \
    "data.val_files=\"$VAL_DATA\"" \
    ++data.dataloader_num_workers=0 \
    data.train_batch_size=32 \
    data.val_batch_size=110 \
    data.max_prompt_length=8192 \
    data.max_response_length=4096 \
    data.filter_overlong_prompts=True \
    +data.apply_chat_template_kwargs.enable_thinking=False \
    data.truncation=middle \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=null \
    actor_rollout_ref.actor.optim.lr=null \
    +agent.agent_specific_parameters.actor.optim.lr='[1e-6,1e-6]' \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_adaptive_ppo_mini_batch_size=True \
    actor_rollout_ref.actor.ppo_mini_update_num=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=null \
    +agent.agent_specific_parameters.actor.ppo_micro_batch_size_per_gpu="[${MBS:-1},${MBS:-1}]" \
    actor_rollout_ref.actor.use_torch_compile=False \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD:-True} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    ++actor_rollout_ref.rollout.request_seed_base=1234 \
    +actor_rollout_ref.rollout.cuda_math_rollout=False \
    +actor_rollout_ref.rollout.ascend_math_rollout=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=${MEMUTIL:-0.3} \
    actor_rollout_ref.rollout.max_num_batched_tokens=12288 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    algorithm.group_by_agent_id=True \
    env.env_name=math \
    env.seed=0 \
    env.rollout.n=8 \
    env.rollout.val_n=1 \
    agent.agent_ids='["Solver Agent","Verifier Agent"]' \
    agent.model_ids="$model_ids" \
    agent.model_sharing=False \
    agent.orchestra_type=math \
    agent.orchestra.math.max_loop_num=2 \
    trainer.critic_warmup=0 \
    trainer.logger="['console','tensorboard']" \
    trainer.project_name=DrMAS_math \
    "trainer.experiment_name=\"$experiment_name\"" \
    trainer.device=npu \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    "trainer.default_local_dir=\"$CHECKPOINT_DIR\"" \
    trainer.resume_mode=auto \
    trainer.save_freq=${SAVE_FREQ:-5} \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.test_freq=${TEST_FREQ:-10} \
    "${STEP_ARGS[@]}" \
    trainer.val_only=False \
    trainer.val_before_train=${VAL_BEFORE:-True} \
    ${EXTRA_ARGS:-} 2>&1 | tee "$RUNS/$RUN_ID.log"
