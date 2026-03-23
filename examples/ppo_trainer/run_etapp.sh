set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=FLASH_ATTN


# LLM API configuration for ETAPP reward evaluation
export LLM_API_KEY="e07ffcdcd21e415cb215fef722ed7530"
export LLM_BASE_URL="https://1688openai.alibaba-inc.com/v1"
export LLM_MODEL="qwen3-max"

num_cpus_per_env_worker=0.1

train_data_size=64
val_data_size=32

# ETAPP paths (relative to project root)
ETAPP_ROOT="$(cd "$(dirname "$0")/../../ETAPP" && pwd)"
ETAPP_DATA_DIR="$HOME/data/verl-agent/etapp"

# Step 1: Prepare ETAPP data into parquet format
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
python3 "${PROJECT_ROOT}/examples/data_preprocess/prepare_etapp.py" \
    --input_file "${ETAPP_ROOT}/data/training_data/training_data_qwen_format_fc_all_tools.json" \
    --output_dir "${ETAPP_DATA_DIR}" \
    --train_ratio 0.9 \
    --seed 42

# Step 2: Run PPO training
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gae \
    data.train_files="${ETAPP_DATA_DIR}/train.parquet" \
    data.val_files="${ETAPP_DATA_DIR}/test.parquet" \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=8192 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=/data/oss_bucket_0/models/Qwen2.5-1.5B-Instruct \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.02 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    critic.optim.lr=5e-6 \
    critic.model.use_remove_padding=True \
    critic.model.path=/data/oss_bucket_0/models/Qwen2.5-1.5B-Instruct \
    critic.model.enable_gradient_checkpointing=True \
    critic.ppo_micro_batch_size_per_gpu=8 \
    critic.model.fsdp_config.param_offload=False \
    critic.model.fsdp_config.optimizer_offload=False \
    algorithm.use_kl_in_reward=False \
    env.env_name=etapp \
    env.seed=0 \
    env.max_steps=15 \
    env.history_length=5 \
    env.resources_per_worker.num_cpus=$num_cpus_per_env_worker \
    +env.etapp.toolkit_dir="${ETAPP_ROOT}/toolkit" \
    +env.etapp.profile_file="${ETAPP_ROOT}/profile/profiles.json" \
    +env.etapp.instruction_file="${ETAPP_ROOT}/data/instruction/instruction.json" \
    +env.etapp.max_observation_length=2000 \
    +env.etapp.eval_api_key="${LLM_API_KEY}" \
    +env.etapp.eval_base_url="${LLM_BASE_URL}" \
    +env.etapp.eval_model="${LLM_MODEL}" \
    trainer.critic_warmup=0 \
    trainer.logger=['console'] \
    trainer.project_name='verl_agent_etapp' \
    trainer.experiment_name='ppo_qwen2.5_1.5b_etapp' \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.total_epochs=100 \
    trainer.val_before_train=True $@
