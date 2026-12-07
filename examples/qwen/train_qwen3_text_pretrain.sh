#!/usr/bin/env bash
# Single-node Qwen3-30B-A3B, reduced to 12 layers for the LM EP8 comparison.
# bash train_qwen3_text_pretrain.sh qwen3_30b_a3b_pretrain_config train
# Append --moe-enable-ultraep --moe-num-redundant-experts-per-rank 2 --moe-ultraep-autotune for UltraEP.
set -eo pipefail
CURRENT_DIR=$(cd "$(dirname "$0")" && pwd)
MEGATRON_PATH=$(cd "$CURRENT_DIR/../.." && pwd)
RECIPE=${1:-qwen3_30b_a3b_pretrain_config}
MODE=${2:-train}
EXTRA_ARGS=("${@:3}")
SAVE_DIR=${SAVE_DIR:-"$CURRENT_DIR/logs/${RECIPE}_ep8_$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$SAVE_DIR"
SAVE_DIR=$(cd "$SAVE_DIR" && pwd)
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/workspace/data/qwen3-config/qwen3-30b-a3b}
DATA_PATH=${DATA_PATH:-/workspace/data/qwen3/mmap_qwen3_datasets_text_document}

source /opt/dtk/env.sh
# This recipe is built into Bridge. No HCU recipe registry copy is needed.
BRIDGE="$MEGATRON_PATH/3rdparty/Megatron-Bridge"
export PYTHONPATH="$MEGATRON_PATH/hcu_megatron_bridge/src:$BRIDGE/src:$BRIDGE/3rdparty/Megatron-LM:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_MAX_CONNECTIONS=1
export GPU_MAX_HW_QUEUES=10 NVTE_USE_HIPBLASLT_GROUPEDGEMM=1 HSA_USE_SVM=0 HSA_FORCE_FINE_GRAIN_PCIE=1
export MAX_NUM_NVL_PEERS=8 ROCSHMEM_BACKEND=ipc ROCSHMEM_HEAP_SIZE=2147483648
unset ROCSHMEM_GDA_PROVIDER
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1

DATA_CONFIG=(
    --dataset megatron-indexed "dataset.data_path=$DATA_PATH" 'dataset.split="949,50,1"'
    dataset.seq_length=4096 dataset.num_workers=2 "dataset.path_to_cache=$SAVE_DIR/data-cache"
    "tokenizer.tokenizer_model=$LOCAL_HF_PATH"
)
TRAIN_CONFIG=(
    train.train_iters=50 train.global_batch_size=32 train.micro_batch_size=2
    rng.seed=1234 rng.te_rng_tracker=false model.use_te_rng_tracker=false train.manual_gc=false
    optimizer.lr=1e-6 optimizer.min_lr=1e-8 optimizer.use_precision_aware_optimizer=false
    scheduler.lr_warmup_iters=1 scheduler.lr_decay_iters=50 scheduler.lr_decay_style=cosine
    scheduler.start_weight_decay=0.1 scheduler.end_weight_decay=0.1
    validation.eval_iters=5 validation.eval_interval=1000
)
PARALLEL_CONFIG=(
    model.tensor_model_parallel_size=1 model.pipeline_model_parallel_size=1
    model.expert_model_parallel_size=8 model.expert_tensor_parallel_size=1 model.context_parallel_size=1
    ddp.overlap_grad_reduce=true ddp.overlap_param_gather=true
    mixed_precision.grad_reduce_in_fp32=true ddp.grad_reduce_in_fp32=true
)
MODEL_CONFIG=(
    model.num_layers=12 model.vocab_size=151680 model.init_method_std=0.006 model.embedding_init_method_std=0.006
    model.rotary_base=10000000 model.layernorm_epsilon=1e-5 model.cuda_graph_impl=none 'model.cuda_graph_scope=[]'
    model.moe_token_dispatcher_type=alltoall model.moe_flex_dispatcher_backend=null model.moe_router_dtype=fp32
    model.moe_grouped_gemm=true model.moe_permute_fusion=true model.moe_router_fusion=true
    model.gradient_accumulation_fusion=true model.cross_entropy_loss_fusion=false model.bias_dropout_fusion=true
)
CKPT_AND_LOGGING_CONFIG=(
    checkpoint.load=null checkpoint.save=null logger.log_interval=1 logger.log_throughput=true
    logger.tensorboard_dir=null "logger.save_config_filepath=$SAVE_DIR/config.yaml"
)
RECIPE_ARGS=(
    "$MEGATRON_PATH/run_recipe.py" --recipe "$RECIPE" --mode pretrain
    "${DATA_CONFIG[@]}" "${TRAIN_CONFIG[@]}" "${PARALLEL_CONFIG[@]}" "${MODEL_CONFIG[@]}"
    "${CKPT_AND_LOGGING_CONFIG[@]}" "${EXTRA_ARGS[@]}"
)
echo "Saving $MODE output to $SAVE_DIR"
case "$MODE" in
    dryrun) WORLD_SIZE=8 RANK=0 python3 "${RECIPE_ARGS[@]}" --dry-run ;;
    train) torchrun --standalone --nproc_per_node=8 "${RECIPE_ARGS[@]}" 2>&1 | tee "$SAVE_DIR/train.log" ;;
    *) echo "Usage: $0 [RECIPE] [dryrun|train] [recipe overrides ...]" >&2; exit 2 ;;
esac
