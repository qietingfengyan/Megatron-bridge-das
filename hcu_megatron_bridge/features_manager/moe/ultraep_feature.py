# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
from argparse import ArgumentParser

from ..feature import AbstractFeature


class UltraEPFeature(AbstractFeature):
    def __init__(self):
        super().__init__('moe-enable-ultraep', optimization_level=2)

    def register_args(self, parser: ArgumentParser):
        group = parser.add_argument_group(title='UltraEP')
        group.add_argument(
            '--moe-enable-ultraep',
            action='store_true',
            default=False,
            dest='moe_enable_ultraep',
            help='Enable UltraEP expert-parallelism load balancing.',
        )
        group.add_argument(
            '--moe-num-redundant-experts-per-rank',
            type=int,
            default=0,
            dest='moe_num_redundant_experts_per_rank',
            help='Number of redundant (replica) experts per EP rank for UltraEP.',
        )
        group.add_argument(
            '--moe-ultraep-autotune',
            action='store_true',
            default=False,
            dest='moe_ultraep_autotune',
            help=(
                'One-shot tuning of unlocked UltraEP Weight Sync launch parameters '
                'and Grad Reduce SMS using real training iterations.'
            ),
        )
        group.add_argument(
            '--moe-ultraep-autotune-start-iteration',
            type=int,
            default=3,
            dest='moe_ultraep_autotune_start_iteration',
            help='Process-local training iteration at which UltraEP autotuning starts.',
        )
        group.add_argument(
            '--moe-ultraep-autotune-grad-reduce-max-sms',
            type=int,
            default=None,
            dest='moe_ultraep_autotune_grad_reduce_max_sms',
            help=(
                'Optional even upper bound for Grad Reduce SMS candidates; the '
                'autotuner still reserves its configured device headroom.'
            ),
        )

    def validate_args(self, args):
        if args.moe_enable_ultraep and args.moe_num_redundant_experts_per_rank <= 0:
            raise ValueError('--moe-num-redundant-experts-per-rank must be positive for UltraEP')
        if args.moe_ultraep_autotune:
            if not args.moe_enable_ultraep:
                raise ValueError('--moe-ultraep-autotune requires --moe-enable-ultraep')
            if args.moe_ultraep_autotune_start_iteration < 1:
                raise ValueError('--moe-ultraep-autotune-start-iteration must be positive')
            sms = args.moe_ultraep_autotune_grad_reduce_max_sms
            if sms is not None and (sms <= 0 or sms % 2):
                raise ValueError('--moe-ultraep-autotune-grad-reduce-max-sms must be positive and even')
        return args

    def configure(self, recipe, args):
        """Apply options after Bridge has resolved overrides and rebuilt the provider."""
        self.validate_args(args)
        if not args.moe_enable_ultraep:
            return
        model = recipe.model
        if not model.num_moe_experts or model.expert_model_parallel_size <= 1:
            raise ValueError('UltraEP requires an MoE model with expert_model_parallel_size > 1')
        if model.expert_tensor_parallel_size not in (None, 1):
            raise ValueError('UltraEP requires expert_tensor_parallel_size=1')
        if not model.moe_grouped_gemm or not model.gated_linear_unit or model.add_bias_linear:
            raise ValueError('UltraEP requires bias-free gated TE grouped GEMM experts')
        # Bridge applies mixed_precision and communication overrides during
        # runtime_config_update, after run_recipe has assembled the provider.
        precision = getattr(recipe, 'mixed_precision', None)
        if isinstance(precision, str):
            from megatron.bridge.training.mixed_precision import get_mixed_precision_config

            precision = get_mixed_precision_config(precision)
        if not getattr(precision, 'bf16', model.bf16) or not model.gradient_accumulation_fusion:
            raise ValueError('UltraEP requires BF16 and gradient_accumulation_fusion')
        ddp = getattr(recipe, 'ddp', None)
        if not getattr(precision, 'grad_reduce_in_fp32', getattr(ddp, 'grad_reduce_in_fp32', True)):
            raise ValueError(
                'UltraEP requires FP32 gradients. Set mixed_precision.grad_reduce_in_fp32=true '
                'and ddp.grad_reduce_in_fp32=true.'
            )
        if model.moe_token_dispatcher_type not in ('alltoall', 'flex'):
            raise ValueError('UltraEP requires alltoall or DeepEP flex dispatch')
        if model.moe_token_dispatcher_type == 'flex' and model.moe_flex_dispatcher_backend != 'deepep':
            raise ValueError('UltraEP flex dispatch requires the deepep backend')
        if (getattr(model, 'overlap_moe_expert_parallel_comm', False)
                or getattr(getattr(recipe, 'comm_overlap', None), 'overlap_moe_expert_parallel_comm', False)):
            raise ValueError('UltraEP does not support overlap_moe_expert_parallel_comm')
        if getattr(model, 'cuda_graph_impl', None) not in (None, 'none'):
            raise ValueError('UltraEP requires cuda_graph_impl=none')
        if args.moe_ultraep_autotune and getattr(recipe.optimizer, 'optimizer_cuda_graph', False):
            raise ValueError('UltraEP autotune requires optimizer_cuda_graph=False')

        from hcu_megatron_bridge.patch_utils import MegatronPatchesManager

        # main(argv) and Python callers may supply options outside sys.argv.
        self.register_patches(MegatronPatchesManager, args)
        MegatronPatchesManager.apply_patches()
        for name in (
            'moe_enable_ultraep', 'moe_num_redundant_experts_per_rank', 'moe_ultraep_autotune',
            'moe_ultraep_autotune_start_iteration', 'moe_ultraep_autotune_grad_reduce_max_sms',
        ):
            setattr(model, name, getattr(args, name))

    def register_patches(self, patch_manager, args):
        self.validate_args(args)
        if not args.moe_enable_ultraep:
            return
        from hcu_megatron_bridge.core.distributed import ultraep as ddp
        from hcu_megatron_bridge.core.transformer.moe import eplb_manager, moe_layer_ultraep
        from hcu_megatron_bridge.training import ultraep_checkpointing as ckpt

        if not eplb_manager.HAVE_EPLB:
            raise ImportError('UltraEP requires a compatible ultra_ep wheel') from eplb_manager._IMPORT_ERROR

        core = 'megatron.core.'
        bridge = 'megatron.bridge.training.'
        targets = {
            core + 'transformer.moe.moe_layer.MoELayer.__init__': moe_layer_ultraep.moe_layer_ultraep_init_wrapper,
            core + 'transformer.moe.moe_layer.MoELayer.forward': moe_layer_ultraep.moe_layer_ultraep_forward_wrapper,
            core + 'distributed.param_and_grad_buffer._ParamAndGradBuffer.__init__': ddp.param_buffer_wrapper,
            core + 'distributed.distributed_data_parallel.DistributedDataParallel.__init__': ddp.ddp_init_wrapper,
            core + 'distributed.distributed_data_parallel.DistributedDataParallel._make_backward_post_hook':
                ddp.backward_hook_wrapper,
            core + 'optimizer.distrib_optimizer.DistributedOptimizer.compute_full_param_layout': ddp.param_layout_wrapper,
            core + 'optimizer._get_param_groups': ddp.param_groups_wrapper,
            core + 'extensions.transformer_engine.TEGroupedLinear._sharded_state_dict_grouped':
                ckpt.te_grouped_linear_sharded_state_dict_wrapper,
            core + 'transformer.moe.experts.TEGroupedMLP.sharded_state_dict':
                ckpt.te_grouped_mlp_sharded_state_dict_wrapper,
            bridge + 'checkpointing.generate_state_dict': ckpt.generate_state_dict_ultraep_wrapper,
        }
        if args.moe_ultraep_autotune:
            from hcu_megatron_bridge.training.ultraep_autotune import ultraep_autotune_train_step_wrapper

            targets[bridge + 'train.train_step'] = ultraep_autotune_train_step_wrapper
        for target, wrapper in targets.items():
            patch = patch_manager.patches_info.get(target)
            if patch is None or wrapper not in patch.wrappers:
                patch_manager.register_patch(target, wrapper, apply_wrapper=True)
