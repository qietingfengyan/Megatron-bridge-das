# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Exercise a real Bridge provider, train_step, sharded Adam and UltraEP on one node."""

import os
import types
from types import SimpleNamespace

import torch
import torch.distributed as dist


def _hot_router(self, hidden_states, padding_mask=None):
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    logits = torch.nn.functional.linear(flat.float(), self.weight.float())
    # Fixed hot expert IDs avoid discontinuous route changes from one-ULP BF16
    # weight differences; probabilities and router gradients remain learned.
    pairs = getattr(self, "test_expert_pairs", 2)
    first = (torch.arange(flat.shape[0], device=flat.device) % pairs) * 2
    indices = torch.stack((first, first + 1), dim=-1)
    probs = torch.zeros_like(logits).scatter(1, indices, torch.softmax(logits.gather(1, indices), dim=-1))
    routing = torch.zeros_like(logits, dtype=torch.bool).scatter(1, indices, True)
    return probs, routing


def _optimizer_tensors(optimizer):
    return [param for item in optimizer.chained_optimizers
            for group in item.optimizer.param_groups for param in group['params']]


def _gradients(model, optimizer):
    names = {param: name for name, param in model.named_parameters()}
    gradients = {}
    for item in optimizer.chained_optimizers:
        for param in item.model_param_gbuf_map:
            region = item._get_model_param_range_map(param)['param']
            gradients[f'{names[param]}[{region.start}:{region.end}]'] = (
                param.main_grad.flatten()[region.start:region.end].detach().clone()
            )
    return gradients


def _build(pg, args):
    from megatron.bridge.models.gpt_provider import GPTModelProvider
    from megatron.bridge.training.config import DistributedDataParallelConfig, OptimizerConfig, TrainingConfig
    from megatron.core.distributed import DistributedDataParallel, finalize_model_grads
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    from megatron.core.timers import Timers
    from megatron.core.transformer.enums import AttnBackend
    from hcu_megatron_bridge.features_manager.moe.ultraep_feature import UltraEPFeature

    ep = dist.get_world_size()
    provider = GPTModelProvider(
        num_layers=2, hidden_size=128, num_attention_heads=4, kv_channels=32,
        ffn_hidden_size=512, moe_ffn_hidden_size=64, num_moe_experts=16, moe_router_topk=2,
        moe_router_dtype='fp32', moe_token_dispatcher_type='alltoall', moe_grouped_gemm=True,
        expert_model_parallel_size=ep, expert_tensor_parallel_size=1, vocab_size=128, seq_length=32,
        bf16=True, params_dtype=torch.bfloat16, pipeline_dtype=torch.bfloat16,
        add_bias_linear=False, gated_linear_unit=True, activation_func=torch.nn.functional.silu,
        hidden_dropout=0.0, attention_dropout=0.0, attention_backend=AttnBackend.unfused,
        gradient_accumulation_fusion=True, _pg_collection=pg,
    )
    ddp = DistributedDataParallelConfig(
        bucket_size=4096, grad_reduce_in_fp32=True, overlap_grad_reduce=True,
        use_distributed_optimizer=True, overlap_param_gather=True,
    )
    optim = OptimizerConfig(
        optimizer='adam', lr=1e-4, bf16=True, params_dtype=torch.bfloat16,
        use_distributed_optimizer=True, overlap_param_gather=True, clip_grad=0.0, weight_decay=0.0,
    )
    cfg = SimpleNamespace(
        model=provider, optimizer=optim, ddp=ddp, train=TrainingConfig(micro_batch_size=1, global_batch_size=2*ep),
        dataset=SimpleNamespace(dataloader_type='single'), dist=SimpleNamespace(use_decentralized_pg=False),
        data_parallel_size=ep,
    )
    UltraEPFeature().configure(cfg, args)
    for config in (provider, ddp, optim):
        config.finalize()
    model = provider.provide().cuda().bfloat16()
    for layer in model.decoder.layers:
        layer.mlp.router.forward = types.MethodType(_hot_router, layer.mlp.router)
    model = DistributedDataParallel(config=provider, module=model, ddp_config=ddp, pg_collection=pg)
    optimizer = get_megatron_optimizer(optim, [model])
    scheduler = OptimizerParamScheduler(
        optimizer, init_lr=1e-4, max_lr=1e-4, min_lr=1e-4, lr_warmup_steps=0,
        lr_decay_steps=1000, lr_decay_style='constant', start_wd=0, end_wd=0,
        wd_incr_steps=1000, wd_incr_style='constant',
    )
    provider.finalize_model_grads_func = finalize_model_grads
    provider.no_sync_func = model.no_sync
    provider.grad_scale_func = optimizer.scale_loss
    state = SimpleNamespace(cfg=cfg, timers=Timers(0, 'minmax'))
    return model, optimizer, scheduler, state


def _forward(data_iterator, model):
    def loss_fn(output):
        loss = output.float().mean()
        return loss, {'lm loss': loss.detach().reshape(1)}

    return model(**next(data_iterator)), loss_fn


def _step(bundle, data, pg):
    from megatron.bridge.training.train import train_step
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func

    model, optimizer, scheduler, state = bundle
    before = [p.detach().clone() for p in _optimizer_tensors(optimizer)]
    result = train_step(
        forward_step_func=_forward, data_iterator=iter(data), model=[model], optimizer=optimizer,
        scheduler=scheduler, global_state=state, pg_collection=pg,
        forward_backward_func=get_forward_backward_func(), p2p_communicator=None,
    )
    assert not result[1] and not result[3], result
    deltas = [p.detach() - old for p, old in zip(_optimizer_tensors(optimizer), before, strict=True)]
    return result[0]['lm loss'], _gradients(model.module, optimizer), deltas


def _compare(reference, candidate):
    ref_loss, ref_grads, ref_updates = reference
    loss, grads, updates = candidate
    assert ref_grads.keys() == grads.keys() and grads
    stats = torch.zeros(5, device='cuda', dtype=torch.float64)
    stats[0] = (loss - ref_loss).abs()
    for name, expected in ref_grads.items():
        stats[1] += (grads[name] - expected).square().sum()
        stats[2] += expected.square().sum()
    for x, y in zip(ref_updates, updates, strict=True):
        stats[3] += (x - y).square().sum()
        stats[4] += x.square().sum()
    dist.all_reduce(stats[:1], op=dist.ReduceOp.MAX)
    dist.all_reduce(stats[1:])
    assert stats[2] > 0 and stats[4] > 0 and torch.isfinite(stats).all(), stats
    errors = [stats[0].item(), (stats[1]/stats[2]).sqrt().item(), (stats[3]/stats[4]).sqrt().item()]
    if dist.get_rank() == 0:
        print('max loss delta, global gradient relative L2, Adam update relative L2:', errors, flush=True)
    assert errors[0] < 1e-4 and max(errors[1:]) < 0.02, errors


def main():
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    dist.init_process_group('nccl', device_id=torch.device('cuda', torch.cuda.current_device()))
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.num_microbatches_calculator import (
        destroy_num_microbatches_calculator, init_num_microbatches_calculator,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    import run_recipe
    from hcu_megatron_bridge.core.transformer.moe.eplb_manager import clear_eplb_manager_registry

    ep = dist.get_world_size()
    assert ep in (2, 4, 8) and ep == int(os.environ['LOCAL_WORLD_SIZE'])
    parallel_state.initialize_model_parallel(expert_model_parallel_size=ep)
    init_num_microbatches_calculator(dist.get_rank(), None, 2*ep, 1, ep)
    try:
        pg = ProcessGroupCollection.use_mpu_process_groups()
        common = ['--model', 'qwen3_30b_a3b', '--mode', 'pretrain']
        enabled = ['--moe-enable-ultraep', '--moe-num-redundant-experts-per-rank', '2', '--moe-ultraep-autotune']
        bundles = []
        for flags in ([], enabled):
            torch.manual_seed(123)
            tensor_parallel.model_parallel_cuda_manual_seed(123)
            args, overrides = run_recipe.parse_args(common + flags)
            assert not overrides
            bundles.append(_build(pg, args))
        ref, actual = (bundle[0].module for bundle in bundles)
        params = dict(actual.named_parameters())
        for name, p in ref.named_parameters():
            torch.testing.assert_close(p, params[name], rtol=0, atol=0)
        manager = actual.decoder.layers[0].mlp.eplb_manager
        assert manager is not None and any(getattr(p, 'is_eplb_replica', False) for p in params.values())
        assert not any(getattr(p, 'is_eplb_replica', False) for p in bundles[1][0].param_to_bucket_group)
        torch.manual_seed(41 + dist.get_rank())
        data = [dict(input_ids=torch.randint(0, 128, (1, 32), device='cuda'),
                     labels=torch.randint(0, 128, (1, 32), device='cuda'),
                     position_ids=torch.arange(32, device='cuda').unsqueeze(0),
                     attention_mask=torch.triu(torch.ones(1, 1, 32, 32, dtype=torch.bool, device='cuda'), 1))
                for _ in range(2)]
        # The second step also exercises the distributed optimizer's lazy
        # all-gather of the previous step's FP32 update.
        for step in range(2):
            _compare(*[_step(bundle, data, pg) for bundle in bundles])
            assert manager.next_autotune_iteration == step + 2
        for _ in range(64):
            if not manager.autotune_collecting:
                break
            _step(bundles[1], data, pg)
        assert not manager.autotune_collecting, 'autotune did not finish within 66 steps'
        if dist.get_rank() == 0:
            print('UltraEP calibration completed at step', manager.next_autotune_iteration - 1, flush=True)
        # The steady-state step should bypass all timing and tuning callbacks.
        after_tuning = manager.next_autotune_iteration
        _step(bundles[1], data, pg)
        assert manager.next_autotune_iteration == after_tuning
        assert torch.any(manager.runtime.logical_replica_counts > 1)
        assert torch.count_nonzero(manager.local_replica_grad_buffer) == 0
        assert not any(layer.mlp._eplb_grad_reduce_event_handles for layer in actual.decoder.layers)
        for model, *_ in bundles:
            model.start_param_sync(force_sync=True)
        from megatron.bridge.training.checkpointing import generate_state_dict
        cfg = SimpleNamespace(ckpt_format='torch_dist', save_optim=False, save_rng=False)
        states = [generate_state_dict(ckpt_cfg=cfg, model=[model], optimizer=None,
                                      opt_param_scheduler=None, rng_state=None, pg_collection=pg)['model']
                  for model in (ref, actual)]
        assert states[0].keys() == states[1].keys()
        actual.load_state_dict(ref.state_dict(), strict=True)
        torch.cuda.synchronize()
        dist.barrier()
        print(f'Bridge UltraEP EP{ep} PASS rank={dist.get_rank()}', flush=True)
    finally:
        clear_eplb_manager_registry()
        destroy_num_microbatches_calculator()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
