# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bridge integration contracts for the LM UltraEP execution path."""

import argparse
import sys
import types
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
import torch.nn as nn

from hcu_megatron_bridge.core.distributed import ultraep as ddp
from hcu_megatron_bridge.core.transformer.moe import eplb_manager as eplb_manager_module
from hcu_megatron_bridge.core.transformer.moe import moe_layer_ultraep
from hcu_megatron_bridge.features_manager import ADAPTOR_FEATURES
from hcu_megatron_bridge.features_manager.moe.ultraep_feature import UltraEPFeature
from hcu_megatron_bridge.patch_utils import MegatronPatchesManager
from hcu_megatron_bridge.training.ultraep_autotune import ultraep_autotune_train_step_wrapper
from hcu_megatron_bridge.training.ultraep_checkpointing import (
    _filter_ultraep_native_model_state_dict,
    generate_state_dict_ultraep_wrapper,
    te_grouped_linear_sharded_state_dict_wrapper,
    te_grouped_mlp_sharded_state_dict_wrapper,
)


def _args(*argv):
    parser = argparse.ArgumentParser()
    UltraEPFeature().register_args(parser)
    return parser.parse_args(argv)


ENABLED = ['--moe-enable-ultraep', '--moe-num-redundant-experts-per-rank', '2']


def _recipe(**changes):
    values = dict(num_moe_experts=16, expert_model_parallel_size=8, expert_tensor_parallel_size=1,
                  moe_grouped_gemm=True, gated_linear_unit=True, add_bias_linear=False,
                  moe_token_dispatcher_type='alltoall', bf16=True, gradient_accumulation_fusion=True)
    return SimpleNamespace(model=SimpleNamespace(**(values | changes)), optimizer=SimpleNamespace())


def test_default_does_not_patch_or_mutate(monkeypatch):
    assert sum(isinstance(f, UltraEPFeature) for f in ADAPTOR_FEATURES) == 1
    monkeypatch.setattr(MegatronPatchesManager, 'patches_info', {})
    recipe = _recipe()
    UltraEPFeature().register_patches(MegatronPatchesManager, _args())
    UltraEPFeature().configure(recipe, _args())
    assert not MegatronPatchesManager.patches_info
    assert not hasattr(recipe.model, 'moe_enable_ultraep')


@pytest.mark.parametrize('options', [
    ['--moe-enable-ultraep'], ['--moe-ultraep-autotune'],
    ENABLED + ['--moe-ultraep-autotune', '--moe-ultraep-autotune-start-iteration', '0'],
    ENABLED + ['--moe-ultraep-autotune', '--moe-ultraep-autotune-grad-reduce-max-sms', '3'],
])
def test_invalid_flags(options):
    with pytest.raises(ValueError):
        UltraEPFeature().configure(_recipe(), _args(*options))


@pytest.mark.parametrize('changes', [
    dict(num_moe_experts=None), dict(expert_tensor_parallel_size=2), dict(moe_grouped_gemm=False),
    dict(moe_token_dispatcher_type='allgather'), dict(overlap_moe_expert_parallel_comm=True),
    dict(cuda_graph_impl='local'), dict(gradient_accumulation_fusion=False),
])
def test_reject_incompatible_provider(changes):
    with pytest.raises(ValueError):
        UltraEPFeature().configure(_recipe(**changes), _args(*ENABLED))


@pytest.mark.parametrize('override', [False, True])
def test_reject_bf16_gradients_before_model_construction(override):
    recipe = _recipe()
    recipe.ddp = SimpleNamespace(grad_reduce_in_fp32=override)
    if override:
        # Mixed precision overwrites the DDP setting in runtime_config_update.
        recipe.mixed_precision = SimpleNamespace(bf16=True, grad_reduce_in_fp32=False)
    with pytest.raises(ValueError, match='FP32 gradients'):
        UltraEPFeature().configure(recipe, _args(*ENABLED))


@pytest.mark.parametrize('tune', [True, False])
def test_bridge_targets_and_provider(monkeypatch, tune):
    manager = MegatronPatchesManager
    monkeypatch.setattr(manager, 'patches_info', {})
    monkeypatch.setattr(manager, 'apply_patches', MagicMock())
    monkeypatch.setattr(eplb_manager_module, 'HAVE_EPLB', True)
    feature = UltraEPFeature()
    args = _args(*ENABLED, *(['--moe-ultraep-autotune'] if tune else []))
    recipe = _recipe()
    feature.register_patches(manager, args)
    feature.configure(recipe, args)
    assert recipe.model.moe_enable_ultraep
    assert recipe.model.moe_num_redundant_experts_per_rank == 2
    assert recipe.model.moe_ultraep_autotune is tune
    assert recipe.model.num_moe_experts == 16
    assert 'megatron.bridge.training.checkpointing.generate_state_dict' in manager.patches_info
    assert ('megatron.bridge.training.train.train_step' in manager.patches_info) is tune
    assert not any(t.startswith('megatron.training.') for t in manager.patches_info)
    assert all(len(p.wrappers) == 1 for p in manager.patches_info.values())


def test_replica_exclusion_and_exception_safety():
    model = nn.Module()
    model.master = nn.Parameter(torch.ones(2))
    model.replica = nn.Parameter(torch.ones(2))
    model.replica.is_eplb_replica = True

    def check(*args):
        assert model.master.requires_grad and not model.replica.requires_grad
        raise RuntimeError('expected')

    with pytest.raises(RuntimeError, match='expected'):
        ddp.ddp_init_wrapper(check)(None, None, None, module=model)
    assert model.replica.requires_grad
    with pytest.raises(RuntimeError, match='expected'):
        ddp.param_groups_wrapper(check)([model])
    assert model.replica.requires_grad
    layout = ddp.param_layout_wrapper(lambda params: params)
    assert layout(params=list(model.parameters())) == [model.master]
    buffer = ddp.param_buffer_wrapper(lambda *args: args[-1])
    assert buffer(None, None, None, None, params_with_names=[(model.master, 'm'), (model.replica, 'r')]) == [
        (model.master, 'm')
    ]


def test_backward_hook_defers_only_master_ready():
    master = nn.Parameter(torch.ones(1))
    master.is_eplb_master = True
    master.grad = torch.ones(1)
    master.main_grad = torch.zeros(1)
    master.grad_added_to_main_grad = False
    bucket = MagicMock()
    obj = SimpleNamespace(param_to_bucket_group={master: bucket}, force_all_reduce=False,
                          ddp_config=SimpleNamespace(overlap_param_gather=False))
    original = MagicMock()
    factory = ddp.backward_hook_wrapper(original)
    factory(obj, master)()
    assert master.main_grad.item() == 1 and master.grad is None
    bucket.register_grad_ready.assert_not_called()
    assert factory(obj, nn.Parameter(torch.ones(1))) is original.return_value


@dataclass
class FakeAutotuneConfig:
    enabled: bool = False
    start_iteration: int = 3
    grad_reduce_max_sms: int | None = None


class FakeEventHandle:
    def __init__(self):
        self.wait_count = 0

    def current_stream_wait(self):
        self.wait_count += 1


class FakeUltraEPManager:
    """CPU replacement for ``ultra_ep.Manager`` used by EPLBManager tests."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.__class__.instances.append(self)
        redundant = kwargs["num_local_redundant_experts"]
        fc1_numel = kwargs["expert_fc1_numel"]
        fc2_numel = kwargs["expert_fc2_numel"]
        self.local_replica_fc1_weight_buffer = torch.zeros(redundant, fc1_numel)
        self.local_replica_fc2_weight_buffer = torch.zeros(redundant, fc2_numel)
        self.local_replica_fc1_grad_buffer = torch.zeros(redundant, fc1_numel)
        self.local_replica_fc2_grad_buffer = torch.zeros(redundant, fc2_numel)
        self.local_replica_weight_buffer = torch.zeros(redundant, fc1_numel + fc2_numel)
        self.local_replica_grad_buffer = torch.zeros(redundant, fc1_numel + fc2_numel)
        config = kwargs.get("autotune")
        self.autotune_enabled = bool(config and config.enabled)
        self.autotune_collecting = self.autotune_enabled
        self.autotune_start_iteration = config.start_iteration if config else 3
        self.iteration_end_calls = []
        self.placement_calls = []
        self._next_virtual_layer = 100

    def update_placement(self, layer_id, routing_map):
        self.placement_calls.append((layer_id, routing_map))

    def reroute(self, layer_id, probs, routing_map, backend="cuda"):
        return probs + 1, ~routing_map

    def allocate_microbatch_slot(self, real_layer_id):
        self._next_virtual_layer += 1
        return self._next_virtual_layer

    def autotune_needs_iteration_time(self, iteration):
        return iteration >= self.autotune_start_iteration

    def autotune_iteration_end(self, iteration, iteration_time_ms=None):
        self.iteration_end_calls.append((iteration, iteration_time_ms))

    def wait_grad_reduce(self, event, layer_id=None):
        event.current_stream_wait()

    def wait_weight_sync(self, event, layer_id):
        event.current_stream_wait()


def _fake_ultra_ep(manager_cls=FakeUltraEPManager):
    return SimpleNamespace(Manager=manager_cls, AutotuneConfig=FakeAutotuneConfig)


def _manager_config(**overrides):
    values = dict(
        num_layers=4,
        num_moe_experts=8,
        moe_num_redundant_experts_per_rank=2,
        hidden_size=4,
        moe_ffn_hidden_size=3,
        pipeline_model_parallel_size=2,
        virtual_pipeline_model_parallel_size=None,
        moe_ultraep_autotune=False,
        moe_ultraep_autotune_start_iteration=3,
        moe_ultraep_autotune_grad_reduce_max_sms=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)



class TestEPLBManager:
    @pytest.fixture(autouse=True)
    def reset_registry(self):
        FakeUltraEPManager.instances.clear()
        eplb_manager_module.clear_eplb_manager_registry()
        yield
        eplb_manager_module.clear_eplb_manager_registry()

    def _construct(self, monkeypatch, config=None, rank=1, size=2, ultra_ep=None):
        monkeypatch.setattr(eplb_manager_module.utils, "get_pg_rank", lambda group: rank)
        monkeypatch.setattr(eplb_manager_module.utils, "get_pg_size", lambda group: size)
        monkeypatch.setattr(
            eplb_manager_module, "ultra_ep", ultra_ep or _fake_ultra_ep(), raising=False
        )
        return eplb_manager_module.EPLBManager(config or _manager_config(), object())

    def test_constructs_counts_slots_and_runtime_buffers(self, monkeypatch):
        manager = self._construct(monkeypatch)
        assert manager.num_local_master_experts == 4
        assert manager.num_local_physical_experts == 6
        assert manager.num_global_physical_experts == 12
        assert manager.local_physical_expert_indices == list(range(6, 12))
        assert manager.expert_fc1_numel == 24
        assert manager.expert_fc2_numel == 12
        assert manager.max_microbatches == 6
        assert manager.local_replica_fc1_weight_buffer.shape == (2, 24)
        assert "autotune" not in manager.runtime.kwargs

    def test_virtual_pipeline_increases_slot_budget(self, monkeypatch):
        config = _manager_config(virtual_pipeline_model_parallel_size=3)
        manager = self._construct(monkeypatch, config=config)
        assert manager.max_microbatches == 2 * (3 + 1) * 3

    def test_passes_autotune_config_and_advances_local_iteration(self, monkeypatch):
        config = _manager_config(
            moe_ultraep_autotune=True,
            moe_ultraep_autotune_start_iteration=5,
            moe_ultraep_autotune_grad_reduce_max_sms=48,
        )
        manager = self._construct(monkeypatch, config=config, rank=0)
        runtime_config = manager.runtime.kwargs["autotune"]
        assert runtime_config == FakeAutotuneConfig(True, 5, 48)
        assert manager.next_autotune_iteration == 1
        assert manager.autotune_needs_iteration_time is False
        manager.autotune_iteration_end(12.5)
        assert manager.next_autotune_iteration == 2
        assert manager.runtime.iteration_end_calls == [(1, 12.5)]
        manager.runtime.autotune_collecting = False
        manager.autotune_iteration_end(99.0)
        assert manager.runtime.iteration_end_calls == [(1, 12.5)]

    def test_reports_missing_autotune_runtime_apis(self, monkeypatch):
        class OldManager:
            pass

        old_runtime = SimpleNamespace(Manager=OldManager)
        with pytest.raises(RuntimeError, match="AutotuneConfig") as error:
            self._construct(
                monkeypatch,
                config=_manager_config(moe_ultraep_autotune=True),
                ultra_ep=old_runtime,
            )
        assert "Manager.wait_weight_sync" in str(error.value)

    def test_runtime_delegates_and_registry(self, monkeypatch):
        manager = self._construct(monkeypatch)
        routing = torch.tensor([[True, False]])
        manager.update_placement(7, routing)
        assert manager.runtime.placement_calls == [(7, routing)]
        probs = torch.tensor([[0.25, 0.75]])
        new_probs, new_routing = manager.reroute(7, probs, routing, backend="cpu")
        assert torch.equal(new_probs, probs + 1)
        assert torch.equal(new_routing, ~routing)
        assert manager.allocate_microbatch_slot(3) == 101

        group = object()
        monkeypatch.setattr(eplb_manager_module, "EPLBManager", lambda config, ep_group: manager)
        first = eplb_manager_module.get_or_create_eplb_manager(_manager_config(), group)
        second = eplb_manager_module.get_or_create_eplb_manager(_manager_config(), group)
        assert first is second is manager
        assert eplb_manager_module.get_eplb_managers() == (manager,)
        manager.runtime.autotune_collecting = True
        assert eplb_manager_module.get_collecting_eplb_managers() == (manager,)



def _grouped_linear(num_experts, numel):
    module = nn.Module()
    module.num_gemms = num_experts
    for index in range(num_experts):
        setattr(module, f"weight{index}", nn.Parameter(torch.zeros(numel)))
    return module


def _fake_moe_layer():
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    experts = object.__new__(TEGroupedMLP)
    nn.Module.__init__(experts)
    experts.linear_fc1 = _grouped_linear(2, 6)
    experts.linear_fc2 = _grouped_linear(2, 3)
    runtime = MagicMock()
    manager = SimpleNamespace(
        num_local_master_experts=2,
        num_local_redundant_experts=1,
        num_local_physical_experts=3,
        num_global_physical_experts=6,
        local_physical_expert_indices=[3, 4, 5],
        expert_fc1_numel=6,
        expert_fc2_numel=3,
        local_replica_fc1_weight_buffer=torch.zeros(1, 6),
        local_replica_fc2_weight_buffer=torch.zeros(1, 3),
        local_replica_fc1_grad_buffer=torch.zeros(1, 6),
        local_replica_fc2_grad_buffer=torch.zeros(1, 3),
        runtime=runtime,
    )
    dispatcher = SimpleNamespace(
        num_local_experts=2,
        num_experts=4,
        local_expert_indices=[2, 3],
        permute_idx_device=torch.device("cpu"),
        tp_size=1,
    )
    layer = SimpleNamespace(
        eplb_manager=manager,
        experts=experts,
        token_dispatcher=dispatcher,
        recompute_token_dispatcher=None,
        layer_number=4,
        _eplb_master_ptrs_registered=False,
        _eplb_grad_reduce_event_handles={},
    )
    return layer


class TestMoELayerUltraEP:
    def test_registers_master_and_replica_parameters_and_dispatcher(self):
        layer = _fake_moe_layer()
        moe_layer_ultraep._eplb_register_redundant_experts(layer)

        for linear, buffer, grad_buffer in (
            (
                layer.experts.linear_fc1,
                layer.eplb_manager.local_replica_fc1_weight_buffer,
                layer.eplb_manager.local_replica_fc1_grad_buffer,
            ),
            (
                layer.experts.linear_fc2,
                layer.eplb_manager.local_replica_fc2_weight_buffer,
                layer.eplb_manager.local_replica_fc2_grad_buffer,
            ),
        ):
            assert linear.weight0.is_eplb_master
            assert linear.weight1.is_eplb_master
            assert linear.weight2.is_eplb_replica
            assert linear.weight2.data.data_ptr() == buffer[0].data_ptr()
            assert linear.weight2.main_grad.data_ptr() == grad_buffer[0].data_ptr()
            assert linear.num_gemms == 3
            assert linear.num_local_master_experts == 2

        assert layer.experts.num_local_experts == 3
        assert layer.token_dispatcher.num_local_experts == 3
        assert layer.token_dispatcher.num_experts == 6
        assert layer.token_dispatcher.local_expert_indices == [3, 4, 5]
        assert torch.equal(
            layer.token_dispatcher.sort_input_by_local_experts,
            torch.tensor([0, 3, 1, 4, 2, 5]),
        )
        assert torch.equal(
            layer.token_dispatcher.restore_output_by_local_experts,
            torch.tensor([0, 2, 4, 1, 3, 5]),
        )

    def test_master_pointer_registration_is_idempotent(self):
        layer = _fake_moe_layer()
        moe_layer_ultraep._eplb_register_redundant_experts(layer)
        for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2):
            for index in range(2):
                getattr(linear, f"weight{index}").main_grad = torch.zeros_like(
                    getattr(linear, f"weight{index}")
                )

        moe_layer_ultraep._eplb_register_master_experts(layer)
        moe_layer_ultraep._eplb_register_master_experts(layer)
        call_args = layer.eplb_manager.runtime.construct_local_master_ptr_pool.call_args
        layer.eplb_manager.runtime.construct_local_master_ptr_pool.assert_called_once()
        assert call_args.kwargs["layer_id"] == 4
        assert len(call_args.kwargs["fc1_weights"]) == 2
        assert len(call_args.kwargs["fc2_grads"]) == 2

    def test_grad_reduce_events_are_keyed_by_virtual_layer(self):
        layer = _fake_moe_layer()
        first, second = FakeEventHandle(), FakeEventHandle()
        layer.eplb_manager.runtime.grad_reduce.side_effect = [first, second]
        layer.eplb_manager.runtime.wait_grad_reduce.side_effect = (
            lambda event, layer_id=None: event.current_stream_wait()
        )

        moe_layer_ultraep._eplb_start_grad_reduce(layer, 11)
        moe_layer_ultraep._eplb_start_grad_reduce(layer, 12)
        with pytest.raises(AssertionError, match="launched twice"):
            moe_layer_ultraep._eplb_start_grad_reduce(layer, 11)
        moe_layer_ultraep._eplb_finish_grad_reduce(layer, 12)
        moe_layer_ultraep._eplb_finish_grad_reduce(layer, 11)
        assert first.wait_count == second.wait_count == 1
        assert layer._eplb_grad_reduce_event_handles == {}
        assert layer.eplb_manager.runtime.wait_grad_reduce.call_args_list == [
            call(second, layer_id=12),
            call(first, layer_id=11),
        ]

    def test_grad_reduce_wait_falls_back_for_legacy_runtime(self):
        event = FakeEventHandle()
        layer = SimpleNamespace(
            _eplb_grad_reduce_event_handles={7: event},
            eplb_manager=SimpleNamespace(runtime=SimpleNamespace()),
        )
        moe_layer_ultraep._eplb_finish_grad_reduce(layer, 7)
        assert event.wait_count == 1

    def test_master_grad_ready_only_for_overlap_buckets(self):
        layer = _fake_moe_layer()
        moe_layer_ultraep._eplb_register_redundant_experts(layer)
        overlap_bucket = MagicMock()
        overlap_bucket.ddp_config.overlap_grad_reduce = True
        sync_bucket = MagicMock()
        sync_bucket.ddp_config.overlap_grad_reduce = False
        layer.experts.linear_fc1.weight0._eplb_ddp = SimpleNamespace(force_all_reduce=False)
        layer.experts.linear_fc1.weight0._ddp_bucket_group = overlap_bucket
        layer.experts.linear_fc1.weight1._ddp_bucket_group = sync_bucket
        moe_layer_ultraep._eplb_register_master_grad_ready(layer)
        overlap_bucket.register_grad_ready.assert_called_once_with(
            layer.experts.linear_fc1.weight0, False
        )
        sync_bucket.register_grad_ready.assert_not_called()

    def test_autograd_functions_preserve_virtual_layer_order(self):
        events = []
        runtime = SimpleNamespace(
            weight_sync=lambda **kwargs: events.append(("weight", kwargs))
        )
        layer = SimpleNamespace(
            eplb_manager=SimpleNamespace(runtime=runtime),
            _eplb_start_grad_reduce=lambda virtual_layer_id: events.append(
                ("start", virtual_layer_id)
            ),
            _eplb_finish_grad_reduce=lambda virtual_layer_id: events.append(
                ("finish", virtual_layer_id)
            ),
            _eplb_register_master_grad_ready=lambda: events.append(("ready",)),
        )
        value = torch.ones(2, requires_grad=True)
        value = moe_layer_ultraep._EPLBReplicaGradReduceFinishFunction.apply(
            value, layer, 17
        )
        value = moe_layer_ultraep._EPLBReplicaGradReduceStartFunction.apply(
            value, layer, 17
        )
        value = moe_layer_ultraep._EPLBWeightSyncFunction.apply(value, layer, 17)
        value.sum().backward()
        assert events == [
            ("weight", {"layer_id": 17, "async_finish": False}),
            ("start", 17),
            ("finish", 17),
            ("ready",),
        ]

    def test_forward_overlaps_dispatch_before_weight_sync_wait(self):
        events = []
        event = FakeEventHandle()

        class Runtime:
            def weight_sync(self, **kwargs):
                events.append("weight_sync")
                return event

            def wait_weight_sync(self, handle, layer_id):
                assert handle is event and layer_id == 23
                events.append("wait_weight_sync")
                handle.current_stream_wait()

        manager = SimpleNamespace(
            runtime=Runtime(),
            allocate_microbatch_slot=lambda layer_id: 23,
            update_placement=lambda layer_id, routing: events.append("placement"),
            reroute=lambda layer_id, probs, routing: (
                events.append("reroute") or probs,
                routing,
            ),
        )
        layer = SimpleNamespace(
            eplb_enabled=True,
            experts=_fake_moe_layer().experts,
            eplb_manager=manager,
            layer_number=4,
            _eplb_master_ptrs_registered=True,
            _eplb_weight_sync_event_handle=None,
            moe_layer_recompute=False,
            shared_experts_compute=lambda hidden: None,
            route=lambda hidden, mask: (
                events.append("route") or torch.ones(2, 2, dtype=torch.float16),
                torch.tensor([[True, False], [False, True]]),
            ),
            preprocess=lambda hidden, probs, routing: (
                events.append("preprocess") or hidden,
                probs,
            ),
            dispatch=lambda hidden, probs: (events.append("dispatch") or hidden, probs),
            routed_experts_compute=lambda hidden, probs: (
                events.append("experts") or hidden,
                None,
            ),
            combine=lambda output: events.append("combine") or output,
            postprocess=lambda output, shared: events.append("postprocess") or output,
        )
        wrapped = moe_layer_ultraep.moe_layer_ultraep_forward_wrapper(
            lambda *args, **kwargs: pytest.fail("original forward should not run")
        )
        output, bias = wrapped(layer, torch.ones(2, 2, requires_grad=True))
        assert output.shape == (2, 2) and bias is None
        assert events == [
            "route",
            "placement",
            "weight_sync",
            "reroute",
            "preprocess",
            "dispatch",
            "wait_weight_sync",
            "experts",
            "combine",
            "postprocess",
        ]
        assert event.wait_count == 1
        assert layer._eplb_weight_sync_event_handle is None

    def test_disabled_forward_delegates_unchanged(self):
        original = MagicMock(return_value=("output", "bias"))
        wrapped = moe_layer_ultraep.moe_layer_ultraep_forward_wrapper(original)
        layer = SimpleNamespace(eplb_enabled=False)
        hidden = torch.ones(1)
        assert wrapped(layer, hidden, intermediate_tensors="i", padding_mask="p") == (
            "output",
            "bias",
        )
        original.assert_called_once_with(
            layer,
            hidden_states=hidden,
            intermediate_tensors="i",
            padding_mask="p",
        )

    def test_enabled_init_requires_runtime(self, monkeypatch):
        monkeypatch.setattr(moe_layer_ultraep, "HAVE_EPLB", False)
        wrapped = moe_layer_ultraep.moe_layer_ultraep_init_wrapper(MagicMock())
        with pytest.raises(ImportError, match="ultra_ep could not be imported"):
            wrapped(object(), SimpleNamespace(moe_enable_ultraep=True))


class TestCheckpointFiltering:
    def test_grouped_linear_limits_physical_experts_and_restores_count(self):
        module = SimpleNamespace(num_gemms=4, num_local_master_experts=2)

        def original(self, *args, **kwargs):
            assert self.num_gemms == 2
            return {"count": self.num_gemms}

        result = te_grouped_linear_sharded_state_dict_wrapper(original)(module, None)
        assert result == {"count": 2}
        assert module.num_gemms == 4

    def test_grouped_mlp_filters_replica_keys_and_restores_count(self):
        module = SimpleNamespace(num_local_experts=4, num_local_master_experts=2)

        def original(self, **kwargs):
            assert self.num_local_experts == 2
            return {
                "linear_fc1.weight0": 0,
                "linear_fc1.weight1": 1,
                "linear_fc1.weight2": 2,
                "linear_fc2.bias3": 3,
                "metadata": 4,
            }

        result = te_grouped_mlp_sharded_state_dict_wrapper(original)(module)
        assert result == {
            "linear_fc1.weight0": 0,
            "linear_fc1.weight1": 1,
            "metadata": 4,
        }
        assert module.num_local_experts == 4

    @pytest.mark.parametrize(
        "wrapper,module,args",
        [
            (
                te_grouped_linear_sharded_state_dict_wrapper,
                SimpleNamespace(num_gemms=4, num_local_master_experts=2),
                (None,),
            ),
            (
                te_grouped_mlp_sharded_state_dict_wrapper,
                SimpleNamespace(num_local_experts=4, num_local_master_experts=2),
                (),
            ),
        ],
    )
    def test_grouped_checkpoint_wrappers_restore_counts_on_error(self, wrapper, module, args):
        attribute = "num_gemms" if hasattr(module, "num_gemms") else "num_local_experts"
        with pytest.raises(RuntimeError, match="expected"):
            wrapper(lambda *unused, **kwargs: (_ for _ in ()).throw(RuntimeError("expected")))(
                module, *args
            )
        assert getattr(module, attribute) == 4

    def test_native_filter_handles_wrapped_model_and_missing_config(self):
        config = SimpleNamespace(num_moe_experts=8, expert_model_parallel_size=2)
        model = SimpleNamespace(module=SimpleNamespace(config=config))
        state = {
            "decoder.mlp.linear_fc1.weight3": 3,
            "decoder.mlp.linear_fc1.weight4": 4,
            "decoder.mlp.linear_fc2.bias7": 7,
            "decoder.dense.weight": 8,
        }
        filtered = _filter_ultraep_native_model_state_dict(state, [model])
        assert filtered == {
            "decoder.mlp.linear_fc1.weight3": 3,
            "decoder.dense.weight": 8,
        }
        assert _filter_ultraep_native_model_state_dict(state, []) is state
        assert _filter_ultraep_native_model_state_dict(
            state, [SimpleNamespace()]
        ) is state

    @pytest.mark.parametrize("ckpt_format, should_filter", [("torch", True), ("torch_dist", False)])
    def test_generate_state_dict_filters_only_native_checkpoints(
        self, ckpt_format, should_filter
    ):
        config = SimpleNamespace(num_moe_experts=4, expert_model_parallel_size=2)
        models = [SimpleNamespace(config=config), SimpleNamespace(config=config)]
        original_state = {
            "model0": {"linear_fc1.weight0": 0, "linear_fc1.weight2": 2},
            "model1": {"linear_fc2.weight1": 1, "linear_fc2.weight3": 3},
        }

        def original(*args, **kwargs):
            return {key: dict(value) for key, value in original_state.items()}

        wrapped = generate_state_dict_ultraep_wrapper(original)
        result = wrapped(SimpleNamespace(ckpt_format=ckpt_format), models, None, None, None)
        if should_filter:
            assert result == {
                "model0": {"linear_fc1.weight0": 0},
                "model1": {"linear_fc2.weight1": 1},
            }
        else:
            assert result == original_state


class TestAutotuneTrainStep:
    @staticmethod
    def _install_manager_query(monkeypatch, managers):
        monkeypatch.setattr(
            eplb_manager_module,
            "get_collecting_eplb_managers",
            lambda: tuple(managers),
        )

    def test_fast_path_has_no_device_synchronization(self, monkeypatch):
        self._install_manager_query(monkeypatch, [])
        train_step = MagicMock(return_value="result")
        wrapped = ultraep_autotune_train_step_wrapper(train_step)
        with patch("torch.cuda.synchronize") as synchronize:
            assert wrapped(1, marker=True) == "result"
        synchronize.assert_not_called()
        train_step.assert_called_once_with(1, marker=True)

    def test_collecting_non_timed_iteration_reports_none(self, monkeypatch):
        manager = MagicMock()
        manager.autotune_needs_iteration_time = False
        self._install_manager_query(monkeypatch, [manager])
        wrapped = ultraep_autotune_train_step_wrapper(lambda: "result")
        with patch("torch.cuda.synchronize") as synchronize:
            assert wrapped() == "result"
        synchronize.assert_not_called()
        manager.autotune_iteration_end.assert_called_once_with(None)

    def test_timed_iteration_synchronizes_and_reports_all_managers(self, monkeypatch):
        first, second = MagicMock(), MagicMock()
        first.autotune_needs_iteration_time = False
        second.autotune_needs_iteration_time = True
        self._install_manager_query(monkeypatch, [first, second])
        wrapped = ultraep_autotune_train_step_wrapper(lambda: "result")
        with patch("torch.cuda.synchronize") as synchronize, patch(
            "hcu_megatron_bridge.training.ultraep_autotune.time.perf_counter",
            side_effect=[2.0, 2.125],
        ):
            assert wrapped() == "result"
        assert synchronize.call_count == 2
        first.autotune_iteration_end.assert_called_once_with(125.0)
        second.autotune_iteration_end.assert_called_once_with(125.0)

    def test_failed_train_step_does_not_advance_tuner(self, monkeypatch):
        manager = MagicMock()
        manager.autotune_needs_iteration_time = True
        self._install_manager_query(monkeypatch, [manager])

        def fail():
            raise RuntimeError("training failed")

        wrapped = ultraep_autotune_train_step_wrapper(fail)
        with patch("torch.cuda.synchronize"):
            with pytest.raises(RuntimeError, match="training failed"):
                wrapped()
        manager.autotune_iteration_end.assert_not_called()



def test_strict_checkpoint_reload_skips_only_replica_slots():
    layer = _fake_moe_layer()
    logical = layer.experts.state_dict()
    moe_layer_ultraep._eplb_register_redundant_experts(layer)
    layer.experts.load_state_dict(logical, strict=True)
    del logical['linear_fc1.weight0']
    with pytest.raises(RuntimeError, match='linear_fc1.weight0'):
        layer.experts.load_state_dict(logical, strict=True)


def test_patch_does_not_probe_unrelated_lazy_attributes(monkeypatch):
    source = types.ModuleType('_ultraep_source')
    alias = types.ModuleType('_ultraep_alias')
    lazy = types.ModuleType('_ultraep_lazy')
    source.target = alias.target = lambda: 1
    lazy.__getattr__ = lambda key: pytest.fail(f'unexpected lookup: {key}')
    for module in (source, alias, lazy):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(MegatronPatchesManager, 'patches_info', {})
    MegatronPatchesManager.register_patch('_ultraep_source.target', lambda: 2)
    MegatronPatchesManager.apply_patches()
    assert source.target() == alias.target() == 2


def test_no_autotune_advance_for_reference_model(monkeypatch):
    manager = MagicMock()
    monkeypatch.setattr(eplb_manager_module, 'get_collecting_eplb_managers', lambda: (manager,))
    wrapped = ultraep_autotune_train_step_wrapper(lambda **kwargs: 42)
    assert wrapped(model=[SimpleNamespace(config=SimpleNamespace())]) == 42
    manager.autotune_iteration_end.assert_not_called()
