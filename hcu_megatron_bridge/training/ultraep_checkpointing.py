# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Modification Copyright© 2025 Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""UltraEP checkpoint helpers."""

from functools import wraps
import re


_ULTRAEP_EXPERT_KEY = re.compile(r'(?:linear_fc1|linear_fc2)\.(?:weight|bias)(\d+)$')


def _filter_ultraep_native_model_state_dict(model_state_dict, model_chunks):
    """Drop physical replica slots from native model checkpoint state dicts."""
    if not model_chunks:
        return model_state_dict

    module = model_chunks[0]
    config = getattr(module, 'config', None)
    while config is None and hasattr(module, 'module'):
        module = module.module
        config = getattr(module, 'config', None)
    if config is None:
        return model_state_dict
    ep_size = getattr(config, 'expert_model_parallel_size', None)
    if not ep_size or not getattr(config, 'num_moe_experts', None):
        return model_state_dict
    num_local_master = config.num_moe_experts // ep_size

    filtered = {}
    for key, value in model_state_dict.items():
        match = _ULTRAEP_EXPERT_KEY.search(key)
        if match and int(match.group(1)) >= num_local_master:
            continue
        filtered[key] = value
    return filtered


def generate_state_dict_ultraep_wrapper(original_func):
    """Filter UltraEP replica parameters from native torch checkpoints."""

    @wraps(original_func)
    def wrapper(ckpt_cfg, model, *args, **kwargs):
        state_dict = original_func(ckpt_cfg, model, *args, **kwargs)
        if ckpt_cfg.ckpt_format != 'torch_dist':
            for index in range(len(model)):
                key = 'model' if len(model) == 1 else f'model{index}'
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict[key] = _filter_ultraep_native_model_state_dict(
                        state_dict[key], [model[index]]
                    )
        return state_dict

    return wrapper


def te_grouped_linear_sharded_state_dict_wrapper(original_func):
    """Emit only master experts and logical EP metadata when replicas exist."""

    @wraps(original_func)
    def wrapper(self, tp_axis_map, prefix="", sharded_offsets=(), metadata=None):
        num_local_master = getattr(self, 'num_local_master_experts', None)
        if num_local_master is None or self.num_gemms <= num_local_master:
            return original_func(self, tp_axis_map, prefix, sharded_offsets, metadata)

        real_num_gemms = self.num_gemms
        self.num_gemms = num_local_master
        try:
            return original_func(self, tp_axis_map, prefix, sharded_offsets, metadata)
        finally:
            self.num_gemms = real_num_gemms

    return wrapper


def te_grouped_mlp_sharded_state_dict_wrapper(original_func):
    """Restore logical local expert count while constructing a dist checkpoint."""

    @wraps(original_func)
    def wrapper(self, prefix='', sharded_offsets=(), metadata=None):
        num_local_master = getattr(self, 'num_local_master_experts', None)
        if num_local_master is None or self.num_local_experts <= num_local_master:
            return original_func(
                self, prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
            )

        real_num_local_experts = self.num_local_experts
        self.num_local_experts = num_local_master
        try:
            state_dict = original_func(
                self, prefix=prefix, sharded_offsets=sharded_offsets, metadata=metadata
            )
        finally:
            self.num_local_experts = real_num_local_experts

        filtered = {}
        for key, value in state_dict.items():
            match = re.search(r'(?:weight|bias)(\d+)', key)
            if match and int(match.group(1)) >= num_local_master:
                continue
            filtered[key] = value
        return filtered

    return wrapper
