# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Keep transient UltraEP slots out of MCore DDP and optimizer state."""

from contextlib import contextmanager
from functools import wraps


@contextmanager
def _masters_only(chunks):
    replicas = []
    try:
        for chunk in chunks:
            for param in chunk.parameters():
                if getattr(param, 'is_eplb_replica', False) and param.requires_grad:
                    param.requires_grad_(False)
                    replicas.append(param)
        yield
    finally:
        for param in replicas:
            param.requires_grad_(True)


def ddp_init_wrapper(original):
    @wraps(original)
    def wrapper(self, config, ddp_config, module, *args, **kwargs):
        with _masters_only([module]):
            return original(self, config, ddp_config, module, *args, **kwargs)

    return wrapper


def param_groups_wrapper(original):
    @wraps(original)
    def wrapper(model_chunks, *args, **kwargs):
        with _masters_only(model_chunks):
            return original(model_chunks, *args, **kwargs)

    return wrapper


def param_layout_wrapper(original):
    @wraps(original)
    def wrapper(params, *args, **kwargs):
        masters = [p for p in params if not getattr(p, 'is_eplb_replica', False)]
        return original(masters, *args, **kwargs)

    return staticmethod(wrapper)


def param_buffer_wrapper(original):
    @wraps(original)
    def wrapper(self, ddp_config, param_dtype, grad_dtype, params_with_names, *args, **kwargs):
        masters = [(p, n) for p, n in params_with_names if not getattr(p, 'is_eplb_replica', False)]
        return original(self, ddp_config, param_dtype, grad_dtype, masters, *args, **kwargs)

    return wrapper


def backward_hook_wrapper(original):
    """Defer DDP readiness until replica gradients have reached their masters."""
    @wraps(original)
    def wrapper(self, param):
        if not getattr(param, 'is_eplb_master', False):
            return original(self, param)
        param._ddp_bucket_group = self.param_to_bucket_group[param]
        param._eplb_ddp = self
        if self.ddp_config.overlap_param_gather:
            param._eplb_forward_pre_hook = self._make_forward_pre_hook()

        def hook(*unused):
            if param.grad is not None:
                if not param.grad_added_to_main_grad or getattr(param, 'zero_out_wgrad', False):
                    param.main_grad.add_(param.grad.data)
                param.grad = None

        return hook

    return wrapper
