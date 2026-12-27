#!/usr/bin/env python3
from __future__ import annotations

import os

GPU_ENV_KEYS: tuple[str, ...] = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
)

_CALLER_GPU_ENV: dict[str, str | None] | None = None


def mask_process_gpu_env() -> dict[str, str | None]:
    global _CALLER_GPU_ENV
    if _CALLER_GPU_ENV is None:
        _CALLER_GPU_ENV = {key: os.environ.get(key) for key in GPU_ENV_KEYS}
    for key in GPU_ENV_KEYS:
        os.environ[key] = ""
    return dict(_CALLER_GPU_ENV)


def supervised_child_env() -> dict[str, str]:
    env = dict(os.environ)
    if _CALLER_GPU_ENV is None:
        return env
    for key, orig in _CALLER_GPU_ENV.items():
        if env.get(key) == "":
            if orig is None:
                env.pop(key, None)
            else:
                env[key] = orig
    return env
