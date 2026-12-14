# -*- coding: utf-8 -*-
"""
Created on Mon Jan 27 13:08:35 2020

@author: sayan

Modified: see convert_to_gpu.py. Device now comes from scripts/device.py.
"""
import torch

from scripts.device import get_device


def gpu_ts(x):
    x = torch.tensor(x).float()
    return x.to(get_device())


_CONST = {}


def gpu_const(x):
    """gpu_ts(x), built once per (value, device) and reused. For per-step
    constants (eps terms, zero accumulators) in the training loop, which would
    otherwise pay a host tensor construction and a host-to-device copy on
    every call. The result is shared: callers must not modify it in place."""
    key = (float(x), get_device())
    t = _CONST.get(key)
    if t is None:
        t = _CONST[key] = gpu_ts(x)
    return t


_EYE = {}


def gpu_eye(k):
    """torch.eye(k) on the device, built once per k and reused (shared: not to
    be modified in place)."""
    key = (int(k), get_device())
    t = _EYE.get(key)
    if t is None:
        t = _EYE[key] = torch.eye(int(k)).to(get_device())
    return t
