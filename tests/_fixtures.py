"""Shared inputs for the component tests."""
import os
import subprocess
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from scripts.convert_to_gpu import gpu                     # noqa: E402
from scripts.ld_regularisation import regularize_ld        # noqa: E402


def load(preset, region):
    """(Z, regularised LD) of one example region, on the device; the example
    data is generated on first use."""
    data = os.path.join(REPO, {"small": "examples/data", "medium": "examples/data_medium"}[preset])
    if not os.path.exists(os.path.join(data, "manifest.tsv")):
        subprocess.run([sys.executable, os.path.join(REPO, "examples", "make_example_data.py"),
                        "--preset", preset], check=True, stdout=subprocess.DEVNULL)
    z = np.loadtxt(os.path.join(data, f"region{region}.z"), usecols=1)
    ld_path = os.path.join(data, f"region{region}.npy")
    ld = np.load(ld_path) if os.path.exists(ld_path) else np.loadtxt(
        os.path.join(data, f"region{region}.ld"))
    LD = regularize_ld(gpu(torch.from_numpy(ld.astype(np.float32))))
    Z = gpu(torch.from_numpy(z.astype(np.float32)))
    return Z, LD
