import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("code/corrected", "code/revision"):
    sys.path.insert(0, os.path.join(ROOT, p))

import pytest


@pytest.fixture(autouse=True)
def float32_default():
    """vqc_corrected switches torch to float64 on import; GENN-Q code expects float32."""
    import torch
    torch.set_default_dtype(torch.float32)
    yield
