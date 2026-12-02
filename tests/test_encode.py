"""Smoke test of the encoder (needs a CUDA GPU): python tests/test_encode.py"""
import torch

from horus import Horus
from horus.model import to_grid


def test_encode():
    torch.manual_seed(0)
    model = Horus(d_model=64, depth=4, head_dim=16, num_heads=4, attn_every=2, bidir="alternate_gdn").cuda().eval()
    volume = torch.rand(90, 100, 40)
    spacing = (1.0, 1.0, 2.5)
    with torch.inference_mode():
        out = model.encode(volume, spacing, grain=8)
        assert out["tokens"].shape == (12, 13, 14, 64) and out["fg"].shape == (12, 13, 14)
        assert torch.isfinite(out["mean"]).all()
        roi = torch.zeros(90, 100, 40, dtype=torch.bool)
        roi[10:30, 10:30, 5:15] = True
        part = model.encode(volume, spacing, grain=4, cells=roi, curves=["hilbert"])
        read = part["tokens"].abs().sum(-1) > 0
        assert read.equal(to_grid(roi, read.shape).to(read.device)), "only the masked cells are read"
        both = model.encode(volume, spacing, grain=8, layers=[2, 4])
        assert both["tokens"].shape == (2, 12, 13, 14, 64) and both["mean"].shape == (2, 64)
        assert torch.allclose(both["tokens"][1], out["tokens"], atol=1e-5), "one pass gives the last block too"
        box = model.encode(volume, spacing, grain=4, cells=roi, curves=["hilbert"], trim=True)
        o, s = box["origin"], box["tokens"].shape[:3]
        assert box["tokens"].equal(part["tokens"][o[0]:o[0] + s[0], o[1]:o[1] + s[1], o[2]:o[2] + s[2]])
    assert to_grid(out["fg"], [24, 26, 10]).shape == (24, 26, 10)


if __name__ == "__main__":
    test_encode()
    print("ok")
