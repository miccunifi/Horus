"""One optimisation step of multi-grain LeJEPA on synthetic scans with a tiny Horus (needs a CUDA GPU).

    python tests/test_pretrain.py
"""
import torch

from horus.lejepa import LeJEPA
from horus.model import Horus
from horus.pretrain import optimizers


def main():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    enc = Horus(d_model=64, depth=4, head_dim=16, num_heads=4, attn_every=2)
    enc.grad_checkpoint = True
    net = LeJEPA(enc, proj_hidden=64, proj_dim=16, sigreg_slices=32).to(dev)
    opts = optimizers(net, 1e-3, 0.05)
    x = torch.linspace(-1, 1, 96, device=dev)
    r = (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2).sqrt()
    vol = (r < 0.8).float() * (1 + 0.3 * torch.rand(96, 96, 96, device=dev))
    scans = [(vol, (1.5, 1.5, 1.5)), (vol[:, :, ::2].sqrt(), (1.5, 1.5, 3.0))]   # one session, two "contrasts"
    session = torch.tensor([0, 0], device=dev)
    for grain in (16.0, 8.0):   # 8 mm: local views at 8, global views at 16
        gen = torch.Generator(dev).manual_seed(1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(scans, session, grain, gen)
        for o in opts:
            o.zero_grad(set_to_none=True)
        out["loss"].backward()
        assert torch.isfinite(out["loss"]), out
        for name in ("patch_embed.G_unit", "mask_token", "blocks.0.ffn.0.weight", "blocks.1.qkv.weight"):
            g = dict(enc.named_parameters())[name].grad
            assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
        for o in opts:
            o.step()
        print(f"grain {grain:g}: " + " ".join(f"{k} {v.item():.4g}" for k, v in out.items()), flush=True)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
