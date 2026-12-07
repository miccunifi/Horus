"""The U-Net head's pieces and the post-processing (CPU): python tests/test_unet.py"""
import itertools

import numpy as np
import torch

from horus.dense import MMConv, Nest, UNet, cells, choose_postproc, class_crop, pool_labels, postproc, unet_plan, window


def test_unet():
    torch.manual_seed(0)
    plan = unet_plan([1.0, 1.0, 1.0], [240, 240, 155], 6)
    assert [round(m[0]) for m in plan["cell_mm"]] == [1, 2, 4, 8, 16, 32], plan
    spine = unet_plan([3.3, 0.625, 0.625], [24, 448, 448], 6)
    for sp in ([3.3, 0.625, 0.625], [4.8, 0.875, 0.875], [0.9, 0.469, 0.469], [4.4, 0.3125, 0.3125]):
        ks = cells(spine, sp)
        assert all(b % a == 0 for p, q in itertools.pairwise(ks) for a, b in zip(p, q)), ks   # cells nest exactly
        for k, mm in zip(ks[1:], spine["cell_mm"][1:]):                                 # within sqrt 2 of the plan
            assert all(m / 1.5 <= a * s <= m * 1.5 or a == 1 for a, s, m in zip(k, sp, mm)), (sp, ks)

    conv = MMConv(1, 4, radius=1.5)                      # the same kernel on every spacing: a constant stays constant
    one = [conv(torch.ones(1, 1, 12, 12, 12), sp)[0, :, 6, 6, 6] for sp in ([1, 1, 1], [0.5, 0.5, 3.0], [0.3, 1, 2])]
    assert all(torch.allclose(one[0], o, atol=1e-4) for o in one), one

    x = torch.randn(1, 3, 6, 4, 6)
    for r in ([2, 2, 2], [1, 2, 3], [1, 1, 1]):
        d, u = Nest(3, 5, up=False)(x, r), Nest(3, 5, up=True)(x, r)
        assert d.shape[2:] == tuple(n // k for n, k in zip(x.shape[2:], r)) and u.shape[2:] == tuple(
            n * k for n, k in zip(x.shape[2:], r))

    small = unet_plan([1.0, 1.0, 2.0], [64, 64, 32], 4)
    ks = cells(small, [1.0, 1.0, 2.0])
    T = [2 * k for k in ks[-1]]
    net = UNet(small, [4, 8, 16, 16], 3, dim=6, tokens={2: 1}).eval()
    toks = {2: torch.randn(1, 1, *[t // k for t, k in zip(T, ks[2])], 6)}
    img = torch.randn(1, 1, *T)
    with torch.no_grad():
        o, ds = net(img, [1.0, 1.0, 2.0], ks, toks)
        assert o.shape == (1, 3, *T) and set(ds) == {1, 2}
        assert torch.allclose(o, net(img, [1.0, 1.0, 2.0], ks, {})[0]), "the token projection starts at zero"

    v = torch.arange(27.0).view(3, 3, 3)
    w = window(v, [-1, 1, 2], [2, 2, 2], fill=-1)
    assert w[0].eq(-1).all() and w[1, 0, 0] == v[0, 1, 2] and w[1, 0, 1] == -1
    t = torch.zeros(8, 8, 8, dtype=torch.long)
    t[0, 0, 0] = 2                                       # one voxel of class 2 holds its 4^3 cell
    t[4:, 4:, 4:] = 1
    t[:4, :4, 4:] = -1
    p = pool_labels(t, [4, 4, 4], 3)
    assert p[0, 0, 0] == 2 and p[1, 1, 1] == 1 and p[0, 0, 1] == -1 and p[1, 0, 0] == 0

    lab = np.zeros((10, 10, 10), np.int64)
    lab[1:4, 1:4, 1:4] = 1                               # a blob of 27 voxels and a stray one
    lab[8, 8, 8] = 1
    assert postproc(lab, None, {1: [None, 0.0, True]}, 1.0).sum() == 27
    assert postproc(lab, None, {1: [None, 20.0, False]}, 1.0).sum() == 27    # the minimum size is in mm^3
    assert postproc(lab, None, {1: [None, 20.0, False]}, 0.5).sum() == 0
    q = np.zeros((2, 10, 10, 10), np.uint8)
    q[1][lab == 1], q[1, 5, 5, 5] = 200, 100             # a threshold of 0.3 adds a voxel
    assert postproc(lab, q, {1: [0.3, 0.0, False]}, 1.0).sum() == 29
    gt = lab.copy()
    gt[8, 8, 8] = 0
    rule = choose_postproc({1: [class_crop(lab == 1, None, gt == 1, gt >= 0, 1.0)]}, {1: [27.0, 27.0]})
    assert (postproc(lab, None, rule, 1.0) == gt).all(), rule


if __name__ == "__main__":
    test_unet()
    print("ok")
