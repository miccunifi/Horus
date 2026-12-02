"""Summaries and layer specs (CPU): python tests/test_features.py"""
import torch

from horus.features import EarlyStop, parse_layers, summarize


def test_features():
    assert parse_layers("quartiles", 16) == [4, 8, 12, 16] and parse_layers("quartiles", 8) == [2, 4, 6, 8]
    assert parse_layers("last", 8) == [8] and parse_layers("3,5", 8) == [3, 5]
    torch.manual_seed(0)
    tokens = torch.randn(2, 5, 6, 7, 32)
    tokens[:, 0] = 0                                     # cells not read
    fg = torch.ones(5, 6, 7, dtype=torch.bool)
    x = tokens[:, 1:].reshape(2, -1, 32)
    assert torch.allclose(summarize(tokens, fg, "mean"), x.mean(1), atol=1e-6)
    assert summarize(tokens, fg, "std").shape == (2, 64)
    pca = torch.linalg.qr(torch.randn(2, 32, 8))[0]
    c = summarize(tokens, fg, "cov", pca)
    assert c.shape == (2, 32 + 8 * 9 // 2) and torch.isfinite(c).all()
    z = (x - x.mean(1, keepdim=True)) @ pca              # the square root squares back to the covariance
    root = torch.zeros(2, 8, 8)
    iu = torch.triu_indices(8, 8)
    root[:, iu[0], iu[1]] = c[:, 32:]
    root = root + root.triu(1).mT
    assert torch.allclose(root @ root, z.mT @ z / (z.shape[1] - 1), atol=1e-4)
    s = EarlyStop(2, higher_is_better=True)
    assert [s.step(v) for v in (1, 2, 1.5, 1.9)] == [(True, False), (True, False), (False, False), (False, True)]


if __name__ == "__main__":
    test_features()
    print("ok")
