from functools import lru_cache
from itertools import product

import numpy as np
import torch
from scipy.linalg import null_space


@lru_cache(None)
def singlet_sector(name, interaction):
    sites = len(name) + name.count("s")
    particles = name.count("s") + name.count("d")
    basis = np.array([
        row for row in product(range(4), repeat=sites)
        if sum(i & 1 for i in row) == sum(i >> 1 for i in row) == particles
    ])
    indices = basis @ 4 ** np.arange(sites - 1, -1, -1)
    bits = [int(x) for x in basis @ 4 ** np.arange(sites)]
    index = {x: i for i, x in enumerate(bits)}
    h = np.zeros((4, len(bits), len(bits)))
    h[0] = np.diag(interaction * ((basis == 3).sum(1) - particles / 2))
    h[1] = np.diag(np.array([0., 1., 1., 2.])[basis] @ (-1.) ** np.arange(sites))
    raised = {}
    for i, x in enumerate(bits):
        for j in range(2 * sites - 2):
            if ((x >> j) ^ (x >> (j + 2))) & 1:
                h[2 + j // 2 % 2, i, index[x ^ (5 << j)]] = 2 * ((x >> (j + 1)) & 1) - 1
        for j in range(0, 2 * sites, 2):
            if (x >> j) & 3 == 2:
                raised.setdefault(x ^ (3 << j), []).append(i)
    plus = np.zeros((len(raised), len(bits)))
    for row, cols in enumerate(raised.values()):
        plus[row, cols] = 1
    v = null_space(plus)
    singlet = (np.eye(16)[6] - np.eye(16)[9]) * 2**-0.5
    cells = {"s": singlet, "h": np.eye(4)[0], "d": np.eye(4)[3]}
    anchor = np.ones(1)
    for key in name:
        anchor = np.kron(anchor, cells[key])
    diff = v.T @ anchor[indices]
    diff[0] -= 1
    if diff @ diff > 1.e-25:
        v -= 2 * np.outer(v @ diff, diff) / (diff @ diff)
    return indices, v, v.T @ h @ v


def dot(a, b):
    return (a.conj() * b).sum(-1, keepdim=True)


def kron(a, b):
    return (a[..., :, None] * b[..., None, :]).flatten(-2)


def normalize(x):
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def pair(a, b, ab):
    base = kron(a, b)
    return (ab / dot(base, ab) - base).reshape(len(a), a.size(-1), b.size(-1))


def tile(z, pairs, triples, bulk=True):
    batch, left_dim, _, right_dim = triples.shape
    eye = torch.eye(16, dtype=z.dtype, device=z.device)
    closed = torch.cat([z[:, None], pairs], dim=1)
    if bulk:
        closed = torch.cat([closed, eye.expand(batch, -1, -1)], dim=1)
    width = 8 + 4 * right_dim
    left = z.new_zeros(batch, closed.size(1), 4, width)
    left[:, :, :, :4] = closed.view(batch, -1, 4, 4)
    left[:, 0, :, 4:8] = eye[:4, :4]
    left[:, 1:1+left_dim, :, 8:] = triples.reshape(batch, left_dim, 4, -1)
    right = z.new_zeros(batch, width, 4, 17 + right_dim)
    right[:, :4, :, 0] = eye[:4, :4]
    right[:, 4:8, :, 1:17] = eye.view(4, 4, 16)
    right[:, 8:, :, 17:] = torch.eye(width - 8, dtype=z.dtype, device=z.device).view(-1, 4, right_dim)
    return [left, right]


def assemble(x, sites, shifted):
    z = x["s"]
    batch, cells = len(z), sites // 2
    pairs = pair(z, z, x["ss"])
    a, b = tile(z, pairs, x["sss"].view(batch, 16, 16, 16))
    if not shifted:
        return [a[:, :1], b] + [a, b] * (cells - 2) + [a, b[:, :, :, :1]]
    d, h = x["d"], x["h"]
    eye = torch.eye(4, dtype=z.dtype, device=z.device)
    first = z.new_zeros(batch, 1, 4, 5)
    first[:, 0, :, 0] = d
    first[:, 0, :, 1:] = eye
    last = torch.cat([h[:, None], pair(z, h, x["sh"]), eye.expand(batch, -1, -1)], 1)[..., None]
    left = tile(z, pair(d, z, x["ds"]), x["dss"].view(batch, 4, 16, 16), False)
    right = tile(z, pairs, x["ssh"].view(batch, 16, 16, 4))
    return [first] + left + [a, b] * (cells - 3) + right + [last]


def contract(env, a, b):
    block = env @ b.flatten(2)
    return a.flatten(1, 2).mH @ block.reshape(len(a), -1, b.size(-1))


def overlap(x, y):
    env = x[0].new_ones(len(x[0]), 1, 1)
    for a, b in zip(x, y, strict=True):
        env = contract(env, a, b)
    return env[:, 0, 0]


def fidelity(x, y):
    return overlap(x, y).abs().square() / (overlap(x, x).real * overlap(y, y).real)
