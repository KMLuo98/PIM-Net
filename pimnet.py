import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from mps import assemble, dot, fidelity, kron, normalize, overlap, singlet_sector


ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "settings.json").read_text())
N, DT = CFG["steps"], CFG["dt"]
SWITCH, SECOND = CFG["switches"]
MID = N // 2
INNER = MID - SWITCH
torch.set_default_dtype(torch.float64)


def fourier(t, count=16):
    phase = torch.arange(1, count + 1, device=t.device) * (2 * torch.pi) * t[..., None]
    return torch.cat([phase.cos(), phase.sin()], -1)


def prefix_products(steps):
    while steps.size(2) > 1:
        n = 2 * (steps.size(2) // 2)
        pairs = steps[:, :, 1:n:2] @ steps[:, :, :n:2]
        steps = torch.cat([pairs, steps[:, :, n:]], 2)
    result = steps[:, :, 0]
    span = 1
    while span < result.size(1):
        result = torch.cat([result[:, :span], result[:, span:] @ result[:, :-span]], 1)
        span *= 2
    eye = torch.eye(result.size(-1), device=result.device, dtype=result.dtype)
    return torch.cat([eye.expand(len(result), 1, -1, -1), result], 1)


class Drive(nn.Module):
    def __init__(self, levels=None):
        super().__init__()
        start = torch.from_numpy(np.load(ROOT / "initial.npy", allow_pickle=False))
        offset = torch.tensor([0., 5.])
        scale = torch.tensor([0.88, 2.1])
        if levels is not None:
            half = (levels - 1) / 2
            scaled = ((start - offset) / scale).clamp(-1., 1.)
            start = offset + scale * (torch.round(half * scaled) / half)
        self.register_buffer("start", start)
        self.register_buffer("offset", offset)
        self.register_buffer("scale", scale)
        self.register_buffer("centers", (torch.arange(N) + 0.5) / N)
        nodes, weights = np.polynomial.legendre.leggauss(CFG["quadrature_order"])
        self.register_buffer("nodes", torch.from_numpy((nodes + 1) / 2), persistent=False)
        self.register_buffer("weights", torch.from_numpy(weights / 2), persistent=False)
        self.register_buffer("edges", torch.tensor(CFG["subintervals"]), persistent=False)
        self.gain = CFG["field_scale"] if levels is None else CFG["ablation"]["field_scale"]

    def coefficients(self, raw):
        x = ((self.start - self.offset) / self.scale).clamp(-1, 1)
        y = torch.tanh(self.gain * torch.tanh(raw))
        return self.offset + self.scale * ((x + y) / (1 + x * y))

    def kernel(self, t):
        phase = torch.pi * (t[..., None] - self.centers)
        return torch.softmax(-2 * phase.sin().square() / (CFG["sigma"] * (2 * torch.pi / N)**2), -1)

    def forward(self, t, coeff):
        return self.kernel(t) @ coeff

    def averages(self, coeff):
        spans = self.edges.diff()
        nodes = self.edges[:-1, None] + spans[:, None] * self.nodes
        avg = (self.kernel(nodes / N) * self.weights[None, :, None]).sum(1)
        j = torch.arange(N, device=coeff.device)
        shifted = coeff[(j[:, None] + j) % N].reshape(N, -1)
        return (avg @ shifted).view(len(spans), N, 2).transpose(0, 1), spans


class Fragment(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        ix, basis, h = singlet_sector(name, CFG["U"])
        self.rank = basis.shape[1]
        self.size = 4 ** (len(name) + name.count("s"))
        if len(name) == 3:
            self.register_buffer("ix", torch.tensor(ix, dtype=torch.long))
            self.register_buffer("V", torch.tensor(basis, dtype=torch.complex128))
            self.register_buffer("op", torch.tensor(h.transpose(1, 0, 2).reshape(self.rank, -1), dtype=torch.complex128))
        else:
            v = torch.zeros(self.size, self.rank, dtype=torch.complex128)
            v[ix] = torch.tensor(basis, dtype=v.dtype)
            self.register_buffer("V", v)
            self.register_buffer("H", torch.tensor(h))

    def fields(self, u, parity):
        p = 1 if self.name.startswith("d") else parity
        d, z = u.unbind(-1)
        return p * z, 1 + p * d, 1 - p * d

    def frame(self, u, dt, parity):
        a, b, c = self.fields(u, parity)
        h = self.H[0] + a[..., None, None] * self.H[1]
        h = h + b[..., None, None] * self.H[2] + c[..., None, None] * self.H[3]
        steps = torch.linalg.matrix_exp((-1j * dt)[..., None, None] * h)
        return prefix_products(steps)

    def physical(self, z, frames=None):
        if self.rank == 1:
            return self.V[:, 0].expand(*z.shape[:-1], -1), None
        coords = normalize(torch.cat([torch.ones_like(z[..., :1]), z], -1))
        rotated = coords if frames is None else (frames @ coords.unsqueeze(-1))[..., 0]
        return rotated @ self.V.T, coords

    def evolve(self, x, u, dt, parity):
        factors = torch.stack([torch.ones_like(dt), *self.fields(u, parity)], -1)
        scale = (-1j * dt[..., None] * factors).reshape(-1, u.size(2), 4, 1)
        x = x.reshape(-1, self.rank)
        for substep in range(u.size(2)):
            term = x
            for j in range(1, CFG["taylor_order"] + 1):
                parts = (term @ self.op).view(len(x), 4, -1)
                term = (scale[:, substep] * parts).sum(1) / j
                x = x + term
        return x.view(*u.shape[:2], -1)

    def triple(self, z, fragments, grid=None):
        a, b, c = [fragments[key] for key in self.name]
        base = kron(kron(a, b), c)
        projection = base[..., self.ix]
        corr = z @ self.V.T
        corr = corr - projection * dot(projection, corr)
        result = corr.new_zeros(*corr.shape[:-1], self.size)
        result[..., self.ix] = corr
        if grid is None:
            return result
        ab = fragments[self.name[:2]]
        bc = fragments[self.name[1:]]
        pred = kron(ab / dot(kron(a, b), ab), c) + kron(a, bc / dot(kron(b, c), bc)) - base
        x = normalize((pred[..., self.ix] + corr) @ self.V)
        step = self.evolve(x[:, :-1], *grid)
        delta = step - x[:, 1:] * dot(x[:, 1:], step)
        return result, delta.abs().square().sum()


def mlp(inputs, hidden, outputs):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, outputs))


class PIMNet(nn.Module):
    def __init__(self, sites=CFG["sites"], levels=None):
        super().__init__()
        if sites < 6 or sites % 2 or SECOND != N - SWITCH:
            raise ValueError((sites, SWITCH, SECOND))
        self.sites = sites
        self.pulse = Drive(levels)
        self.shared = nn.Sequential(nn.Linear(32, 64), nn.Tanh(), nn.Linear(64, 48), nn.Tanh())
        self.drive = nn.Linear(48, 2)
        self.local = nn.ModuleDict({k: Fragment(k) for k in ("s", "ss", "d", "h", "ds", "sh")})
        self.state = mlp(51, 64, 62)
        self.block = nn.ModuleDict({k: Fragment(k) for k in ("sss", "dss", "ssh")})
        self.nn3 = mlp(307, 160, 550)
        for layer in (self.drive, self.state[-1], self.nn3[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        n = torch.arange(SWITCH + 1)
        inner = n.clamp_max(INNER)
        self.register_buffer("grid", torch.stack([n, MID - inner, MID + inner, N - n]))
        self.register_buffer("parity", torch.tensor([1., -1., -1., 1.])[:, None, None])
        self.register_buffer("orientation", torch.tensor([1., -1., 1., -1.])[:, None, None])

    def coefficients(self):
        return self.pulse.coefficients(self.drive(self.shared(fourier(self.pulse.centers))))

    def amplitudes(self, index, parity, origin):
        t = index / N
        coords = torch.stack([t, parity.expand_as(t), (index - origin) / SWITCH], -1)
        features = torch.cat([self.shared(fourier(t)), coords], -1)
        z = self.state(features)
        z3 = self.nn3(torch.cat([features, fourier(t, 128)], -1))
        s, s3 = CFG["state_scales"]
        z = torch.complex(*z.chunk(2, -1)) * s * torch.tanh(index[..., None] / 10)
        z3 = torch.complex(*z3.chunk(2, -1)) * s3 * torch.tanh(index[..., None] / 2)
        return z, z3

    def fragments(self, coeff):
        avg, spans = self.pulse.averages(coeff)
        idx = self.grid
        valid = idx[:, :-1] != idx[:, 1:]
        u = avg[torch.minimum(idx[:, 1:], idx[:, :-1])]
        u = torch.where(self.orientation[..., None] > 0, u, u.flip(2))
        dt = torch.where(self.orientation > 0, DT * spans, -DT * spans.flip(0))
        dt = dt * valid[..., None]
        z, z3 = self.amplitudes(idx, self.parity[..., 0], idx[:, :1])
        x, residuals = {}, {}
        offset = 0
        for key, f in self.local.items():
            rows = slice(None) if key in ("s", "ss") else slice(1, 3)
            part = z[rows, :, offset:offset+f.rank-1]
            offset += f.rank - 1
            frames = f.frame(u[rows], dt[rows], self.parity[rows]) if f.rank > 1 else None
            x[key], coords = f.physical(part, frames)
            if coords is not None:
                before, after = coords[:, :-1], coords[:, 1:]
                delta = after - before * dot(before, after)
                residuals[key] = (delta.abs().square().sum(-1) * valid[rows]).sum()
        offset = 0
        for key, f in self.block.items():
            rows = slice(None) if key == "sss" else slice(1, 3)
            part = z3[rows, :, offset:offset+f.rank]
            offset += f.rank
            local = {k: v[rows] if len(v) == 4 else v for k, v in x.items()}
            grid = u[rows], dt[rows], self.parity[rows]
            x[key], residuals[key] = f.triple(part, local, grid)
        r = residuals
        bulk = self.sites // 2 - 1
        r12 = r["s"] + r["ss"] + (r["ds"] + r["sh"]) / bulk
        r3 = r["sss"] + (r["dss"] + r["ssh"]) / bulk
        return x, r12 / (N * DT**2), r3 / (N * DT**2)

    def target(self, shifted):
        v = self.local["s"].V[:, 0]
        eye = torch.eye(4, dtype=v.dtype, device=v.device)
        dimer = [v.view(1, 1, 4, 4), eye.view(1, 4, 4, 1)]
        if not shifted:
            return dimer * (self.sites // 2)
        left, right = eye[3].view(1, 1, 4, 1), eye[0].view(1, 1, 4, 1)
        return [left] + dimer * (self.sites // 2 - 1) + [right]

    def constraints(self, x):
        outer = {k: x[k][[0, 3]] for k in ("s", "ss", "sss")}
        inner = {k: v[1:3] if len(v) == 4 else v for k, v in x.items()}
        a = assemble({k: v[:, SWITCH] for k, v in outer.items()}, self.sites, False)
        b = assemble({k: v[:, INNER] for k, v in inner.items()}, self.sites, True)
        joins = fidelity(a, b)

        def endpoint(parts, row, shifted):
            y = assemble({k: v[row:row+1, 0] for k, v in parts.items()}, self.sites, shifted)
            return overlap(y, self.target(shifted)).abs().square()[0] / overlap(y, y).real[0]

        return endpoint(outer, 1, False), endpoint(inner, 0, True), joins

    def forward(self):
        coeff = self.coefficients()
        x, r12, r3 = self.fragments(coeff)
        f, g, joins = self.constraints(x)
        wa, wg, wf, w12, w3 = CFG["loss_weights"]
        loss = -wa * joins.log().mean() - wf * f.log() - wg * g.log()
        loss = loss + (self.sites // 2) * (w12 * r12 + w3 * r3)
        return loss, torch.stack([r12, r3, joins[0], joins[1], g, f])

    def save(self, path):
        arrays = {name: value.detach().cpu().numpy() for name, value in self.state_dict().items()}
        with Path(path).open("xb") as fp:
            np.savez_compressed(fp, **arrays, sites=self.sites, gain=self.pulse.gain)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            model = cls(int(arrays["sites"]))
            model.pulse.gain = float(arrays["gain"])
            model.load_state_dict({k: torch.from_numpy(arrays[k]) for k in model.state_dict()})
        return model.eval()
