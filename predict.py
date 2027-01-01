import argparse
from pathlib import Path

import numpy as np
import torch

from mps import assemble, contract, overlap
from pimnet import CFG, DT, MID, N, ROOT, SECOND, SWITCH, PIMNet


def interval(model, coeff, index, origin, direction):
    pulse = model.pulse
    distance = direction * (index - origin)
    full = int(distance)
    edges = pulse.edges if direction > 0 else 1 - pulse.edges.flip(0)
    grid = torch.arange(full, device=coeff.device)
    spans = edges.diff()
    avg, _ = pulse.averages(coeff)
    fields = avg[origin + direction * grid - int(direction < 0)]
    if direction < 0:
        fields = fields.flip(1)
    dt = spans.expand(full, -1)
    if distance > full:
        partial = edges.clamp_max(distance - full)
        nodes = partial[:-1, None] + partial.diff()[:, None] * pulse.nodes
        t = (origin + direction * (full + nodes)) / N
        last = (pulse(t, coeff) * pulse.weights[None, :, None]).sum(1)
        fields = torch.cat([fields, last[None]], dim=0)
        dt = torch.cat([dt, partial.diff()[None]], dim=0)
    return fields[None], direction * DT * dt[None]


@torch.no_grad()
def state(model, tau):
    if not 0 <= tau <= 1:
        raise ValueError(tau)
    index = N * tau
    if abs(index - round(index)) < 1.e-12:
        index = round(index)
    row = 0 if index <= SWITCH else 1 if index <= MID else 2 if index < SECOND else 3
    shifted = row in (1, 2)
    origin = (0, MID, MID, N)[row]
    direction = (1, -1, 1, -1)[row]
    coeff = model.coefficients()
    field = model.pulse(coeff.new_tensor([tau]), coeff)[0]
    u, dt = interval(model, coeff, index, origin, direction)
    parity = model.parity[row, 0]
    z, z3 = model.amplitudes(coeff.new_tensor([index]), parity, origin)
    x = {}
    offset = 0
    for name, f in model.local.items():
        part = z[:, offset:offset+f.rank-1]
        offset += f.rank - 1
        if not shifted and name not in ("s", "ss"):
            continue
        frames = f.frame(u, dt, parity)[:, -1] if f.rank > 1 and u.size(1) else None
        x[name], _ = f.physical(part, frames)
    offset = 0
    for name, f in model.block.items():
        part = z3[:, offset:offset+f.rank]
        offset += f.rank
        if shifted or name == "sss":
            x[name] = f.triple(part, x)
    y = assemble(x, model.sites, shifted)
    y[0] = y[0] / overlap(y, y).real.sqrt()
    return field, y


@torch.no_grad()
def observables(model, y, phi):
    half = model.sites // 2
    norm = y[0].new_ones(1, 1, 1)
    first = torch.zeros_like(norm)
    second = torch.zeros_like(norm)
    charge = torch.zeros_like(norm)
    kick = norm
    phase = complex(np.exp(-1j * phi) - 1)
    for i, a in enumerate(y):
        u = a[:, :, 3, :]
        double = u.mH @ (norm @ u)
        second = contract(second, a, a) + double + 2 * u.mH @ (first @ u)
        first = contract(first, a, a) + double
        charge = contract(charge, a, a)
        if i < half:
            empty = a[:, :, 0, :]
            charge = charge + empty.mH @ (norm @ empty) - double
        kick = contract(kick, a, a) + phase * (u.mH @ (kick @ u))
        norm = contract(norm, a, a)
    d = (first / norm).real
    variance = (second / norm).real - d.square()
    loss = 1 - (kick / norm).abs().square()
    return {
        "F_trial": overlap(model.target(False), y).abs().square().item(),
        "G_trial": overlap(model.target(True), y).abs().square().item(),
        "Q": (charge / norm).real.item(),
        "D": d.item(),
        "var_D": variance.item(),
        "epsilon": loss.item(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tau", type=float)
    parser.add_argument("--model", type=Path, default=ROOT / "model.npz")
    parser.add_argument("--phi", type=float, default=CFG["pulse"]["phase_pi"] * np.pi)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = PIMNet.load(args.model).to(args.device)
    field, y = state(model, args.tau)
    values = observables(model, y, args.phi)
    values.update(delta=field[0].item(), Delta=field[1].item())
    print(",".join(values))
    print(*values.values(), sep=",")
    if args.out:
        with args.out.open("xb") as fp:
            tensors = {f"A{i:03d}": a[0].cpu().numpy() for i, a in enumerate(y)}
            np.savez_compressed(fp, tau=args.tau, field=field.cpu().numpy(), **tensors)
