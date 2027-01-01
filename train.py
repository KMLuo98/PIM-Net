import argparse
from pathlib import Path

import torch

from pimnet import CFG, PIMNet


def train(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = PIMNet(args.sites, args.levels).to(args.device)
    if args.field_only:
        model.state.requires_grad_(False)
        model.nn3.requires_grad_(False)
    modules = [model.shared, model.drive, model.state, model.nn3]
    groups = [{"params": layer.parameters(), "lr": rate}
              for layer, rate in zip(modules, CFG["learning_rates"], strict=True)]
    optimizer = torch.optim.Adam(groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.updates, eta_min=CFG["min_lr"]
    )
    print("update,loss,R12,R3,Aa,Ab,G_trial,F_trial")
    for step in range(args.updates + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < args.updates):
            loss, metrics = model()
        if step % 25 == 0 or step == args.updates:
            print(step, loss.item(), *metrics.detach().tolist(), sep=",", flush=True)
        if step < args.updates:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CFG["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
    model.save(args.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", type=int, default=CFG["sites"])
    parser.add_argument("--updates", type=int, default=CFG["updates"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=CFG["seed"])
    parser.add_argument("--levels", type=int, choices=CFG["ablation"]["initial_levels"])
    parser.add_argument("--field-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("fit.npz"))
    train(parser.parse_args())
