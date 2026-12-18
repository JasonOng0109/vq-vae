"""Training loops. They load only the train and val splits (G4)."""
import copy
import os
import subprocess
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from vqx import models
from vqx.data import load_split

TRAIN_SPLITS = ("train", "val")
BATCH = 128
MAX_MINUTES = 20.0


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def git_hash() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def _data(dataset: str, dev):
    (xt, yt), (xv, yv) = (load_split(dataset, s) for s in TRAIN_SPLITS)
    return xt.to(dev), yt.to(dev), xv.to(dev), yv.to(dev)


def _batches(n: int, gen: torch.Generator):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, BATCH):
        yield perm[i:i + BATCH]


@torch.no_grad()
def _logits(model, x):
    return torch.cat([model(x[i:i + 512]) for i in range(0, len(x), 512)])


def better(cand: tuple, best: tuple | None) -> bool:
    """Selection key for f: higher val AUC; ties broken by lower val BCE (buglog 1)."""
    return best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[1] < best[1])


def train_classifier(name: str, dataset: str, seed: int, epochs: int, lr: float = 1e-3):
    dev = device()
    xt, yt, xv, yv = _data(dataset, dev)
    model = models.build(name, seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, t0, log = None, None, -1, time.time(), []
    for ep in range(epochs):
        model.train()
        for b in _batches(len(xt), gen):
            b = b.to(dev)
            loss = F.binary_cross_entropy_with_logits(model(xt[b]), yt[b].float())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        lv = _logits(model, xv)
        auc = float(roc_auc_score(yv.cpu().numpy(), lv.cpu().numpy()))
        vloss = F.binary_cross_entropy_with_logits(lv, yv.float()).item()
        vacc = ((lv >= 0).long() == yv).float().mean().item()
        log.append({"epoch": ep, "train_loss": loss.item(), "val_auc": auc, "val_bce": vloss, "val_acc": vacc})
        print(f"[{name} s{seed}] ep {ep} loss {loss.item():.4f} val_auc {auc:.4f} val_bce {vloss:.4f} "
              f"val_acc {vacc:.4f}", flush=True)
        if better((auc, vloss), best):
            best, best_state, best_epoch = (auc, vloss), copy.deepcopy(model.state_dict()), ep
        if time.time() - t0 > MAX_MINUTES * 60:
            break
    model.load_state_dict(best_state)
    meta = {"dataset": dataset, "seed": seed, "splits": list(TRAIN_SPLITS), "selection": "max val AUC, ties: min val BCE",
            "best_epoch": best_epoch, "val_auc": best[0], "val_bce": best[1], "epochs_run": len(log), "lr": lr,
            "train_seconds": round(time.time() - t0, 1), "git": git_hash(), "log": log}
    return model.cpu(), meta


@torch.no_grad()
def _val_mse(model, xv):
    model.eval()
    errs = [F.mse_loss(model(xv[i:i + 512])[0], xv[i:i + 512], reduction="sum") for i in range(0, len(xv), 512)]
    return (sum(errs) / xv.numel()).item()


def train_autoencoder(name: str, dataset: str, seed: int, steps: int, lr: float = 3e-4, eval_every: int = 250):
    """Images only: labels are loaded by _data but never used here."""
    dev = device()
    xt, _, xv, _ = _data(dataset, dev)
    model = models.build(name, seed).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_step, step, t0, log = float("inf"), None, -1, 0, time.time(), []
    while step < steps and time.time() - t0 < MAX_MINUTES * 60:
        model.train()
        for b in _batches(len(xt), gen):
            _, loss, _ = model(xt[b.to(dev)])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % eval_every == 0 or step == steps:
                mse = _val_mse(model, xv)
                log.append({"step": step, "train_loss": loss.item(), "val_mse": mse})
                print(f"[{name} s{seed}] step {step} loss {loss.item():.5f} val_mse {mse:.5f}", flush=True)
                if mse < best:
                    best, best_state, best_step = mse, copy.deepcopy(model.state_dict()), step
                model.train()
            if step >= steps:
                break
    model.load_state_dict(best_state)
    meta = {"dataset": dataset, "seed": seed, "splits": list(TRAIN_SPLITS), "selection": "min val MSE",
            "best_step": best_step, "val_mse": best, "steps_run": step, "lr": lr,
            "train_seconds": round(time.time() - t0, 1), "git": git_hash(), "log": log}
    return model.cpu(), meta
