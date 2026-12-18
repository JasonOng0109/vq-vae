"""Gates G1-G4 (docs/prereg.md) for each trained seed. Writes results/gates.json. Runs on CPU."""
import argparse
import ast
import json
import math
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from vqx import models
from vqx.data import image_hashes, load_split
from vqx.train import TRAIN_SPLITS, git_hash

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CODE = ["src/vqx/train.py", "scripts/train_classifier.py", "scripts/train_autoencoder.py"]
G1_AUC, G2_AGREE, G2_AUC_GAP, G3_FRAC, N_CODES = 0.90, 0.90, 0.03, 0.25, 256
NAMES = {"pneumonia": ("f", "vqvae", "ae"), "planted": ("f_syn", "vqvae_syn", "ae_syn")}


@torch.no_grad()
def batched(fn, x, bs=256):
    return torch.cat([fn(x[i:i + bs]) for i in range(0, len(x), bs)])


def perplexity(idx: torch.Tensor, k: int = N_CODES) -> float:
    p = torch.bincount(idx.reshape(-1), minlength=k).double()
    p = p / p.sum()
    return math.exp(-(p[p > 0] * p[p > 0].log()).sum().item())


def fidelity(f, ae, x, y, p_orig, quantize: bool) -> dict:
    def recon(b):
        z = ae.encode(b)
        return ae.decode(ae.quantize(z)[0] if quantize else z)

    x_hat = batched(recon, x)
    p_rec = batched(f.prob, x_hat)
    agree = ((p_orig >= 0.5) == (p_rec >= 0.5)).float().mean().item()
    auc_o, auc_r = roc_auc_score(y, p_orig), roc_auc_score(y, p_rec)
    out = {"agreement": agree, "auc_orig": auc_o, "auc_recon": auc_r, "auc_gap": auc_r - auc_o,
           "recon_mse": torch.mean((x_hat - x) ** 2).item()}
    out["pass"] = bool(agree >= G2_AGREE and abs(auc_r - auc_o) <= G2_AUC_GAP)
    if quantize:
        idx = batched(lambda b: ae.quantize(ae.encode(b))[1], x)
        ppl = perplexity(idx)
        out["g3"] = {"perplexity": ppl, "fraction": ppl / N_CODES, "pass": bool(ppl > G3_FRAC * N_CODES)}
    return out


def static_split_check() -> dict:
    """Count string literals 'test' in training code. Must be 0."""
    hits = {}
    for rel in TRAIN_CODE:
        tree = ast.parse((ROOT / rel).read_text())
        hits[rel] = sum(isinstance(n, ast.Constant) and n.value == "test" for n in ast.walk(tree))
    return {"test_literals": hits, "train_splits_constant": list(TRAIN_SPLITS),
            "pass": all(v == 0 for v in hits.values()) and set(TRAIN_SPLITS) == {"train", "val"}}


def overlap(name: str) -> dict:
    h = {s: set(image_hashes(load_split(name, s)[0])) for s in ("train", "val", "test")}
    out = {"test_train": len(h["test"] & h["train"]), "test_val": len(h["test"] & h["val"]),
           "train_val_info_only": len(h["train"] & h["val"])}
    out["pass"] = out["test_train"] == 0 and out["test_val"] == 0
    return out


def evaluate(dataset: str, seed: int) -> dict:
    fn, vn, an = NAMES[dataset]
    f, vq, ae = (models.load(n, seed) for n in (fn, vn, an))
    x, y = load_split(dataset, "test")
    p = batched(f.prob, x)
    auc = roc_auc_score(y, p)
    metas = {n: models.load_meta(n, seed) for n in (fn, vn, an)}
    return {
        "G1": {"model": fn, "test_auc": auc, "test_acc": ((p >= 0.5).long() == y).float().mean().item(),
               "pass": bool(auc >= G1_AUC)},
        "G2": {vn: fidelity(f, vq, x, y, p, quantize=True), an: fidelity(f, ae, x, y, p, quantize=False)},
        "G3": None,  # filled below from the VQ-VAE entry
        "ckpt_splits": {n: m["splits"] for n, m in metas.items()},
        "ckpt_git": {n: m["git"] for n, m in metas.items()},
        "train_seconds": {n: m["train_seconds"] for n, m in metas.items()},
        "n_test": len(y),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    static, overlaps = static_split_check(), {d: overlap(d) for d in NAMES}
    out = {"git": git_hash(), "thresholds": {"G1_auc": G1_AUC, "G2_agreement": G2_AGREE, "G2_auc_gap": G2_AUC_GAP,
                                             "G3_fraction": G3_FRAC}, "seeds": {}}
    for seed in a.seeds:
        s = {"seed": seed}
        for d in NAMES:
            r = evaluate(d, seed)
            r["G3"] = r["G2"][NAMES[d][1]].pop("g3")
            splits_ok = all(set(v) <= {"train", "val"} for v in r["ckpt_splits"].values())
            r["G4"] = {"hash_overlap": overlaps[d], "static_check": static, "ckpt_splits_ok": splits_ok,
                       "pass": bool(overlaps[d]["pass"] and static["pass"] and splits_ok)}
            s[d] = r
        out["seeds"][str(seed)] = s
    path = ROOT / "results" / "gates.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    for seed, s in out["seeds"].items():
        for d in NAMES:
            r = s[d]
            print(seed, d, {g: r[g]["pass"] if g != "G2" else {k: v["pass"] for k, v in r[g].items()}
                            for g in ("G1", "G2", "G3", "G4")})
