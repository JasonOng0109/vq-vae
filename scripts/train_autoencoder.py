"""Train vqvae/ae on pneumonia or planted images. Usage: train_autoencoder.py --kind vqvae --data pneumonia"""
import argparse

from vqx import models
from vqx.train import train_autoencoder

STEPS = 6000

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["vqvae", "ae"], required=True)
    ap.add_argument("--data", choices=["pneumonia", "planted"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=STEPS)
    a = ap.parse_args()
    name = a.kind + ("_syn" if a.data == "planted" else "")
    model, meta = train_autoencoder(name, a.data, a.seed, a.steps)
    models.save(model, name, a.seed, meta)
    print(f"saved {name} seed {a.seed}: val_mse {meta['val_mse']:.5f} step {meta['best_step']} "
          f"in {meta['train_seconds']} s")
