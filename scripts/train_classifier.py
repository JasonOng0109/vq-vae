"""Train f (pneumonia) or f_syn (planted). Usage: train_classifier.py --data pneumonia --seed 0"""
import argparse

from vqx import models
from vqx.train import train_classifier

NAMES = {"pneumonia": "f", "planted": "f_syn"}
EPOCHS = {"pneumonia": 30, "planted": 50}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(NAMES), required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    name = NAMES[a.data]
    model, meta = train_classifier(name, a.data, a.seed, EPOCHS[a.data])
    models.save(model, name, a.seed, meta)
    print(f"saved {name} seed {a.seed}: val_auc {meta['val_auc']:.4f} epoch {meta['best_epoch']} "
          f"in {meta['train_seconds']} s")
