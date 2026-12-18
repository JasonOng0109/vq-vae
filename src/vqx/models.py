"""Classifier f, VQ-VAE (E, Q, D) and the baseline AE."""
import torch
import torch.nn.functional as F
from torch import nn

from vqx.data import artifacts

LATENT_DIM = 64
N_CODES = 256
BETA = 0.25  # commitment weight (van den Oord et al. 2017)


class Classifier(nn.Module):
    """Small CNN. forward -> logit (N,), prob -> sigmoid."""

    def __init__(self):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

        self.net = nn.Sequential(
            *block(1, 32), nn.MaxPool2d(2),
            *block(32, 64), nn.MaxPool2d(2),
            *block(64, 128), nn.MaxPool2d(2),
            *block(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)

    def prob(self, x):
        return torch.sigmoid(self(x))


class ResBlock(nn.Module):
    def __init__(self, c, h=32):
        super().__init__()
        self.net = nn.Sequential(nn.ReLU(), nn.Conv2d(c, h, 3, padding=1), nn.ReLU(), nn.Conv2d(h, c, 1))

    def forward(self, x):
        return x + self.net(x)


class Encoder(nn.Module):
    """(N,1,64,64) -> (N,64,16,16)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 1, 1), ResBlock(64), ResBlock(64), nn.ReLU(),
            nn.Conv2d(64, LATENT_DIM, 1),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    """(N,64,16,16) -> (N,1,64,64) in [0,1]."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(LATENT_DIM, 64, 3, 1, 1), ResBlock(64), ResBlock(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid(),
        )

    def forward(self, z):
        return self.net(z)


class VectorQuantizerEMA(nn.Module):
    """Codebook with EMA updates and dead-code restart (Jukebox-style)."""

    def __init__(self, k=N_CODES, d=LATENT_DIM, decay=0.99, eps=1e-5, restart_below=1.0):
        super().__init__()
        self.k, self.d, self.decay, self.eps, self.restart_below = k, d, decay, eps, restart_below
        self.register_buffer("embedding", torch.randn(k, d))
        self.register_buffer("cluster_size", torch.ones(k))
        self.register_buffer("embed_avg", self.embedding.clone())
        self.register_buffer("initted", torch.tensor(False))

    def forward(self, z_e):
        """z_e (N,D,H,W) -> z_q (N,D,H,W), exact codebook rows; idx (N,H,W)."""
        n, d, h, w = z_e.shape
        flat = z_e.permute(0, 2, 3, 1).reshape(-1, d)
        e = self.embedding
        dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ e.t() + e.pow(2).sum(1)
        idx = dist.argmin(1)
        z_q = e[idx].reshape(n, h, w, d).permute(0, 3, 1, 2).contiguous()
        return z_q, idx.reshape(n, h, w)

    @torch.no_grad()
    def update(self, z_e, idx):
        flat = z_e.detach().permute(0, 2, 3, 1).reshape(-1, self.d)
        if not self.initted:
            sel = flat[torch.randint(len(flat), (self.k,), device=flat.device)]
            self.embedding.copy_(sel)
            self.embed_avg.copy_(sel)
            self.initted.fill_(True)
            return
        onehot = F.one_hot(idx.reshape(-1), self.k).type(flat.dtype)
        self.cluster_size.mul_(self.decay).add_(onehot.sum(0), alpha=1 - self.decay)
        self.embed_avg.mul_(self.decay).add_(onehot.t() @ flat, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        cs = (self.cluster_size + self.eps) / (n + self.k * self.eps) * n
        self.embedding.copy_(self.embed_avg / cs.unsqueeze(1))
        dead = self.cluster_size < self.restart_below
        if dead.any():
            sel = flat[torch.randint(len(flat), (int(dead.sum()),), device=flat.device)]
            self.embedding[dead] = sel
            self.embed_avg[dead] = sel
            self.cluster_size[dead] = 1.0


class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.vq, self.decoder = Encoder(), VectorQuantizerEMA(), Decoder()

    @property
    def codebook(self):
        return self.vq.embedding

    def encode(self, x):
        return self.encoder(x)

    def quantize(self, z_e):
        return self.vq(z_e)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        """Returns (x_hat, loss, idx). Train mode: EMA update and straight-through."""
        z_e = self.encode(x)
        z_q, idx = self.quantize(z_e)
        if not self.training:
            x_hat = self.decode(z_q)
            return x_hat, F.mse_loss(x_hat, x), idx
        self.vq.update(z_e, idx)
        commit = BETA * F.mse_loss(z_e, z_q.detach())
        x_hat = self.decode(z_e + (z_q - z_e).detach())
        return x_hat, F.mse_loss(x_hat, x) + commit, idx


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        x_hat = self.decode(self.encode(x))
        return x_hat, F.mse_loss(x_hat, x), None


CLASSES = {"f": Classifier, "f_syn": Classifier, "vqvae": VQVAE, "vqvae_syn": VQVAE, "ae": AE, "ae_syn": AE}


def build(name: str, seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return CLASSES[name]()


def ckpt_path(name: str, seed: int):
    return artifacts() / "ckpt" / f"{name}_seed{seed}.pt"


def save(model: nn.Module, name: str, seed: int, meta: dict) -> None:
    p = ckpt_path(name, seed)
    p.parent.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": sd, "meta": meta}, p)


def load_meta(name: str, seed: int = 0) -> dict:
    return torch.load(ckpt_path(name, seed), map_location="cpu", weights_only=True)["meta"]


def load(name: str, seed: int = 0) -> nn.Module:
    """Frozen eval-mode model from $VQX_ARTIFACTS/ckpt/<name>_seed<k>.pt (on CPU)."""
    m = build(name, seed)
    m.load_state_dict(torch.load(ckpt_path(name, seed), map_location="cpu", weights_only=True)["state_dict"])
    m.eval().requires_grad_(False)
    return m
