"""Step 7B (Level 1): train a KitNET-aware evasion generator.

Run from the project folder.

The attacker knows an anomaly detector is probably deployed, so it trains its OWN
autoencoder on its own benign data and makes the generator pursue two goals at once:
  1. fool the RF surrogate (WGAN critic, as in the earlier step), and
  2. keep the attacker-autoencoder reconstruction error below the attacker's own
     1%-FPR threshold (a penalty term).
The penalty weight lambda is chosen using ONLY the attacker's own surrogates (RF
evasion rate x autoencoder-pass rate). The real KitNET/timing/fusion models and all
test rows are never used here.
"""

import csv
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from step6_config import FUNCTIONAL_FEATURES, MODIFIABLE_FEATURES, SPLIT_DIR, validate_feature_lists
from step6b_train_gan import Critic, Generator, minmax
from step8_adaptive_config import ADAPTIVE_DIR, N_BENIGN, SEED, SURROGATE_PATH

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

GENERATOR_PATH = ADAPTIVE_DIR / "level1_generator.pt"
AE_PATH = ADAPTIVE_DIR / "attacker_autoencoder.pt"
META_PATH = ADAPTIVE_DIR / "level1_meta.joblib"
LOG_PATH = ADAPTIVE_DIR / "level1_training_log.csv"
LAMBDA_PATH = ADAPTIVE_DIR / "level1_lambda_selection.csv"

NOISE_DIM = 16
BATCH = 128
N_CRITIC = 5
GEN_STEPS = 200
LR = 5e-5
WEIGHT_CLIP = 0.01
EVASION_SAMPLE = 5_000
AE_EPOCHS = 25
LAMBDA_GRID = [0.0, 3.0, 10.0]
SWEEP_EPOCHS = 30
FINAL_EPOCHS = 100


class AutoEncoder(nn.Module):
    """Small benign autoencoder; reconstruction error flags anomalies."""

    def __init__(self, n: int):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(n, 32), nn.ReLU(), nn.Linear(32, 8), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, n), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(x))

    def row_error(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.forward(x)) ** 2).mean(dim=1)


def load_data(columns: list[str]) -> dict:
    rng = np.random.default_rng(SEED)
    benign_all = pd.read_parquet(SPLIT_DIR / "benign_train.parquet", columns=columns)
    # Surrogate RF used sample(100k, seed 42). Draw the attacker AE/GAN benign from a
    # DISJOINT pool so the two attacker surrogates don't share rows.
    surrogate_idx = benign_all.sample(n=N_BENIGN, random_state=SEED).index
    pool = benign_all.drop(index=surrogate_idx)
    benign = pool.sample(n=N_BENIGN, random_state=SEED).to_numpy("float32")
    attack = pd.read_parquet(SPLIT_DIR / "timing_train_attack.parquet", columns=columns).to_numpy("float32")

    full_lo, full_span = minmax(np.vstack([benign, attack]))
    benign_norm = ((benign - full_lo) / full_span).astype("float32")
    attack_norm = ((attack - full_lo) / full_span).astype("float32")
    holdout_n = N_BENIGN // 5
    perm = rng.permutation(len(benign_norm))
    return {
        "benign_train": benign_norm[perm[holdout_n:]],
        "benign_holdout": benign_norm[perm[:holdout_n]],
        "attack": attack_norm,
        "full_lo": full_lo, "full_span": full_span,
    }


def train_autoencoder(benign_train: np.ndarray, benign_holdout: np.ndarray) -> tuple[AutoEncoder, float]:
    torch.manual_seed(SEED)
    ae = AutoEncoder(benign_train.shape[1])
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    data = torch.tensor(benign_train)
    for epoch in range(AE_EPOCHS):
        perm = torch.randperm(len(data))
        for start in range(0, len(data), 256):
            batch = data[perm[start:start + 256]]
            loss = ae.row_error(batch).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        err = ae.row_error(torch.tensor(benign_holdout)).numpy()
    threshold = float(np.quantile(err, 0.99))  # attacker's own 1%-FPR threshold
    print(f"Autoencoder trained. 1%-FPR threshold on held-out benign: {threshold:.5f}", flush=True)
    return ae, threshold


def train_generator(data: dict, ae: AutoEncoder, threshold: float, lam: float, epochs: int,
                    columns: list[str], mod_idx: np.ndarray, log_rows: list | None = None) -> dict:
    torch.manual_seed(SEED); np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    surrogate = joblib.load(SURROGATE_PATH); surrogate.n_jobs = 1
    full_lo, full_span = data["full_lo"], data["full_span"]
    attack_t, benign_t = torch.tensor(data["attack"]), torch.tensor(data["benign_train"])

    benign_mod_lo = data["benign_train"][:, mod_idx].min(axis=0)
    benign_mod_hi = data["benign_train"][:, mod_idx].max(axis=0)
    clip_lo, clip_hi = torch.tensor(benign_mod_lo), torch.tensor(benign_mod_hi)

    generator, critic = Generator(len(mod_idx)), Critic(len(columns))
    opt_g = torch.optim.RMSprop(generator.parameters(), lr=LR)
    opt_d = torch.optim.RMSprop(critic.parameters(), lr=LR)

    def make_adv(batch: torch.Tensor) -> torch.Tensor:
        noise = torch.rand(len(batch), NOISE_DIM)
        gen = torch.clamp(generator(batch[:, mod_idx], noise), clip_lo, clip_hi)
        adv = batch.clone(); adv[:, mod_idx] = gen
        return adv

    def surrogate_attack_prob(norm: torch.Tensor) -> np.ndarray:
        raw = norm.detach().numpy() * full_span + full_lo
        return surrogate.predict_proba(raw)[:, 1]

    eval_idx = rng.choice(len(attack_t), size=min(EVASION_SAMPLE, len(attack_t)), replace=False)
    eval_attack = attack_t[eval_idx]

    best = {"combined": -1.0, "epoch": 0, "state": None}
    for epoch in range(1, epochs + 1):
        for _ in range(GEN_STEPS):
            for _ in range(N_CRITIC):
                a = attack_t[torch.randint(len(attack_t), (BATCH,))]
                b = benign_t[torch.randint(len(benign_t), (BATCH,))]
                with torch.no_grad():
                    adv = make_adv(a)
                pool = torch.cat([b, adv], dim=0)
                is_attack = surrogate_attack_prob(pool) >= 0.5
                if is_attack.all() or (~is_attack).all():
                    continue
                scores = critic(pool)
                loss_d = scores[is_attack].mean() - scores[~is_attack].mean()
                opt_d.zero_grad(); loss_d.backward(); opt_d.step()
                for p in critic.parameters():
                    p.data.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)
            a = attack_t[torch.randint(len(attack_t), (BATCH,))]
            adv = make_adv(a)
            # Goal 1: look normal to the critic (fool surrogate). Goal 2: keep the
            # attacker autoencoder's reconstruction error under its own threshold.
            penalty = torch.relu(ae.row_error(adv) - threshold).mean()
            loss_g = -critic(adv).mean() + lam * penalty
            opt_g.zero_grad(); loss_g.backward(); opt_g.step()

        with torch.no_grad():
            adv_eval = make_adv(eval_attack)
            evasion = float((surrogate_attack_prob(adv_eval) < 0.5).mean())
            ae_pass = float((ae.row_error(adv_eval) < threshold).float().mean().item())
        # Sum of the two attacker goals (each in [0,1]). A sum stays informative even
        # when one goal can't be met; a product would collapse to 0 and make the
        # lambda choice arbitrary. Both components are logged separately below.
        combined = evasion + ae_pass
        if not np.isfinite(loss_g.item()):
            raise SystemExit(f"Level 1 GAN diverged at epoch {epoch} (lambda={lam}).")
        if combined > best["combined"]:
            best = {"combined": combined, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in generator.state_dict().items()}}
        if log_rows is not None:
            log_rows.append({"epoch": epoch, "critic_loss": float(loss_d.item()),
                             "gen_loss": float(loss_g.item()), "surrogate_evasion": evasion,
                             "ae_pass_rate": ae_pass, "combined": combined})
        if epoch % 10 == 0 or epoch == 1:
            print(f"  lam={lam} epoch {epoch:3d} evasion {evasion:.3f} ae_pass {ae_pass:.3f} "
                  f"combined {combined:.3f}", flush=True)

    generator.load_state_dict(best["state"])
    return {"generator": generator, "best": best, "clip_lo": benign_mod_lo, "clip_hi": benign_mod_hi}


def main() -> None:
    ADAPTIVE_DIR.mkdir(parents=True, exist_ok=True)
    columns = validate_feature_lists()
    mod_idx = np.array([columns.index(c) for c in MODIFIABLE_FEATURES])
    fun_idx = np.array([columns.index(c) for c in FUNCTIONAL_FEATURES])

    data = load_data(columns)
    ae, threshold = train_autoencoder(data["benign_train"], data["benign_holdout"])

    print("\n=== Lambda selection (attacker surrogates only) ===", flush=True)
    sweep = []
    for lam in LAMBDA_GRID:
        result = train_generator(data, ae, threshold, lam, SWEEP_EPOCHS, columns, mod_idx)
        sweep.append({"lambda": lam, "best_epoch": result["best"]["epoch"],
                      "best_combined": result["best"]["combined"]})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(LAMBDA_PATH, index=False)
    print(sweep_df.round(4).to_string(index=False))
    chosen = float(sweep_df.loc[sweep_df["best_combined"].idxmax(), "lambda"])
    print(f"Chosen lambda = {chosen}", flush=True)

    print(f"\n=== Final Level 1 generator (lambda={chosen}, {FINAL_EPOCHS} epochs) ===", flush=True)
    log_rows: list = []
    result = train_generator(data, ae, threshold, chosen, FINAL_EPOCHS, columns, mod_idx, log_rows)
    print(f"Best epoch {result['best']['epoch']}, combined {result['best']['combined']:.4f}", flush=True)

    with open(LOG_PATH, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "critic_loss", "gen_loss", "surrogate_evasion",
                                           "ae_pass_rate", "combined"])
        w.writeheader(); w.writerows(log_rows)

    torch.save(result["generator"].state_dict(), GENERATOR_PATH)
    torch.save(ae.state_dict(), AE_PATH)
    joblib.dump({"columns": columns, "mod_idx": mod_idx, "fun_idx": fun_idx,
                 "full_lo": data["full_lo"], "full_span": data["full_span"],
                 "benign_mod_lo": result["clip_lo"], "benign_mod_hi": result["clip_hi"],
                 "noise_dim": NOISE_DIM, "ae_threshold": threshold, "lambda": chosen, "seed": SEED},
                META_PATH)
    print(f"Saved {GENERATOR_PATH}, {AE_PATH}, {META_PATH}, {LOG_PATH}", flush=True)


if __name__ == "__main__":
    main()
