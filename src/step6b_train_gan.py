"""Step 5D/E: train the IDSGAN-style evasion generator and check it on the surrogate.

Run from the project folder, after step6a_surrogate.py.

Re-implemented from IDSGAN (Lin, Shi, Xue, arXiv:1809.02077). The pieces:

  * Generator G   takes an attack row's modifiable features plus random noise and
                  outputs new modifiable features. Functional features are kept.
  * Discriminator D (a WGAN "critic") learns the surrogate IDS's decision boundary
                  from real benign rows and generated rows that the surrogate labels.
  * Training      G tries to make its outputs look "normal" to D; D tries to track
                  the surrogate. A Wasserstein loss with weight clipping is used, as
                  in the paper, because it trains more stably than a plain GAN.

Everything runs in [0,1] normalized space. Generated modifiable features are clipped
to the benign training range, so the attack's stats are pushed toward benign values.
"""

import csv
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

# The surrogate is queried hundreds of thousands of times in the training loop.
# scikit-learn emits a parallelism UserWarning on each call; left on, it floods the
# log (it filled the disk and killed an earlier run). Silence it here.
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

from step6_config import (
    EVASION_DIR,
    FUNCTIONAL_FEATURES,
    MODIFIABLE_FEATURES,
    N_BENIGN_ATTACKER,
    SEED,
    SPLIT_DIR,
    validate_feature_lists,
)

GENERATOR_PATH = EVASION_DIR / "generator.pt"
META_PATH = EVASION_DIR / "generator_meta.joblib"
LOG_PATH = EVASION_DIR / "training_log.csv"
EVAL_SUMMARY_PATH = EVASION_DIR / "surrogate_evasion_summary.csv"

# WGAN hyper-parameters (close to the original WGAN / IDSGAN settings).
NOISE_DIM = 16
HIDDEN = 128
BATCH = 128
N_CRITIC = 5
GEN_STEPS_PER_EPOCH = 300
EPOCHS = 120
LR = 5e-5
WEIGHT_CLIP = 0.01
EVASION_SAMPLE = 5_000  # attack rows used to measure evasion each epoch


class Generator(nn.Module):
    """Modifiable features + noise -> new modifiable features in [0,1]."""

    def __init__(self, n_modifiable: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modifiable + NOISE_DIM, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, n_modifiable), nn.Sigmoid(),  # sigmoid keeps output in [0,1]
        )

    def forward(self, modifiable: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([modifiable, noise], dim=1))


class Critic(nn.Module):
    """Full normalized feature vector -> one score. High = looks normal."""

    def __init__(self, n_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, 1),  # linear output: a WGAN critic, not a probability
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(1)


def minmax(reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (min, span) for scaling to [0,1]; span never zero."""
    lo = reference.min(axis=0)
    span = reference.max(axis=0) - lo
    span[span == 0] = 1.0
    return lo, span


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    columns = validate_feature_lists()
    mod_idx = np.array([columns.index(c) for c in MODIFIABLE_FEATURES])
    fun_idx = np.array([columns.index(c) for c in FUNCTIONAL_FEATURES])
    n_mod = len(mod_idx)

    # Attacker data, same sample as the surrogate.
    benign = pd.read_parquet(SPLIT_DIR / "benign_train.parquet", columns=columns)
    benign = benign.sample(n=N_BENIGN_ATTACKER, random_state=SEED).to_numpy("float32")
    attack = pd.read_parquet(SPLIT_DIR / "timing_train_attack.parquet", columns=columns).to_numpy("float32")
    print(f"Attacker data: {len(benign):,} benign, {len(attack):,} attack", flush=True)

    # Scale all 77 features to [0,1] using the attacker's combined data.
    full_lo, full_span = minmax(np.vstack([benign, attack]))
    benign_norm = (benign - full_lo) / full_span
    attack_norm = (attack - full_lo) / full_span

    # Benign range for the modifiable features, in normalized space: the clip bounds.
    benign_mod_lo = benign_norm[:, mod_idx].min(axis=0)
    benign_mod_hi = benign_norm[:, mod_idx].max(axis=0)
    clip_lo = torch.tensor(benign_mod_lo, dtype=torch.float32)
    clip_hi = torch.tensor(benign_mod_hi, dtype=torch.float32)

    surrogate = joblib.load(EVASION_DIR / "surrogate_rf.joblib")
    surrogate.n_jobs = 1  # single-threaded: faster on tiny batches and no parallel warning

    attack_t = torch.tensor(attack_norm)
    benign_t = torch.tensor(benign_norm)

    generator = Generator(n_mod)
    critic = Critic(len(columns))
    opt_g = torch.optim.RMSprop(generator.parameters(), lr=LR)
    opt_d = torch.optim.RMSprop(critic.parameters(), lr=LR)

    def make_adversarial(attack_batch: torch.Tensor) -> torch.Tensor:
        """Replace modifiable dims with generated, clipped values; keep functional."""
        noise = torch.rand(len(attack_batch), NOISE_DIM)
        generated = generator(attack_batch[:, mod_idx], noise)
        generated = torch.clamp(generated, clip_lo, clip_hi)
        adv = attack_batch.clone()
        adv[:, mod_idx] = generated
        return adv

    def surrogate_attack_prob(norm_rows: torch.Tensor) -> np.ndarray:
        """Surrogate P(attack) on normalized rows, after denormalizing to raw space."""
        raw = norm_rows.detach().numpy() * full_span + full_lo
        return surrogate.predict_proba(raw)[:, 1]

    eval_idx = rng.choice(len(attack_norm), size=min(EVASION_SAMPLE, len(attack_norm)), replace=False)
    eval_attack = attack_t[eval_idx]
    original_detect = (surrogate_attack_prob(eval_attack) >= 0.5).mean()
    print(f"Surrogate detection on ORIGINAL attacks (eval sample): {original_detect:.4f}", flush=True)

    log_rows = []
    diverged = False
    # WGAN with weight clipping oscillates, so keep the generator from the epoch with
    # the highest evasion against the surrogate rather than just the last epoch. An
    # attacker can measure this on its own surrogate, so selecting the best is fair.
    best_evasion, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, EPOCHS + 1):
        for _ in range(GEN_STEPS_PER_EPOCH):
            # --- train the critic n_critic times ---
            for _ in range(N_CRITIC):
                a_batch = attack_t[torch.randint(len(attack_t), (BATCH,))]
                b_batch = benign_t[torch.randint(len(benign_t), (BATCH,))]
                with torch.no_grad():
                    adv = make_adversarial(a_batch)
                # The surrogate (black box) labels the mixed pool; D imitates it.
                pool = torch.cat([b_batch, adv], dim=0)
                is_attack = surrogate_attack_prob(pool) >= 0.5
                if is_attack.all() or (~is_attack).all():
                    continue  # need both sides to form the Wasserstein distance
                scores = critic(pool)
                # High score = normal. Loss pushes normal up, attack down.
                loss_d = scores[is_attack].mean() - scores[~is_attack].mean()
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
                for p in critic.parameters():
                    p.data.clamp_(-WEIGHT_CLIP, WEIGHT_CLIP)

            # --- train the generator once ---
            a_batch = attack_t[torch.randint(len(attack_t), (BATCH,))]
            adv = make_adversarial(a_batch)
            loss_g = -critic(adv).mean()  # make adversarial rows score as normal
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

        with torch.no_grad():
            adv_eval = make_adversarial(eval_attack)
            evasion = (surrogate_attack_prob(adv_eval) < 0.5).mean()
        d_val, g_val = float(loss_d.item()), float(loss_g.item())
        log_rows.append({"epoch": epoch, "critic_loss": d_val, "generator_loss": g_val, "evasion_rate": evasion})
        if evasion > best_evasion:
            best_evasion, best_epoch = evasion, epoch
            best_state = {k: v.detach().clone() for k, v in generator.state_dict().items()}
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  critic_loss {d_val:+.4f}  gen_loss {g_val:+.4f}  "
                  f"evasion {evasion:.4f}", flush=True)
        if not (np.isfinite(d_val) and np.isfinite(g_val)):
            print(f"\nSTOP: training diverged (non-finite loss) at epoch {epoch}.", flush=True)
            diverged = True
            break

    with open(LOG_PATH, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "critic_loss", "generator_loss", "evasion_rate"])
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\nSaved {LOG_PATH}", flush=True)

    if diverged:
        raise SystemExit("GAN training was unstable; not saving a generator. Review the log before continuing.")

    generator.load_state_dict(best_state)
    final_epochs = log_rows[-1]["epoch"]
    print(f"\nEvasion oscillated over {final_epochs} epochs (min {min(r['evasion_rate'] for r in log_rows):.3f}, "
          f"max {best_evasion:.3f}). Using the best generator, from epoch {best_epoch}.", flush=True)

    # --- Part E: surrogate detection, original vs generated, full attacker attack set ---
    with torch.no_grad():
        detection_orig, detection_gen, n = [], [], len(attack_t)
        for start in range(0, n, 4096):
            block = attack_t[start:start + 4096]
            detection_orig.append(surrogate_attack_prob(block) >= 0.5)
            detection_gen.append(surrogate_attack_prob(make_adversarial(block)) >= 0.5)
    orig_rate = np.concatenate(detection_orig).mean()
    gen_rate = np.concatenate(detection_gen).mean()
    print("\n=== Part E: surrogate (black box) on its own attack rows ===")
    print(f"detection on original attacks : {orig_rate:.4f}")
    print(f"detection on generated attacks: {gen_rate:.4f}")
    print(f"evasion rate (1 - generated)  : {1 - gen_rate:.4f}")

    torch.save(generator.state_dict(), GENERATOR_PATH)
    joblib.dump(
        {
            "columns": columns,
            "mod_idx": mod_idx,
            "fun_idx": fun_idx,
            "full_lo": full_lo,
            "full_span": full_span,
            "benign_mod_lo": benign_mod_lo,
            "benign_mod_hi": benign_mod_hi,
            "noise_dim": NOISE_DIM,
            "hidden": HIDDEN,
            "seed": SEED,
        },
        META_PATH,
    )
    pd.DataFrame(
        [{"surrogate_detection_original": orig_rate, "surrogate_detection_generated": gen_rate,
          "evasion_rate": 1 - gen_rate}]
    ).to_csv(EVAL_SUMMARY_PATH, index=False)
    print(f"Saved {GENERATOR_PATH}, {META_PATH}, {EVAL_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
