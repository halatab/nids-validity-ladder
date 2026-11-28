"""Shared configuration for the idealized evasion study (the user's "Step 5").

This reproduces the restricted-modification idea of IDSGAN (Lin, Shi, Xue,
arXiv:1809.02077) on CICIDS2017 flow features. The key choice an attacker makes is
which features may be altered. IDSGAN splits features into:

  * FUNCTIONAL   features that define what the attack actually does. Changing them
                 would break the attack, so they are held fixed.
  * MODIFIABLE   non-functional features the attacker can reshape (by padding,
                 delaying or batching packets) without changing the attack's effect.

Only MODIFIABLE features are perturbed. Everything here is offline feature-vector
work on a benchmark dataset, used to stress-test our own detectors.
"""

from pathlib import Path

SPLIT_DIR = Path("splits")
RESULTS_DIR = Path("results")
EVASION_DIR = RESULTS_DIR / "evasion"

SEED = 42
N_BENIGN_ATTACKER = 100_000  # benign rows the attacker samples for its own data

# --- Features the attacker is allowed to change (non-functional) -------------
# Timing: an attacker controls when packets are sent, so inter-arrival and
# active/idle statistics and flow duration are freely reshapable.
TIMING_FEATURES = [
    "Flow Duration",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]
# Rates are a direct consequence of timing, so they move with it.
RATE_FEATURES = ["Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s"]
# Packet-length statistics: an attacker can pad payloads to reshape the size
# distribution. This is a softer assumption than timing (padding costs bandwidth
# and some attacks constrain payloads), so it is called out separately.
PACKET_SIZE_FEATURES = [
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean", "Bwd Packet Length Std",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "Average Packet Size", "Avg Fwd Segment Size", "Avg Bwd Segment Size",
]
MODIFIABLE_FEATURES = TIMING_FEATURES + RATE_FEATURES + PACKET_SIZE_FEATURES

# --- Features the attacker must keep unchanged (functional) -------------------
# Packet and byte counts, destination port, TCP flags, header lengths, bulk and
# subflow counts, and window sizes define the attack's behaviour (e.g. a port scan
# must still send its SYNs to the target port; a brute-force must still send its
# login attempts). Changing these would change or break the attack.
FUNCTIONAL_FEATURES = [
    "Destination Port",
    "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags",
    "Fwd Header Length", "Bwd Header Length",
    "FIN Flag Count", "SYN Flag Count", "RST Flag Count", "PSH Flag Count",
    "ACK Flag Count", "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
]


def feature_order() -> list[str]:
    """The 77 feature columns in the exact order the parquet files store them."""
    import pyarrow.parquet as pq

    return pq.ParquetFile(SPLIT_DIR / "benign_train.parquet").schema_arrow.names


def validate_feature_lists() -> list[str]:
    """Fail loudly if the two lists are not a clean partition of the real columns."""
    columns = feature_order()
    modifiable, functional = set(MODIFIABLE_FEATURES), set(FUNCTIONAL_FEATURES)
    overlap = modifiable & functional
    missing = (modifiable | functional) - set(columns)
    uncovered = set(columns) - (modifiable | functional)
    if overlap or missing or uncovered:
        raise ValueError(f"overlap={overlap}, not-in-data={missing}, uncovered={uncovered}")
    return columns
