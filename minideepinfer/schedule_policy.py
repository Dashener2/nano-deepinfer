"""Single source of truth for CLI benchmark/engine prefill policy labels."""

POLICY_LABELS = ("fifo", "admit_first", "round_robin", "round_robin_backfill")


def engine_config(label):
    """Map a user-facing label to BatchEngine's policy and backfill switch."""
    if label not in POLICY_LABELS:
        raise ValueError(f"unknown prefill policy: {label}")
    if label == "round_robin_backfill":
        return "round_robin", True
    return label, False
