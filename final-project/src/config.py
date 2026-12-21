"""Central configuration for the simulated product-launch bot detection pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

DEFAULT_SEED: int = 42
INDEPENDENT_HOLDOUT_SEED: int = 2027
MULTI_SEEDS: Tuple[int, ...] = (42, 101, 202, 303, 404)
FPR_BUDGETS: Tuple[float, ...] = (0.02, 0.05)

META_COLUMNS: List[str] = [
    "session_id",
    "drop_id",
    "split",
    "population",
    "sub_population",
    "label",
    "ip_cluster_id",
    "account_id",
]

FEATURE_COLUMNS: List[str] = [
    "requests_per_min",
    "mean_inter_req_sec",
    "inter_req_cv",
    "page_seq_entropy",
    "unique_pages_ratio",
    "direct_checkout_ratio",
    "checkout_fill_sec",
    "accounts_per_ip",
    "failed_logins",
    "session_duration_sec",
    "header_anomaly_score",
]

FEATURE_SPOOFABILITY: Dict[str, str] = {
    "requests_per_min": "easy",
    "mean_inter_req_sec": "easy",
    "inter_req_cv": "easy_medium",
    "page_seq_entropy": "easy",
    "unique_pages_ratio": "easy",
    "direct_checkout_ratio": "easy_medium",
    "checkout_fill_sec": "medium",
    "accounts_per_ip": "hard_costly",
    "failed_logins": "medium_hard",
    "session_duration_sec": "medium",
    "header_anomaly_score": "medium",
}

GOVERNED_DECISIONS: Tuple[str, ...] = (
    "approve",
    "reject",
    "escalate",
    "request_more_evidence",
    "defer",
)


@dataclass(frozen=True)
class SplitSpec:
    """Scenario-level specification for a disjoint dataset split."""

    name: str
    drop_ids: Tuple[str, ...]
    sessions_per_drop: int
    sub_population_weights: Dict[str, float]
    is_ood: bool = False


DEFAULT_SPLIT_SPECS: Tuple[SplitSpec, ...] = (
    SplitSpec(
        name="train",
        drop_ids=("drop_01", "drop_02", "drop_03", "drop_04"),
        sessions_per_drop=800,
        sub_population_weights={
            "casual_buyer": 0.48,
            "anxious_refresher": 0.12,
            "shared_nat_mobile": 0.10,
            "naive_scalper": 0.18,
            "stealth_scalper": 0.12,
        },
        is_ood=False,
    ),
    SplitSpec(
        name="calibration",
        drop_ids=("drop_05", "drop_06"),
        sessions_per_drop=600,
        sub_population_weights={
            "casual_buyer": 0.48,
            "anxious_refresher": 0.12,
            "shared_nat_mobile": 0.10,
            "naive_scalper": 0.18,
            "stealth_scalper": 0.12,
        },
        is_ood=False,
    ),
    SplitSpec(
        name="test_in_dist",
        drop_ids=("drop_07", "drop_08"),
        sessions_per_drop=800,
        sub_population_weights={
            "casual_buyer": 0.48,
            "anxious_refresher": 0.12,
            "shared_nat_mobile": 0.10,
            "naive_scalper": 0.18,
            "stealth_scalper": 0.12,
        },
        is_ood=False,
    ),
    SplitSpec(
        name="test_ood_drop",
        drop_ids=("drop_09", "drop_10"),
        sessions_per_drop=800,
        sub_population_weights={
            "casual_buyer": 0.30,
            "anxious_refresher": 0.22,
            "shared_nat_mobile": 0.15,
            "naive_scalper": 0.09,
            "stealth_scalper_ood": 0.24,
        },
        is_ood=True,
    ),
)

# Brand-new locked-box independent holdout test splits created AFTER M3/M4 tuning (M5)
INDEPENDENT_HOLDOUT_SPLIT_SPECS: Tuple[SplitSpec, ...] = (
    SplitSpec(
        name="test_holdout_id",
        drop_ids=("drop_11", "drop_12"),
        sessions_per_drop=800,
        sub_population_weights={
            "casual_buyer": 0.48,
            "anxious_refresher": 0.12,
            "shared_nat_mobile": 0.10,
            "naive_scalper": 0.18,
            "stealth_scalper": 0.12,
        },
        is_ood=False,
    ),
    SplitSpec(
        name="test_holdout_ood",
        drop_ids=("drop_13", "drop_14"),
        sessions_per_drop=800,
        sub_population_weights={
            "casual_buyer": 0.28,
            "anxious_refresher": 0.24,
            "shared_nat_mobile": 0.16,
            "naive_scalper": 0.08,
            "stealth_scalper_ood": 0.24,
        },
        is_ood=True,
    ),
)
