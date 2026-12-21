"""Reproducible, isolated synthetic data generator for product-launch queue sessions.

Generates disjoint scenario-level splits (train, calibration, test_in_dist, test_ood_drop)
with three populations:
  - human (casual_buyer, anxious_refresher, shared_nat_mobile)
  - simple_bot (naive_scalper)
  - evasive_bot (stealth_scalper in ID; stealth_scalper_ood in unseen OOD scenarios)

Safety invariant: Strictly local synthetic simulation; no network calls or real user data.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import (
    DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_SPLIT_SPECS,
    FEATURE_COLUMNS,
    INDEPENDENT_HOLDOUT_SEED,
    INDEPENDENT_HOLDOUT_SPLIT_SPECS,
    META_COLUMNS,
    SplitSpec,
)

SUBPOP_TO_POP_LABEL: Dict[str, Tuple[str, int]] = {
    "casual_buyer": ("human", 0),
    "anxious_refresher": ("human", 0),
    "shared_nat_mobile": ("human", 0),
    "naive_scalper": ("simple_bot", 1),
    "stealth_scalper": ("evasive_bot", 1),
    "stealth_scalper_ood": ("evasive_bot", 1),
}


def _sample_subpopulation(
    rng: np.random.Generator,
    sub_pop: str,
    n: int,
    drop_rate_shift: float,
    drop_delay_shift: float,
) -> Dict[str, np.ndarray]:
    """Sample realistic, deliberately overlapping behavioral features for a sub-population."""
    if n <= 0:
        return {col: np.array([], dtype=float) for col in FEATURE_COLUMNS}

    if sub_pop == "casual_buyer":
        req_pm = np.clip(rng.normal(10.0 * drop_rate_shift, 3.5, n), 2.0, 32.0)
        inter_cv = np.clip(rng.normal(0.75, 0.22, n), 0.20, 1.80)
        entropy = np.clip(rng.normal(2.05, 0.32, n), 0.60, 2.80)
        uniq_ratio = np.clip(rng.beta(6.0, 2.5, n), 0.15, 1.0)
        direct_ratio = np.clip(rng.beta(2.2, 6.5, n), 0.02, 0.95)
        checkout_sec = np.clip(rng.lognormal(3.10 + drop_delay_shift, 0.40, n), 6.0, 95.0)
        accts_ip = np.clip(1 + rng.poisson(0.35, n), 1, 5).astype(float)
        failed_logins = np.clip(rng.poisson(0.25, n), 0, 4).astype(float)
        duration_sec = np.clip(rng.lognormal(5.00, 0.45, n), 25.0, 600.0)
        header_anom = np.clip(rng.beta(1.3, 12.0, n), 0.0, 1.0)

    elif sub_pop == "anxious_refresher":
        # Legitimate fan rapidly refreshing right before/at launch (FP trap #1)
        req_pm = np.clip(rng.normal(28.0 * drop_rate_shift, 8.0, n), 10.0, 68.0)
        inter_cv = np.clip(rng.normal(0.45, 0.16, n), 0.14, 1.15)
        entropy = np.clip(rng.normal(1.15, 0.35, n), 0.20, 2.25)
        uniq_ratio = np.clip(rng.beta(3.0, 5.5, n), 0.10, 0.95)
        direct_ratio = np.clip(rng.beta(4.5, 4.0, n), 0.05, 0.98)
        checkout_sec = np.clip(rng.lognormal(2.45 + drop_delay_shift, 0.38, n), 4.5, 65.0)
        accts_ip = np.clip(1 + rng.poisson(0.70, n), 1, 6).astype(float)
        failed_logins = np.clip(rng.poisson(0.55, n), 0, 5).astype(float)
        duration_sec = np.clip(rng.lognormal(4.60, 0.45, n), 20.0, 480.0)
        header_anom = np.clip(rng.beta(1.8, 9.0, n), 0.0, 1.0)

    elif sub_pop == "shared_nat_mobile":
        # Legitimate buyer behind university/office Wi-Fi or carrier-grade NAT (FP trap #2)
        req_pm = np.clip(rng.normal(14.0 * drop_rate_shift, 5.0, n), 3.0, 42.0)
        inter_cv = np.clip(rng.normal(0.68, 0.22, n), 0.18, 1.60)
        entropy = np.clip(rng.normal(1.75, 0.35, n), 0.50, 2.70)
        uniq_ratio = np.clip(rng.beta(5.0, 3.5, n), 0.15, 1.0)
        direct_ratio = np.clip(rng.beta(3.0, 5.5, n), 0.04, 0.95)
        checkout_sec = np.clip(rng.lognormal(2.90 + drop_delay_shift, 0.42, n), 5.5, 85.0)
        accts_ip = np.clip(3 + rng.poisson(3.5, n), 2, 16).astype(float)
        failed_logins = np.clip(rng.poisson(0.90, n), 0, 6).astype(float)
        duration_sec = np.clip(rng.lognormal(4.80, 0.45, n), 20.0, 540.0)
        header_anom = np.clip(rng.beta(2.2, 8.0, n), 0.0, 1.0)

    elif sub_pop == "naive_scalper":
        # Classic high-speed automated scalper bot
        req_pm = np.clip(rng.normal(52.0 * drop_rate_shift, 14.0, n), 22.0, 125.0)
        inter_cv = np.clip(rng.normal(0.14, 0.07, n), 0.02, 0.48)
        entropy = np.clip(rng.normal(0.55, 0.25, n), 0.05, 1.50)
        uniq_ratio = np.clip(rng.beta(1.8, 8.5, n), 0.05, 0.70)
        direct_ratio = np.clip(rng.beta(9.0, 1.8, n), 0.35, 1.0)
        checkout_sec = np.clip(rng.lognormal(0.95 + drop_delay_shift, 0.35, n), 0.6, 12.0)
        accts_ip = np.clip(6 + rng.poisson(6.0, n), 2, 30).astype(float)
        failed_logins = np.clip(rng.poisson(2.60, n), 0, 12).astype(float)
        duration_sec = np.clip(rng.lognormal(3.40, 0.40, n), 6.0, 150.0)
        header_anom = np.clip(rng.beta(8.0, 2.5, n), 0.05, 1.0)

    elif sub_pop == "stealth_scalper":
        # Adaptive in-distribution evasive bot: adds jitter, decoy pages, and partial header spoofing
        req_pm = np.clip(rng.normal(23.5 * drop_rate_shift, 8.0, n), 7.0, 58.0)
        inter_cv = np.clip(rng.normal(0.47, 0.17, n), 0.12, 1.10)
        entropy = np.clip(rng.normal(1.55, 0.38, n), 0.40, 2.55)
        uniq_ratio = np.clip(rng.beta(4.3, 4.2, n), 0.12, 0.96)
        direct_ratio = np.clip(rng.beta(5.0, 4.3, n), 0.12, 0.98)
        checkout_sec = np.clip(rng.lognormal(2.05 + drop_delay_shift, 0.42, n), 2.0, 38.0)
        accts_ip = np.clip(2 + rng.poisson(2.6, n), 1, 14).astype(float)
        failed_logins = np.clip(rng.poisson(0.95, n), 0, 6).astype(float)
        duration_sec = np.clip(rng.lognormal(4.25, 0.44, n), 14.0, 320.0)
        header_anom = np.clip(rng.beta(3.0, 6.2, n), 0.01, 1.0)

    elif sub_pop == "stealth_scalper_ood":
        # Unseen OOD stealth variant: residential proxy rotation + extra decoy browsing
        req_pm = np.clip(rng.normal(19.5 * drop_rate_shift, 6.5, n), 6.0, 48.0)
        inter_cv = np.clip(rng.normal(0.55, 0.18, n), 0.15, 1.20)
        entropy = np.clip(rng.normal(1.72, 0.36, n), 0.50, 2.65)
        uniq_ratio = np.clip(rng.beta(4.8, 3.8, n), 0.15, 0.98)
        direct_ratio = np.clip(rng.beta(4.4, 4.8, n), 0.10, 0.95)
        checkout_sec = np.clip(rng.lognormal(2.15 + drop_delay_shift, 0.38, n), 2.5, 36.0)
        accts_ip = np.clip(1 + rng.poisson(1.8, n), 1, 10).astype(float)
        failed_logins = np.clip(rng.poisson(0.75, n), 0, 5).astype(float)
        duration_sec = np.clip(rng.lognormal(4.35, 0.42, n), 18.0, 320.0)
        header_anom = np.clip(rng.beta(2.8, 7.0, n), 0.01, 0.98)

    else:
        raise ValueError(f"Unknown sub_population: {sub_pop}")

    # Derived timing interval with slight physical jitter
    mean_inter_req = np.clip((60.0 / req_pm) * rng.lognormal(0.0, 0.12, n), 0.25, 40.0)

    return {
        "requests_per_min": np.round(req_pm, 4),
        "mean_inter_req_sec": np.round(mean_inter_req, 4),
        "inter_req_cv": np.round(inter_cv, 4),
        "page_seq_entropy": np.round(entropy, 4),
        "unique_pages_ratio": np.round(uniq_ratio, 4),
        "direct_checkout_ratio": np.round(direct_ratio, 4),
        "checkout_fill_sec": np.round(checkout_sec, 4),
        "accounts_per_ip": accts_ip,
        "failed_logins": failed_logins,
        "session_duration_sec": np.round(duration_sec, 4),
        "header_anomaly_score": np.round(header_anom, 4),
    }


def _generate_drop(
    rng: np.random.Generator,
    split_name: str,
    drop_id: str,
    n_sessions: int,
    weights: Dict[str, float],
    is_ood: bool,
) -> pd.DataFrame:
    """Generate one isolated launch scenario (drop_id) with disjoint entity IDs."""
    sub_pops = list(weights.keys())
    probs = np.array([weights[k] for k in sub_pops], dtype=float)
    probs = probs / probs.sum()

    counts = rng.multinomial(n_sessions, probs)

    # Small scenario-level environment drift so drops are not identically distributed
    drop_rate_shift = float(rng.uniform(0.92, 1.10) if not is_ood else rng.uniform(1.04, 1.18))
    drop_delay_shift = float(rng.uniform(-0.06, 0.06) if not is_ood else rng.uniform(-0.10, 0.04))

    frames: List[pd.DataFrame] = []
    running_idx = 0
    for sub_pop, count in zip(sub_pops, counts):
        if count == 0:
            continue
        pop_name, label = SUBPOP_TO_POP_LABEL[sub_pop]
        feats = _sample_subpopulation(rng, sub_pop, int(count), drop_rate_shift, drop_delay_shift)
        df_sub = pd.DataFrame(feats)

        # Disjoint scenario-scoped identifiers prevent cross-split entity leakage
        indices = np.arange(running_idx, running_idx + count)
        running_idx += count
        df_sub["session_id"] = [f"{drop_id}_sess_{i:05d}" for i in indices]
        df_sub["drop_id"] = drop_id
        df_sub["split"] = split_name
        df_sub["population"] = pop_name
        df_sub["sub_population"] = sub_pop
        df_sub["label"] = int(label)

        # Assign synthetic scenario-scoped IP clusters and account IDs
        n_clusters = max(1, int(count // 3))
        cluster_nums = rng.integers(0, n_clusters, size=int(count))
        df_sub["ip_cluster_id"] = [f"{drop_id}_{sub_pop[:4]}_ip_{c:04d}" for c in cluster_nums]
        df_sub["account_id"] = [f"{drop_id}_acct_{i:05d}" for i in indices]
        frames.append(df_sub)

    drop_df = pd.concat(frames, ignore_index=True)
    # Shuffle row order deterministically inside the drop
    perm = rng.permutation(len(drop_df))
    drop_df = drop_df.iloc[perm].reset_index(drop=True)
    return drop_df[META_COLUMNS + FEATURE_COLUMNS]


def generate_all_splits(
    seed: int = DEFAULT_SEED,
    split_specs: Tuple[SplitSpec, ...] = DEFAULT_SPLIT_SPECS,
) -> Dict[str, pd.DataFrame]:
    """Generate all disjoint scenario-level dataset splits deterministically."""
    # Derive an independent SeedSequence per split so modifying one split never perturbs another
    root_ss = np.random.SeedSequence(seed)
    child_seeds = root_ss.spawn(len(split_specs))

    splits: Dict[str, pd.DataFrame] = {}
    for spec, split_ss in zip(split_specs, child_seeds):
        drop_seeds = split_ss.spawn(len(spec.drop_ids))
        drop_frames = []
        for drop_id, d_ss in zip(spec.drop_ids, drop_seeds):
            rng = np.random.default_rng(d_ss)
            drop_frames.append(
                _generate_drop(
                    rng=rng,
                    split_name=spec.name,
                    drop_id=drop_id,
                    n_sessions=spec.sessions_per_drop,
                    weights=spec.sub_population_weights,
                    is_ood=spec.is_ood,
                )
            )
        splits[spec.name] = pd.concat(drop_frames, ignore_index=True)

    verify_no_leakage(splits)
    return splits


def generate_independent_holdout_splits(
    seed: int = INDEPENDENT_HOLDOUT_SEED,
    split_specs: Tuple[SplitSpec, ...] = INDEPENDENT_HOLDOUT_SPLIT_SPECS,
) -> Dict[str, pd.DataFrame]:
    """Generate brand-new locked-box independent holdout splits (drop_11..drop_14).

    Uses a dedicated independent seed and disjoint drop/entity namespaces so models
    and thresholds tuned during M3-M5 are evaluated once on truly unseen data.
    """
    return generate_all_splits(seed=seed, split_specs=split_specs)


def verify_no_leakage(splits: Dict[str, pd.DataFrame]) -> None:
    """Assert zero overlap of drops, sessions, accounts, or IP clusters across splits."""
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            df_a, df_b = splits[a_name], splits[b_name]
            for col in ("drop_id", "session_id", "account_id", "ip_cluster_id"):
                overlap = set(df_a[col]).intersection(set(df_b[col]))
                if overlap:
                    raise AssertionError(
                        f"Data leakage detected between '{a_name}' and '{b_name}' on '{col}': "
                        f"{len(overlap)} overlapping values."
                    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_splits(
    splits: Dict[str, pd.DataFrame],
    output_dir: Path = DATA_DIR,
    seed: int = DEFAULT_SEED,
    split_specs: Tuple[SplitSpec, ...] = DEFAULT_SPLIT_SPECS,
) -> Dict[str, object]:
    """Save CSV splits, generation config, and SHA-256 data manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "seed": seed,
        "feature_columns": FEATURE_COLUMNS,
        "meta_columns": META_COLUMNS,
        "splits": [asdict(s) for s in split_specs],
    }
    config_path = output_dir / "generation_config.json"
    config_path.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    manifest: Dict[str, object] = {"seed": seed, "files": {}}
    for split_name, df in splits.items():
        csv_path = output_dir / f"{split_name}.csv"
        df.to_csv(csv_path, index=False)
        manifest["files"][f"{split_name}.csv"] = {
            "rows": int(len(df)),
            "human_rows": int((df["label"] == 0).sum()),
            "bot_rows": int((df["label"] == 1).sum()),
            "drop_ids": sorted(df["drop_id"].unique().tolist()),
            "sub_populations": {
                str(k): int(v) for k, v in df["sub_population"].value_counts().sort_index().items()
            },
            "sha256": _sha256_file(csv_path),
        }

    manifest_path = output_dir / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    generated = generate_all_splits(seed=DEFAULT_SEED)
    info = save_splits(generated, output_dir=DATA_DIR, seed=DEFAULT_SEED)
    print(f"Generated and saved {len(generated)} splits to {DATA_DIR}")
    for fname, meta in info["files"].items():
        print(f"  - {fname}: {meta['rows']} rows (humans={meta['human_rows']}, bots={meta['bot_rows']})")
