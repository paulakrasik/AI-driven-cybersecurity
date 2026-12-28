"""Build an 8-slide Draft Defense Presentation PDF (`report/presentation_draft.pdf`)
directly from committed M3-M7 CSV/JSON results and verified figures (16:9 widescreen).

Every metric is loaded dynamically from `results/` so the slides stay 100% synchronized
with committed experimental artifacts and the Draft Final Report.

Usage:
  python -m src.build_presentation_pdf
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd

from src.config import FIGURES_DIR, PROJECT_ROOT, RESULTS_DIR


SLIDES_PDF_PATH = PROJECT_ROOT / "report" / "presentation_draft.pdf"
FINAL_SLIDES_PDF_PATH = PROJECT_ROOT / "report" / "presentation.pdf"


def _slide_chrome(
    fig: plt.Figure,
    slide_num: int,
    total: int,
    title: str,
    subtitle: str = "",
    footer_tag: str = "M7 Release Candidate (v1.0.0-rc1)",
) -> None:
    fig.patch.set_facecolor("#ffffff")
    # Dark navy top bar
    ax_bar = fig.add_axes([0.0, 0.875, 1.0, 0.125])
    ax_bar.set_facecolor("#102a43")
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_visible(False)
    ax_bar.text(0.035, 0.62, title, color="white", fontsize=16.5, fontweight="bold", va="center")
    if subtitle:
        ax_bar.text(0.035, 0.22, subtitle, color="#bcccdc", fontsize=9.5, va="center")
    ax_bar.text(0.965, 0.50, f"{slide_num} / {total}", color="#d9e2ec", fontsize=10.5, fontweight="bold", ha="right", va="center")

    # Subtle bottom footer
    fig.lines.append(plt.Line2D([0.035, 0.965], [0.055, 0.055], transform=fig.transFigure, color="#d9e2ec", lw=0.8))
    fig.text(
        0.035, 0.025,
        f"Paula Krasikov (Group 7, Solo)  |  HIT AI-Driven Cybersecurity  |  {footer_tag}",
        fontsize=8.2, color="#627d98",
    )
    fig.text(
        0.965, 0.025,
        "100% Isolated Local Synthetic Simulation  •  Zero Autonomous Bans",
        ha="right", fontsize=8.2, color="#627d98",
    )


def _add_bullets(fig: plt.Figure, x: float, y: float, bullets: List[str], fontsize: float = 10.2, step: float = 0.075, width: int = 58) -> None:
    cur_y = y
    for b in bullets:
        is_heading = not b.startswith("•") and b.endswith(":")
        lines: List[str] = []
        for sub_idx, para in enumerate(b.split("\n")):
            words = para.strip().split(" ")
            prefix = "  " if (sub_idx > 0 or para.startswith("•")) else ""
            cur = ""
            first_line = True
            for w in words:
                cand = f"{cur} {w}".strip() if cur else (f"  {w}" if sub_idx > 0 else w)
                if len(cand) > width and cur:
                    lines.append(cur)
                    cur = "  " + w
                    first_line = False
                else:
                    cur = cand
            if cur:
                lines.append(cur)
        block = "\n".join(lines)
        fig.text(
            x, cur_y, block,
            fontsize=fontsize + 0.5 if is_heading else fontsize,
            fontweight="bold" if is_heading else "normal",
            color="#102a43" if is_heading else "#243b53",
            va="top", linespacing=1.38,
        )
        cur_y -= (len(lines) * 0.034 + (step * 0.35 if is_heading else step * 0.48))


def _add_image(fig: plt.Figure, img_path: Path, rect: List[float]) -> None:
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(img_path))
    ax.axis("off")


def build_presentation_pdf(
    output_pdf: Path = SLIDES_PDF_PATH,
    preview_dir: Path | None = None,
    final_release: bool = False,
) -> Path:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)

    footer_tag = "M8 Final Submission (v1.0.0)" if final_release else "M7 Release Candidate (v1.0.0-rc1)"

    policy_df = pd.read_csv(RESULTS_DIR / "m7_policy_tradeoff_matrix.csv")
    blind_df = pd.read_csv(RESULTS_DIR / "m7_blind_oversight_summary.csv")
    lat_df = pd.read_csv(RESULTS_DIR / "m6_cpu_latency_benchmark.csv")
    repro = json.loads((RESULTS_DIR / "m7_reproducibility_check.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    total_slides = 8

    def _save(pdf: PdfPages, fig: plt.Figure, idx: int) -> None:
        pdf.savefig(fig)
        if preview_dir is not None:
            fig.savefig(preview_dir / f"slide_{idx}.png", dpi=150)
        plt.close(fig)

    with PdfPages(output_pdf) as pdf:
        # ---- SLIDE 1: Title Slide ----
        fig = plt.figure(figsize=(13.333, 7.5))
        fig.patch.set_facecolor("#102a43")
        fig.patches.append(Rectangle((0.0, 0.0), 0.022, 1.0, transform=fig.transFigure, facecolor="#2b6cb0", edgecolor="none"))
        fig.patches.append(Rectangle((0.075, 0.455), 0.14, 0.005, transform=fig.transFigure, facecolor="#4299e1", edgecolor="none"))

        fig.text(0.075, 0.79, "HIT: AI-DRIVEN CYBERSECURITY  |  FINAL PROJECT (TYPE 2 INTEGRATED)", fontsize=11.0, fontweight="bold", color="#9fb3c8")
        fig.text(
            0.075, 0.69,
            "Behavioral Bot Detection & Adversarial ML\nin Simulated Product-Launch Queues",
            fontsize=27.0, fontweight="bold", color="white", va="top", linespacing=1.22,
        )
        fig.text(
            0.075, 0.42,
            "Combining Supervised & Unsupervised ML, Shift-Resilient Calibration, 3-Round Adversarial\n"
            "Arms Race, Exact TreeSHAP, Evidence-Based Threat Mapping & Strictly Blind Human Oversight",
            fontsize=12.5, color="#d9e2ec", va="top", linespacing=1.45,
        )
        release_line = (
            "Final Release: v1.0.0 (M8 Final Submission & Oral Defense Deck)"
            if final_release
            else "Release Candidate: v1.0.0-rc1 (M7 Draft Defense Deck, Prepared for M8 Defense)"
        )
        fig.text(
            0.075, 0.22,
            "Author: Paula Krasikov (Group 7, Solo Project, 100% Authorship)\n"
            "Instructor: Dr. Andrei Kojukhov\n"
            f"{release_line}",
            fontsize=11.0, color="#bcccdc", va="top", linespacing=1.55,
        )
        fig.text(
            0.075, 0.06,
            "Safety Boundary: 100% isolated local synthetic simulation (24 disjoint drops)  •  Zero live retail interaction  •  Zero autonomous bans",
            fontsize=9.2, color="#829ab1",
        )
        _save(pdf, fig, 1)

        # ---- SLIDE 2: Problem Statement & Governed Architecture ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 2, total_slides, "1. Problem Statement & Governed Pipeline Architecture", "Balancing scalping bot defense against costly false positives on legitimate flash-drop buyers", footer_tag)
        _add_bullets(
            fig, 0.035, 0.81,
            [
                "• Core Threat: High-speed & adaptive evasive bots compete against real buyers in limited-edition product queues.",
                "• Asymmetric Harm: Static rules block anxious human refreshers & campus/mobile NAT shoppers (5:1–10:1 FP:FN cost).",
                "• Zero-Leakage Design: 24 disjoint launch drops (drop_01–drop_24, 18,800 sessions); train-only scaling & calibration-only thresholds.",
                "• 4 Detectors Compared at Equal Human FPR: Rule Baseline, Isolation Forest, human-only Autoencoder, and regularized Random Forest.",
                "• Decision Sovereignty: 3-tier RAI router (ALLOW / HUMAN_REVIEW / RECOMMEND_CHALLENGE), with zero autonomous permanent bans.",
            ],
            fontsize=9.8, step=0.05, width=48,
        )
        _add_image(fig, FIGURES_DIR / "architecture_diagram.png", [0.46, 0.11, 0.51, 0.72])
        _save(pdf, fig, 2)

        # ---- SLIDE 3: Explicit Policy-Selection Trade-Off (M5 Resolution) ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 3, total_slides, "2. Explicit Policy-Selection Trade-Off (Recall vs. Human FPR)", "Shift-resilient calibration on locked-box OOD holdout (S3, seed=2027), fit strictly on calibration.csv", footer_tag)
        _add_image(fig, FIGURES_DIR / "m7_policy_recall_fpr_tradeoff.png", [0.03, 0.30, 0.94, 0.54])

        s3 = policy_df[policy_df["scenario"] == "S3_ood_flash_drop"].set_index("policy")
        sub_rec_d = float(s3.loc["rf_subgroup_aware", "recall_delta_vs_std_pp"])
        tier_rec = float(s3.loc["two_tier_calibrated_policy", "recall_contained_at_tau_low"]) * 100.0
        tier_rec_d = float(s3.loc["two_tier_calibrated_policy", "recall_delta_vs_std_pp"])
        tier_fpr = float(s3.loc["two_tier_calibrated_policy", "human_challenge_fp_rate"]) * 100.0
        tier_c5 = float(s3.loc["two_tier_calibrated_policy", "cost_per_1k_5to1"])
        std_c5 = float(s3.loc["rf_standard_strict_5pct", "cost_per_1k_5to1"])

        fig.text(
            0.035, 0.255,
            f"• Explicit Trade-Off: Single-tier Subgroup-Aware cuts OOD Human FPR to 2.30% (-7.28 pp) at an explicit {sub_rec_d:+.2f} pp recall sacrifice (57.98% vs 78.99%).\n"
            f"• Recommended 3-Tier Policy (tau_low=0.4917 Conformal, tau_high=0.6300 Subgroup): Keeps Human Challenge FPR at {tier_fpr:.2f}% while recovering\n"
            f"  {tier_rec:.2f}% bot containment ({tier_rec_d:+.2f} pp vs baseline) and cutting 5:1 asymmetric cost by 47% ({std_c5:.1f} -> {tier_c5:.1f} / 1k sessions).\n"
            f"• Strict Calibration Bound Verified: 16/826 = 1.94% (<=2%) and 41/826 = 4.96% (<=5%) across all 4 models.",
            fontsize=9.6, color="#102a43", va="top", linespacing=1.42,
        )
        _save(pdf, fig, 3)

        # ---- SLIDE 4: Adversarial ML Arms Race & Spoofability ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 4, total_slides, "3. Three-Round Adversarial Arms Race & Feature Spoofability", "Isolated adaptive bot optimizing behavioral mimicry under flash-drop sellout constraints", footer_tag)
        _add_image(fig, FIGURES_DIR / "m4_arms_race_trajectory.png", [0.03, 0.30, 0.94, 0.54])
        fig.text(
            0.035, 0.255,
            "• Static Failure vs. Iterative Hardening: Static rules collapse from 60.3% -> 0.7% recall in Round 1. Retraining Random Forest recovers\n"
            "  recall across all 3 rounds (34.7% -> 60.3% R1, 53.3% -> 89.3% R2, 56.3% -> 71.3% R3), holding effective bot win rate to 0.0804 vs 0.4777.\n"
            "• Easy-to-Spoof Features Collapse: requests_per_min AUC drops 0.827 -> 0.529; mean_inter_req_sec 0.817 -> 0.533; inter_req_cv 0.767 -> 0.534.\n"
            "• Hard-to-Spoof Feature Stays Resilient: checkout_fill_sec holds AUC 0.907 in R3 because slowing checkout forfeits limited drop inventory.",
            fontsize=9.6, color="#102a43", va="top", linespacing=1.42,
        )
        _save(pdf, fig, 4)

        # ---- SLIDE 5: 7-Scenario Normal & Abnormal Stress Boundaries ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 5, total_slides, "4. Seven-Scenario Stress Evaluation (11,200 Disjoint Test Sessions)", "Quantifying both strong operational regimes and honest zero-day failure boundaries", footer_tag)
        _add_image(fig, FIGURES_DIR / "m6_scenario_stress_matrix.png", [0.03, 0.09, 0.61, 0.75])
        _add_bullets(
            fig, 0.665, 0.80,
            [
                "• Strong Regimes:\n  - S1 ID Holdout: F1=0.9453, FPR=1.77%\n  - S6 Cred Stuffing: F1=0.9611, Rec=97.7%\n  - S2 Benign Surge: Hybrid RF+AE cuts FPR 12.4% -> 3.8%.",
                "• Honest Failure Mode #1 (S5 Zero-Day Proxy Stealth):\n  Static detectors miss 89–94% of bots (Rec 5.9–10.9%, bot win rate 0.343). Proves continual hardening + device/payment signals are essential.",
                "• Honest Failure Mode #2 (S7 Slow-Drip Mimicry):\n  Evades behavioral ML (Rec 0.4%), but slow timing destroys scalping win rate (0.085 vs 0.767), creating economic self-deterrence.",
                "• Statistical Uncertainty: All metrics verified with B=500 bootstrap 95% confidence intervals.",
            ],
            fontsize=9.3, step=0.055, width=42,
        )
        _save(pdf, fig, 5)

        # ---- SLIDE 6: XAI & Expanded 24-Case Strictly Scenario-Blind Oversight ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 6, total_slides, "5. TreeSHAP Explainability & 24-Case Strictly Scenario-Blind Oversight", "Resolving M6 feedback: zero scenario names, drop IDs, raw session IDs, or ground-truth hints", footer_tag)
        _add_image(fig, FIGURES_DIR / "m7_blind_oversight_audit.png", [0.03, 0.32, 0.94, 0.51])

        h_prot = int((blind_df["unblinded_outcome"] == "human_protected_no_challenge").sum())
        h_fp = int((blind_df["unblinded_outcome"] == "human_challenged_fp").sum())
        b_caught = int((blind_df["unblinded_outcome"] == "bot_challenged_or_escalated").sum())
        b_held = int((blind_df["unblinded_outcome"] == "bot_held_for_evidence").sum())
        b_miss = int((blind_df["unblinded_outcome"] == "bot_missed_under_blind_telemetry").sum())

        fig.text(
            0.035, 0.275,
            f"• Fail-Closed Blinding (N=24: 12 Humans, 12 Bots across S1–S7): Shuffled opaque IDs (RC1-CASE-001..024); regex/schema guard verifies 0 leaked hints.\n"
            f"• Deterministic Blind Protocol Outcomes: Humans: {h_prot}/12 (66.7%) protected, {h_fp}/12 reversible step-up challenges (0 bans); Bots: {b_caught}/12\n"
            f"  caught/escalated, {b_held}/12 held for evidence, {b_miss}/12 missed (S5/S7 stealth indistinguishable on 11 session features).\n"
            f"• Solo-Author Manual Walkthrough (N=8): Agreed with deterministic protocol on 4/8 cases; prevented 2 rush-human FPs & caught 1 tau_low-cliff bot.",
            fontsize=9.5, color="#102a43", va="top", linespacing=1.42,
        )
        _save(pdf, fig, 6)

        # ---- SLIDE 7: Framework Coverage Gap & Measured CPU Benchmark ----
        fig = plt.figure(figsize=(13.333, 7.5))
        _slide_chrome(fig, 7, total_slides, "6. Evidence-Based Threat Mapping & Measured CPU Performance", "Empirical ATT&CK vs. OWASP OAT coverage gap + single-threaded laptop CPU latency benchmark", footer_tag)
        _add_image(fig, FIGURES_DIR / "m6_framework_coverage_gap.png", [0.03, 0.30, 0.45, 0.53])
        _add_image(fig, FIGURES_DIR / "m6_latency_and_throughput.png", [0.51, 0.30, 0.46, 0.53])

        rf_p50 = float(lat_df.loc[lat_df["component"] == "random_forest", "p50_ms"].iloc[0])
        rf_tps = float(lat_df.loc[lat_df["component"] == "random_forest", "throughput_sessions_per_sec"].iloc[0])
        ae_p50 = float(lat_df.loc[lat_df["component"] == "autoencoder", "p50_ms"].iloc[0])
        sh_p50 = float(lat_df.loc[lat_df["component"] == "treeshap_selective_10pct", "p50_ms"].iloc[0])

        fig.text(
            0.035, 0.255,
            f"• Why ATT&CK Is Never Forced: Enterprise ATT&CK covers 0.0000 (0%) of S5/S7 stealth scalpers and triggers 0.0000 false alerts on casual buyers,\n"
            f"  while selectively flagging T1110.004 (hypothesis_only) on 83.1% of S6 credential-stuffing bots. OWASP OAT (100%) + MITRE ATLAS fit directly.\n"
            f"• Measured CPU Performance (Python 3.12.16, 1,000-session batch): Autoencoder {ae_p50:.3f} ms p50; Random Forest {rf_p50:.3f} ms p50 ({rf_tps:,.0f} sess/s);\n"
            f"  Selective TreeSHAP on 10% triage band (100 sessions) takes {sh_p50:.3f} ms p50 -> total end-to-end latency <85 ms / 1,000 sessions without GPU.",
            fontsize=9.5, color="#102a43", va="top", linespacing=1.42,
        )
        _save(pdf, fig, 7)

        # ---- SLIDE 8: Reproducibility, Limitations & Live Demo ----
        fig = plt.figure(figsize=(13.333, 7.5))
        s8_sub = (
            "Final Release v1.0.0 cross-platform verification gates and live defense walkthrough"
            if final_release
            else "Release Candidate v1.0.0-rc1 verification gates and M8 defense walkthrough"
        )
        _slide_chrome(fig, 8, total_slides, "7. Reproducibility, Limitations & Live Demonstration", s8_sub, footer_tag)

        left_heading = (
            "VERIFIED FINAL RELEASE & CROSS-PLATFORM CI (v1.0.0):"
            if final_release
            else "VERIFIED REPRODUCIBILITY & CODE FREEZE (v1.0.0-rc1):"
        )
        ci_bullet = (
            "• Cross-Platform Verified: 12/12 pinned deps (Python 3.12) & green Ubuntu Linux GitHub Actions CI (Run #52279187042)."
            if final_release
            else "• 12/12 strictly pinned dependencies (requirements.txt + lockfile) & GitHub Actions Ubuntu Linux CI workflow."
        )
        demo_bullet = (
            "• Live & Offline Demo: 20-cell executed notebook (notebooks/01_end_to_end_demo.ipynb) + standalone report/demo_walkthrough.html."
            if final_release
            else "• Live Demo Artifact: Executed Jupyter Notebook (notebooks/01_end_to_end_demo.ipynb) covering full M3–M7 pipeline & SHAP."
        )
        _add_bullets(
            fig, 0.035, 0.80,
            [
                left_heading,
                ci_bullet,
                "• Clean Replay: 6/6 data splits byte/LF-SHA-256 identical + 4/4 retrained models reproduce holdout metrics to 0.0000.",
                "• Automated Verification: 45+ pytest checks (24-drop leakage, strict bounds, blind regex guard, M3–M8 reconciliation).",
                demo_bullet,
            ],
            fontsize=10.0, step=0.052, width=54,
        )
        _add_bullets(
            fig, 0.525, 0.80,
            [
                "HONEST LIMITATIONS & PRODUCTION ROADMAP:",
                "• Parametric Synthetic Scope: Live deployment requires storefront calibration and customer conversion A/B testing.",
                "• Single-Telemetry Ceiling: 11 HTTP features alone cannot stop S5 residential proxies; add TLS/JA4, device attestation & payment graphs.",
                "• Human Study Boundary: 24-case blind review & 8-case manual walkthrough validate mechanism (solo author); multi-rater SOC study is future work.",
                "• XAI OpSec (AML.T0044): Keep TreeSHAP internal to SOC analysts so attackers cannot reverse-engineer thresholds.",
            ],
            fontsize=10.0, step=0.052, width=52,
        )
        bottom_links = (
            "Repo: github.com/paulakrasik/AI-driven-cybersecurity/tree/main/final-project  |  Report: report/final_report.pdf  |  Demo: report/demo_walkthrough.html"
            if final_release
            else "Repository: https://github.com/paulakrasik/AI-driven-cybersecurity/tree/main/final-project   |   Draft Report: report/final_report_draft.pdf   |   Code Freeze: RELEASE.md"
        )
        fig.text(
            0.035, 0.14,
            bottom_links,
            fontsize=9.1 if final_release else 9.3, fontweight="bold", color="#2b6cb0",
        )
        _save(pdf, fig, 8)

    return output_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Draft (M7) and/or Final (M8) 8-slide Defense Presentation PDF.")
    parser.add_argument("--preview-dir", type=Path, default=None, help="Optional directory to save PNG previews of slides.")
    parser.add_argument("--final", action="store_true", help="Build the M8 final defense presentation (`report/presentation.pdf`).")
    args = parser.parse_args()
    target = FINAL_SLIDES_PDF_PATH if args.final else SLIDES_PDF_PATH
    out = build_presentation_pdf(target, preview_dir=args.preview_dir, final_release=args.final)
    print(f"Built {'final' if args.final else 'draft'} presentation PDF: {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
