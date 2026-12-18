"""Publication-ready diagnostic figures (Figures 1-5) for structured decision layers."""

from __future__ import annotations

from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

PALETTE = {
    "B0": "#64748b",
    "B1": "#0ea5e9",
    "M1": "#f59e0b",
    "M2": "#10b981",
    "M2b": "#ec4899",
    "M2+HardMask": "#047857",
    "M3": "#8b5cf6",
}


def plot_regime_comparison(
    regime_results: dict[str, dict[str, dict[str, Any]]],
    methods: Sequence[str] = ("B0", "B1", "M1", "M2", "M2b", "M3"),
) -> plt.Figure:
    """Figure 1: Joint Exact Match and Hard Constraint Violation Rate across Regimes 1, 2, 3."""
    regimes = list(regime_results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    x = np.arange(len(regimes))
    width = 0.8 / max(1, len(methods))

    for ax, metric, title in (
        (axes[0], "joint_em", "Joint Exact Match (Higher is Better)"),
        (axes[1], "hard_cvr", "Hard Constraint Violation Rate (Lower is Better)"),
    ):
        for i, m in enumerate(methods):
            vals = [regime_results[r].get(m, {}).get(metric, 0.0) for r in regimes]
            ax.bar(x + (i - len(methods) / 2 + 0.5) * width, vals, width=width, label=m, color=PALETTE.get(m, "#334155"))
        ax.set_xticks(x)
        ax.set_xticklabels(regimes)
        ax.set_ylim(0.0, 1.05)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, ncol=min(5, len(methods)))
    return fig


def plot_ambiguity_paradox_analysis(paradox_results: dict[str, dict[str, Any]]) -> plt.Figure:
    """Figure 2: Marginal-vs.-Joint Ambiguity Paradox separation (Valid World Hit vs Hard CVR)."""
    methods = list(paradox_results.keys())
    valid_hits = [paradox_results[m].get("valid_world_hit", 1.0 - paradox_results[m].get("hard_cvr", 0.0)) for m in methods]
    hard_cvrs = [paradox_results[m].get("hard_cvr", 0.0) for m in methods]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), constrained_layout=True)
    x = np.arange(len(methods))
    w = 0.35
    ax.bar(x - w / 2, valid_hits, width=w, label="Valid Joint World Hit", color="#10b981")
    ax.bar(x + w / 2, hard_cvrs, width=w, label="Hard Constraint Violation", color="#ef4444")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("Regime 2: Controlled Ambiguity Paradox (40/40/20 Paid ∧ 30d ⇔ Eligible)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    return fig


def plot_calibration_reliability(eval_results: dict[str, dict[str, Any]]) -> plt.Figure:
    """Figure 3: Reliability diagrams and ECE/Brier comparison across methods."""
    fig, ax = plt.subplots(figsize=(6.2, 5.2), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", label="Perfect calibration")
    for name, res in eval_results.items():
        rel = res.get("reliability", {})
        bc = np.asarray(rel.get("bin_conf", []), dtype=float)
        ba = np.asarray(rel.get("bin_acc", []), dtype=float)
        valid = ~np.isnan(ba)
        if valid.any():
            ax.plot(
                bc[valid],
                ba[valid],
                marker="o",
                label=f"{name} (ECE={res.get('ece', 0.0):.3f}, Brier={res.get('brier', 0.0):.3f})",
                color=PALETTE.get(name, None),
            )
    ax.set_xlabel("Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_title("Marginal Probability Calibration Preservation")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.5)
    return fig


def plot_learned_factor_structure(
    edge_gate: np.ndarray,
    psi_pair: np.ndarray,
    question_labels: Sequence[str],
    pair_q_names: tuple[str, str] = ("q_a", "q_b"),
) -> plt.Figure:
    """Figure 4: Learned M2 sparse edge-gate matrix g_{q,r} and pairwise potential heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), constrained_layout=True)
    im0 = axes[0].imshow(edge_gate, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_xticks(range(len(question_labels)))
    axes[0].set_yticks(range(len(question_labels)))
    axes[0].set_xticklabels(question_labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(question_labels, fontsize=8)
    axes[0].set_title("Learned Symmetric Edge Gates g(q, r)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    vmax = max(1e-3, float(np.max(np.abs(psi_pair))))
    im1 = axes[1].imshow(psi_pair, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_title(f"Learned Pairwise Compatibility psi({pair_q_names[0]}, {pair_q_names[1]})")
    axes[1].set_xlabel(pair_q_names[1])
    axes[1].set_ylabel(pair_q_names[0])
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    return fig


def plot_world_modes_and_factor_structure(
    edge_gate: np.ndarray,
    psi_pair: np.ndarray,
    question_labels: Sequence[str],
    world_pi_ambig: np.ndarray,
    world_pi_unambig: np.ndarray,
    pair_q_names: tuple[str, str] = ("q_a", "q_b"),
) -> plt.Figure:
    """Figure 4 (v2): M2 edge gates + pairwise heatmap + M2b world-mode posteriors pi_m(x)."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), constrained_layout=True)
    im0 = axes[0].imshow(edge_gate, cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_xticks(range(len(question_labels)))
    axes[0].set_yticks(range(len(question_labels)))
    axes[0].set_xticklabels(question_labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_yticklabels(question_labels, fontsize=8)
    axes[0].set_title("M2 Learned Edge Gates g(q, r)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    vmax = max(1e-3, float(np.max(np.abs(psi_pair))))
    im1 = axes[1].imshow(psi_pair, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[1].set_title(f"M2 Pairwise psi({pair_q_names[0]}, {pair_q_names[1]})")
    axes[1].set_xlabel(pair_q_names[1])
    axes[1].set_ylabel(pair_q_names[0])
    fig.colorbar(im1, ax=axes[1], fraction=0.046)

    m_cnt = len(world_pi_ambig)
    x = np.arange(m_cnt)
    w = 0.36
    pi_u = np.asarray(world_pi_unambig, dtype=float)
    pi_a = np.asarray(world_pi_ambig, dtype=float)
    neff_u = float(np.exp(-np.sum(pi_u * np.log(np.clip(pi_u, 1e-12, 1.0)))))
    neff_a = float(np.exp(-np.sum(pi_a * np.log(np.clip(pi_a, 1e-12, 1.0)))))
    axes[2].bar(x - w / 2, np.sort(pi_u)[::-1], width=w, label=f"Unambiguous R1 (Neff={neff_u:.2f})", color="#10b981")
    axes[2].bar(x + w / 2, np.sort(pi_a)[::-1], width=w, label=f"Ambiguous R2 (Neff={neff_a:.2f})", color="#ec4899")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels([f"W{i+1}" for i in range(m_cnt)])
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("M2b Sorted World-Mode Weights pi_m(x)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(frameon=False, fontsize=8.5)
    return fig


def plot_latency_coherence_pareto(
    latency_by_method: dict[str, dict[int, float]],
    coherence_summary: dict[str, float] | None = None,
) -> plt.Figure:
    """Figure 5: Head latency scaling across Q parallel questions (and optional coherence Pareto)."""
    n_cols = 2 if coherence_summary else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(6.2 * n_cols, 4.4), constrained_layout=True)
    ax0 = axes[0] if n_cols == 2 else axes

    for name, q_map in latency_by_method.items():
        qs = sorted(q_map.keys())
        ms = [q_map[q] for q in qs]
        ax0.plot(qs, ms, marker="o", label=name, color=PALETTE.get(name, None))
    ax0.set_xlabel("Number of Parallel Questions (Q)")
    ax0.set_ylabel("Structured Head Overhead (ms / request)")
    ax0.set_title("Single-Pass Coordination Head Latency Scaling")
    ax0.grid(alpha=0.25)
    ax0.legend(frameon=False)

    if n_cols == 2 and coherence_summary is not None:
        ax1 = axes[1]
        for name, q_map in latency_by_method.items():
            if name in coherence_summary and q_map:
                ref_q = sorted(q_map.keys())[len(q_map) // 2]
                ax1.scatter(q_map[ref_q], coherence_summary[name], s=90, label=name, color=PALETTE.get(name, None))
                ax1.annotate(name, (q_map[ref_q], coherence_summary[name]), xytext=(5, 4), textcoords="offset points")
        ax1.set_xlabel("Head Overhead (ms)")
        ax1.set_ylabel("1 - Hard CVR (Logical Coherence)")
        ax1.set_title("Latency vs. Logical Coherence Frontier")
        ax1.grid(alpha=0.25)
    return fig
