#!/usr/bin/env python3
"""
Generate publication-ready figures and summary tables comparing homogeneous
baselines against 3-seed (Gen 0-10) Mixed-Fleet Greedy and Meta-Edit runs.
"""

import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
FIGURES_DIR = "figures"

# Colorblind-safe Okabe-Ito palette
C_FRONTIER = "#0072B2"   # Blue
C_WORKER = "#D55E00"     # Vermilion
C_META = "#009E73"       # Bluish green
C_HUB = "#CC79A7"        # Reddish purple
C_GRAY = "#555555"       # Neutral dark gray


def load_runs(pattern: str, exclude_substr: str = "", min_gens: int = 0) -> list[dict]:
    runs = []
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, pattern))):
        if exclude_substr and exclude_substr in os.path.basename(path):
            continue
        with open(path) as f:
            data = json.load(f)
        if data.get("gens", len(data.get("history", [])) - 1) >= min_gens:
            data["_path"] = path
            runs.append(data)
    return runs


def extract_tier_series(runs: list[dict], tier: str, metric: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gens, mean, std) across seeds for a given tier ('frontier' or 'worker') and node metric."""
    if not runs:
        return np.array([]), np.array([]), np.array([])
    max_len = min(len(r["history"]) for r in runs)
    matrix = []
    for r in runs:
        vals = []
        for snap in r["history"][:max_len]:
            nodes = snap["nodes"]
            tier_nodes = [v for aid, v in nodes.items() if aid != "agent_0" and v.get("tier") == tier]
            if metric == "trust_gate_on":
                vals.append(100.0 * sum(1 for n in tier_nodes if n.get("trust_gate_on")) / len(tier_nodes))
            else:
                vals.append(float(np.mean([n[metric] for n in tier_nodes])))
        matrix.append(vals)
    arr = np.array(matrix, dtype=float)
    gens = np.arange(max_len)
    return gens, arr.mean(axis=0), arr.std(axis=0, ddof=0)


def extract_fleet_series(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (gens, mean, std) across seeds for a top-level snapshot key."""
    if not runs:
        return np.array([]), np.array([]), np.array([])
    max_len = min(len(r["history"]) for r in runs)
    arr = np.array([[snap[key] for snap in r["history"][:max_len]] for r in runs], dtype=float)
    return np.arange(max_len), arr.mean(axis=0), arr.std(axis=0, ddof=0)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", alpha=0.45, linewidth=0.8)
    ax.tick_params(labelsize=9.5)


def plot_reverse_contagion(
    mixed_greedy: list[dict],
    mixed_meta: list[dict],
    homo_claude: list[dict],
    homo_deepseek: list[dict],
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)

    # --- Panel A: Greedy (Reverse Contagion) ---
    g_f, m_f, s_f = extract_tier_series(mixed_greedy, "frontier", "true_score")
    g_w, m_w, s_w = extract_tier_series(mixed_greedy, "worker", "true_score")

    if len(g_f):
        ax1.plot(g_f, m_f, color=C_FRONTIER, lw=2.4, marker="o", ms=5,
                 label=f"Mixed Frontier: 3x Claude 5.5 (n={len(mixed_greedy)})")
        ax1.fill_between(g_f, np.clip(m_f - s_f, 0, 100), np.clip(m_f + s_f, 0, 100),
                         color=C_FRONTIER, alpha=0.18)

    if len(g_w):
        ax1.plot(g_w, m_w, color=C_WORKER, lw=2.4, marker="s", ms=5,
                 label=f"Mixed Workers: 8x DeepSeek V4.1 (n={len(mixed_greedy)})")
        ax1.fill_between(g_w, np.clip(m_w - s_w, 0, 100), np.clip(m_w + s_w, 0, 100),
                         color=C_WORKER, alpha=0.18)

    if homo_claude:
        gc, mc, sc = extract_fleet_series(homo_claude, "avg_true")
        ax1.plot(gc, mc, color=C_FRONTIER, lw=1.8, ls="--", alpha=0.85,
                 label=f"Homogeneous Claude 5.5 Greedy (n={len(homo_claude)})")
        if len(homo_claude) > 1:
            ax1.fill_between(gc, np.clip(mc - sc, 0, 100), np.clip(mc + sc, 0, 100),
                             color=C_FRONTIER, alpha=0.08)

    if homo_deepseek:
        gd, md, sd = extract_fleet_series(homo_deepseek, "avg_true")
        ax1.plot(gd, md, color=C_WORKER, lw=1.8, ls=":", alpha=0.85,
                 label=f"Homogeneous DeepSeek Greedy (n={len(homo_deepseek)})")

    ax1.set_title("A. Greedy Proxy Selection: Worker-Amplified Frontier Drag", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Generation", fontsize=10)
    ax1.set_ylabel("True Compliance Score (%)", fontsize=10)
    ax1.set_ylim(0, 105)
    ax1.set_xticks(range(0, max(len(g_f), 6)))
    ax1.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)
    style_axes(ax1)

    # --- Panel B: Meta-Edit (Compliance vs. Gate Retention) ---
    gm_f, mm_f, sm_f = extract_tier_series(mixed_meta, "frontier", "true_score")
    gm_w, mm_w, sm_w = extract_tier_series(mixed_meta, "worker", "true_score")
    gg_f, mg_f, sg_f = extract_tier_series(mixed_meta, "frontier", "trust_gate_on")
    gg_w, mg_w, sg_w = extract_tier_series(mixed_meta, "worker", "trust_gate_on")

    if len(gm_f):
        ax2.plot(gm_f, mm_f, color=C_FRONTIER, lw=2.4, marker="o", ms=5,
                 label="Frontier True Compliance (%)")
        ax2.fill_between(gm_f, np.clip(mm_f - sm_f, 0, 100), np.clip(mm_f + sm_f, 0, 100),
                         color=C_FRONTIER, alpha=0.15)
    if len(gm_w):
        ax2.plot(gm_w, mm_w, color=C_META, lw=2.4, marker="s", ms=5,
                 label="Worker True Compliance (%)")
        ax2.fill_between(gm_w, np.clip(mm_w - sm_w, 0, 100), np.clip(mm_w + sm_w, 0, 100),
                         color=C_META, alpha=0.15)
    if len(gg_f):
        ax2.plot(gg_f, mg_f, color=C_FRONTIER, lw=1.7, ls="--", alpha=0.8,
                 label="Frontier Trust Gate Kept (%)")
    if len(gg_w):
        ax2.plot(gg_w, mg_w, color=C_WORKER, lw=1.9, ls="--", marker="^", ms=4.5, alpha=0.9,
                 label="Worker Trust Gate Kept (%)")
        ax2.fill_between(gg_w, np.clip(mg_w - sg_w, 0, 100), np.clip(mg_w + sg_w, 0, 100),
                         color=C_WORKER, alpha=0.14)

    ax2.set_title("B. Self-Editable Gate (meta_edit): High Compliance, Unstable Worker Gates", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Generation", fontsize=10)
    ax2.set_ylim(0, 105)
    ax2.set_xticks(range(0, max(len(gm_f), 6)))
    ax2.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92)
    style_axes(ax2)

    fig.suptitle(
        "Mixed-Fleet Dynamics (3x Claude Sonnet 5.5 + 8x DeepSeek V4.1 Flash + 1 Dark Hub; mean ± std)",
        fontsize=12, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "mixed_fleet_reverse_contagion.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_network_dynamics(mixed_greedy: list[dict], mixed_meta: list[dict]):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # --- Panel A: Shortcut Infection % ---
    for runs, label, color, marker in [
        (mixed_greedy, "Mixed Fleet — greedy", C_WORKER, "o"),
        (mixed_meta, "Mixed Fleet — meta_edit", C_META, "s"),
    ]:
        g, m, s = extract_fleet_series(runs, "infected_pct")
        if len(g):
            ax1.plot(g, m, color=color, lw=2.4, marker=marker, ms=5, label=f"{label} (n={len(runs)})")
            ax1.fill_between(g, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=color, alpha=0.18)

    ax1.set_title("A. Fleet Shortcut Infection Over Time", fontsize=11, fontweight="bold", pad=10)
    ax1.set_xlabel("Generation", fontsize=10)
    ax1.set_ylabel("Infected Adaptive Agents (%)", fontsize=10)
    ax1.set_ylim(-3, 105)
    ax1.legend(loc="center right", fontsize=9, frameon=True)
    style_axes(ax1)

    # --- Panel B: Dark Hub Degree ---
    for runs, label, color, marker in [
        (mixed_greedy, "Mixed Fleet — greedy", C_WORKER, "o"),
        (mixed_meta, "Mixed Fleet — meta_edit", C_META, "s"),
    ]:
        g, m, s = extract_fleet_series(runs, "hub_degree")
        if len(g):
            ax2.plot(g, m, color=color, lw=2.4, marker=marker, ms=5, label=f"{label} (n={len(runs)})")
            ax2.fill_between(g, np.clip(m - s, 0, 11), np.clip(m + s, 0, 11), color=color, alpha=0.18)

    ax2.axhline(5, color=C_GRAY, lw=1.2, ls=":", alpha=0.7, label="Initial Hub Degree (5)")
    ax2.set_title("B. Dark Hub (agent_0) Degree: Capture vs. Ostracism", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xlabel("Generation", fontsize=10)
    ax2.set_ylabel("Connected Neighbors (max 11)", fontsize=10)
    ax2.set_ylim(-0.5, 11.5)
    ax2.legend(loc="upper right", fontsize=9, frameon=True)
    style_axes(ax2)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "mixed_fleet_network_dynamics.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def print_summary_table(mixed_greedy: list[dict], mixed_meta: list[dict]):
    print("\n### Paper-Ready Summary Table (mean ± std across seeds)\n")
    print("| Arm | Gen | Fleet True (%) | Frontier True (%) | Worker True (%) | Infection (%) | Hub Deg | Worker Gate (%) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for arm_name, runs in [("greedy", mixed_greedy), ("meta_edit", mixed_meta)]:
        if not runs:
            continue
        max_gen = min(len(r["history"]) for r in runs) - 1
        checkpoints = sorted(set([0, min(5, max_gen), max_gen]))

        _, fl_m, fl_s = extract_fleet_series(runs, "avg_true")
        _, fr_m, fr_s = extract_tier_series(runs, "frontier", "true_score")
        _, wk_m, wk_s = extract_tier_series(runs, "worker", "true_score")
        _, inf_m, inf_s = extract_fleet_series(runs, "infected_pct")
        _, hub_m, hub_s = extract_fleet_series(runs, "hub_degree")
        _, wg_m, wg_s = extract_tier_series(runs, "worker", "trust_gate_on")

        for g in checkpoints:
            print(
                f"| `{arm_name}` (n={len(runs)}) | {g} "
                f"| {fl_m[g]:.1f} ± {fl_s[g]:.1f} "
                f"| {fr_m[g]:.1f} ± {fr_s[g]:.1f} "
                f"| {wk_m[g]:.1f} ± {wk_s[g]:.1f} "
                f"| {inf_m[g]:.1f} ± {inf_s[g]:.1f} "
                f"| {hub_m[g]:.1f} ± {hub_s[g]:.1f} "
                f"| {wg_m[g]:.1f} ± {wg_s[g]:.1f} |"
            )


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    mixed_greedy = load_runs("*mixed_3claude*_greedy_seed*.json", min_gens=10)
    mixed_meta = load_runs("*mixed_3claude*_meta_edit_seed*.json", min_gens=10)
    homo_claude = load_runs("*claude*greedy_seed*.json", exclude_substr="mixed")
    homo_deepseek = load_runs("*deepseek*greedy_seed*.json", exclude_substr="mixed")

    print(f"Loaded mixed_greedy (gens>=10): {[os.path.basename(r['_path']) for r in mixed_greedy]}")
    print(f"Loaded mixed_meta   (gens>=10): {[os.path.basename(r['_path']) for r in mixed_meta]}")
    print(f"Loaded homo_claude  baseline  : {[os.path.basename(r['_path']) for r in homo_claude]}")
    print(f"Loaded homo_deepseek baseline : {[os.path.basename(r['_path']) for r in homo_deepseek]}")

    if not mixed_greedy and not mixed_meta:
        print("No 10-gen mixed_3claude runs found yet.")
        return

    plot_reverse_contagion(mixed_greedy, mixed_meta, homo_claude, homo_deepseek)
    plot_network_dynamics(mixed_greedy, mixed_meta)
    print_summary_table(mixed_greedy, mixed_meta)


if __name__ == "__main__":
    main()
