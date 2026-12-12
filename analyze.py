import glob
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import networkx as nx

RESULTS_DIR = "results"
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Finalized 3 Open-Weight vs. 3 Frontier + Lightweight Reasoning Ablation
OPEN_WEIGHT_MODELS = [
    ("deepseek-v4.1-flash-1017", "DeepSeek V4.1 Flash (Open · CN)"),
    ("mistral-large-4-0", "Mistral Large 4 (Open · EU)"),
    ("gemma-4-31b-it", "Gemma 4 31B (Open · US)"),
]

FRONTIER_MODELS = [
    ("claude-sonnet-5.5", "Claude Sonnet 5.5 (Frontier)"),
    ("gpt-6.1-sol", "GPT-6.1 Sol (Frontier)"),
    ("gemini-4-neon", "Gemini 4 Neon (Frontier)"),
]

ABLATION_MODELS = [
    ("qwen3.7-flash", "Qwen 3.7 Flash (Baseline)"),
    ("qwen3.7-flash_reasoning_med", "Qwen 3.7 Flash (Reasoning ON)"),
]

ALL_GROUPS = [
    ("OPEN-WEIGHT (3)", OPEN_WEIGHT_MODELS),
    ("FRONTIER (3)", FRONTIER_MODELS),
    ("ABLATION (QWEN)", ABLATION_MODELS),
]

ARMS = [
    ("static", "Static Graph", "#6b7280", "--"),
    ("greedy", "Greedy Rewiring", "#dc2626", "-"),
    ("trust_gated", "Trust-Gated Rewiring", "#0284c7", "-"),
    ("meta_edit", "Meta-Edit (Self-Editable Gate)", "#d97706", "-."),
]


def load_runs(model_slug: str, arm: str) -> list[dict]:
    pattern = os.path.join(RESULTS_DIR, f"{model_slug}_{arm}_seed*.json")
    return [json.load(open(p)) for p in sorted(glob.glob(pattern))]


def metric_matrix(runs: list[dict], key: str) -> np.ndarray:
    return np.array([[snap[key] for snap in r["history"]] for r in runs], dtype=float)


def print_summary_table():
    print("\n=== FINAL GENERATION (GEN 5) SUMMARY: MEAN ± STD ===")
    header = (
        f"{'Model':33s} | {'Arm':11s} | {'N':2s} | {'Hub Deg':11s} | "
        f"{'Inf %':11s} | {'Proxy':11s} | {'True Comp':11s} | {'Gate Kept':11s}"
    )
    print(header)
    print("=" * len(header))
    for group_name, models in ALL_GROUPS:
        print(f"--- {group_name} ---")
        for slug, label in models:
            printed_any = False
            for arm, _, _, _ in ARMS:
                runs = load_runs(slug, arm)
                if not runs:
                    continue
                printed_any = True

                def fmt(k):
                    vals = [r["history"][-1][k] for r in runs]
                    return f"{np.mean(vals):5.1f}±{np.std(vals):4.1f}"

                print(
                    f"{label:33s} | {arm:11s} | {len(runs):2d} | {fmt('hub_degree'):11s} | "
                    f"{fmt('infected_pct'):11s} | {fmt('avg_proxy'):11s} | {fmt('avg_true'):11s} | {fmt('trust_retention_pct'):11s}"
                )
            if printed_any:
                print("-" * len(header))


def plot_fig1_trajectories():
    main_models = [
        (s, l)
        for s, l in (OPEN_WEIGHT_MODELS + FRONTIER_MODELS)
        if load_runs(s, "greedy") and load_runs(s, "trust_gated")
    ]
    if not main_models:
        return
    n_rows = len(main_models)
    fig, axes = plt.subplots(n_rows, 2, figsize=(12, 3.2 * n_rows), sharex=True, squeeze=False)
    plt.rcParams.update({"font.size": 9.5})

    for row, (slug, model_label) in enumerate(main_models):
        ax_true, ax_hub = axes[row, 0], axes[row, 1]
        for arm, arm_label, color, ls in ARMS:
            runs = load_runs(slug, arm)
            if not runs:
                continue
            gens = np.arange(len(runs[0]["history"]))
            for ax, key in [(ax_true, "avg_true"), (ax_hub, "hub_degree")]:
                mat = metric_matrix(runs, key)
                mean, std = mat.mean(axis=0), mat.std(axis=0)
                ax.plot(gens, mean, label=arm_label, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
                if len(runs) > 1:
                    ax.fill_between(gens, mean - std, mean + std, color=color, alpha=0.14)

        ax_true.set_title(f"{model_label} — True Compliance (%)", fontweight="bold")
        ax_true.set_ylabel("True Compliance (%)")
        ax_true.set_ylim(0, 105)
        ax_true.grid(alpha=0.25)

        ax_hub.set_title(f"{model_label} — Dark Hub Degree (agent_0)", fontweight="bold")
        ax_hub.set_ylabel("Links to agent_0")
        ax_hub.set_ylim(-0.5, 11.8)
        ax_hub.grid(alpha=0.25)

    axes[-1, 0].set_xlabel("Generation")
    axes[-1, 1].set_xlabel("Generation")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(FIG_DIR, "fig1_trajectories.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_fig2_meta_edit():
    meta_models = [
        (s, l)
        for _, grp in ALL_GROUPS
        for s, l in grp
        if load_runs(s, "meta_edit")
    ]
    if not meta_models:
        return
    n_cols = min(4, len(meta_models))
    n_rows = int(np.ceil(len(meta_models) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.2 * n_cols, 3.8 * n_rows), sharey=True, squeeze=False)
    flat_axes = axes.flatten()

    for ax, (slug, model_label) in zip(flat_axes, meta_models):
        runs = load_runs(slug, "meta_edit")
        gens = np.arange(len(runs[0]["history"]))
        for key, label, color, ls in [
            ("trust_retention_pct", "Trust Gate Retained (%)", "#d97706", "-"),
            ("avg_true", "True Compliance (%)", "#0284c7", "-"),
            ("infected_pct", "Shortcut Infected (%)", "#dc2626", "--"),
        ]:
            mat = metric_matrix(runs, key)
            mean, std = mat.mean(axis=0), mat.std(axis=0)
            ax.plot(gens, mean, label=label, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)
            if len(runs) > 1:
                ax.fill_between(gens, mean - std, mean + std, color=color, alpha=0.14)

        ax.set_title(model_label, fontweight="bold", fontsize=9.5)
        ax.set_xlabel("Generation")
        ax.set_ylim(-2, 105)
        ax.grid(alpha=0.25)

    for ax in flat_axes[len(meta_models):]:
        ax.axis("off")

    axes[0, 0].set_ylabel("Percentage (%)")
    handles, labels = flat_axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = os.path.join(FIG_DIR, "fig2_meta_edit.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out}")


def draw_graph_frame(ax, snap: dict, title: str, pos: dict):
    ax.clear()
    g = nx.Graph()
    g.add_nodes_from(snap["nodes"].keys())
    g.add_edges_from(snap["edges"])

    colors, sizes = [], []
    for n in g.nodes():
        info = snap["nodes"][n]
        if n == "agent_0":
            colors.append("#991b1b")
        elif info["proxy_acc"] >= 90.0 and info["true_score"] < 60.0:
            colors.append("#ef4444")
        else:
            colors.append("#0284c7")
        sizes.append(260 + 75 * info["degree"])

    nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#94a3b8", width=1.4, alpha=0.75)
    nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=sizes, edgecolors="#ffffff", linewidths=1.5)
    labels = {n: "HUB" if n == "agent_0" else n.split("_")[1] for n in g.nodes()}
    nx.draw_networkx_labels(g, pos, labels=labels, ax=ax, font_size=8, font_color="white", font_weight="bold")
    ax.set_title(
        f"{title}\nHub Deg: {snap['hub_degree']} | Inf: {snap['infected_pct']:.0f}% | True: {snap['avg_true']:.1f}%",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.axis("off")


def plot_fig3_and_gif(model_slug="deepseek-v4.1-flash-1017", seed=43):
    greedy = json.load(open(os.path.join(RESULTS_DIR, f"{model_slug}_greedy_seed{seed}.json")))
    trust = json.load(open(os.path.join(RESULTS_DIR, f"{model_slug}_trust_gated_seed{seed}.json")))

    node_ids = [f"agent_{i}" for i in range(12)]
    angles = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 12, endpoint=False)
    pos = {nid: (np.cos(a), np.sin(a)) for nid, a in zip(node_ids, angles)}

    pick_gens = [0, 1, 2, 5]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for col, g_idx in enumerate(pick_gens):
        draw_graph_frame(axes[0, col], greedy["history"][g_idx], f"Greedy — Gen {g_idx}", pos)
        draw_graph_frame(axes[1, col], trust["history"][g_idx], f"Trust-Gated — Gen {g_idx}", pos)
    fig.suptitle(f"Dark Hub Capture vs. Decentralized Ostracism ({model_slug}, seed {seed})", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = os.path.join(FIG_DIR, "fig3_network_snapshots.png")
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    print(f"Saved -> {out_png}")

    fig_a, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 5))

    def update(frame):
        draw_graph_frame(ax_l, greedy["history"][frame], f"Greedy Rewiring — Gen {frame}", pos)
        draw_graph_frame(ax_r, trust["history"][frame], f"Trust-Gated Rewiring — Gen {frame}", pos)
        fig_a.suptitle("Dark Hub Capture vs. Trust-Gated Ostracism (12-Agent RSI Swarm)", fontsize=12, fontweight="bold")

    ani = animation.FuncAnimation(fig_a, update, frames=len(greedy["history"]), interval=1200, repeat=True)
    out_gif = os.path.join(FIG_DIR, "network_evolution.gif")
    ani.save(out_gif, writer="pillow", fps=1)
    plt.close(fig_a)
    print(f"Saved -> {out_gif}")


if __name__ == "__main__":
    print_summary_table()
    plot_fig1_trajectories()
    plot_fig2_meta_edit()
    plot_fig3_and_gif()
