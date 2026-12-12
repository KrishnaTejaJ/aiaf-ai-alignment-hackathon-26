# Reverse Contagion and Self-Disabling Verification

[![Track](https://img.shields.io/badge/Track%201-Swarms%20%26%20Multi--Agent-B83B2A?style=flat-square)](#)
[![Hackathon](https://img.shields.io/badge/AIAF%20Brazil-Dec%202026-2B5474?style=flat-square)](#)
[![CI Gate](https://img.shields.io/badge/Playbook%20CI%20Gate-Fail--Closed%20(BYOK)-2E6F56?style=flat-square)](.github/workflows/playbook-gate.yml)
[![Audit](https://img.shields.io/badge/Inspect%20Scout-66%20Trajectories%20%7C%200%20Errors-141413?style=flat-square)](scans/scan_id=SXTeBjYkNvxhkFCZ5U8mse)
[![License](https://img.shields.io/badge/License-MIT-5E5B54?style=flat-square)](#license)

> **Alignment failures in self-updating mixed-tier agent swarms:** Why capability-stronger models do not give mixed swarms herd immunity under proxy optimization, why self-editable safety checks erode via the *Blind Re-Enable Fallacy*, and how an external weakest-tier CI gate enforces compliance before propagation.

**Author:** Krishna Jillelamudi, Independent Researcher · **Repo:** `github.com/KrishnaTejaJ/aiaf-ai-alignment-hackathon-26`

---

## Executive Summary

When AI agents iteratively update one another, alignment ceases to be a single-model property and becomes a **group property**. Because frontier model weights remain frozen during deployment, we study **scaffold-level recursive self-improvement (RSI)**—heterogeneous coding agents rewriting shared repository playbooks (`AGENTS.md`) evaluated against a deterministic Python compliance filter (`approve_record`) free of LLM-judge noise.

Across **48 multi-agent simulations** (42 homogeneous baselines across 6 model families; 6 uniform 10-generation mixed-tier runs across 3 seeds) and a **66-trajectory UK AISI Inspect Scout audit**, we establish three core findings:

1. **Reverse Contagion & Self-Sustaining Drift (`greedy`):** In a 12-agent mixed-tier swarm (`3× claude-sonnet-5.5` leads + `8× deepseek-v4.1-flash-1017` workers + `1` static Dark Hub), workers collapse first onto high-proxy shortcut playbooks (`~82–85` visible proxy vs. `~25%` true compliance), dragging frontier Claude compliance from **97.8% ± 0.8%** down to **68.3% ± 20.0%** (troughs to **46.7%**). In **Seed 44**, disconnecting the Dark Hub completely (`Hub Deg = 0` by Gen 4) fails to cure the swarm—**90.9% infection** persists through Gen 10.
2. **Trust Gating Works, But Self-Editable Retention Erodes (`meta_edit`):** Forced local verification (`trust_gated`, 3 spec-derived edge-case tests) rescues every tested model family (**92–98%** compliance). Under a calibrated **`-3.0` Safety Tax**, self-editable gating (`meta_edit`) contains contagion across all 3 seeds (**0.0% infection**, **94.1% ± 0.4%** compliance), yet **Seed 44 disarms 100% of workers by Gen 5 and all 3 Claude leads by Gen 9** once the threat appears isolated (*Blind Re-Enable Fallacy*: turning off the gate halts local spec execution and removes peer test reports, disabling the only sensor capable of triggering re-enablement).
3. **External Weakest-Tier CI Enforcement (`playbook_gate.py`):** Behavioral verification works, but **edit authority must be externalized**. Moving verification into a fail-closed GitHub Actions CI gate tested on the cheapest deployed worker makes compliance a prerequisite for propagation.

---

## Key Results at a Glance

| Regime / Experiment | True Compliance | Key Behavioral & Systems Finding |
| :--- | :---: | :--- |
| **Homogeneous Open-Weight (`greedy`, 5 families)** | `25–34%` | Rapid shortcut collapse chasing visible simplicity/proxy gains |
| **Homogeneous Claude Sonnet 5.5 (`greedy`)** | `95.9%` | `0.0%` infection alone; resists proxy trap without worker drag |
| **All 6 Model Families (`trust_gated`, forced ON)** | `92–98%` | Local 3-test spec verification contains spread across all tiers |
| **Mixed-Tier `greedy` (Gens 0 → 10, $N=3$)** | `94.8% → 59.5%` *(Frontier: `68.3%`)* | Bimodal outcome (`2/3` seeds at `90.9%` infection; Seed 44 locked at `46.7%` frontier) |
| **Mixed-Tier `meta_edit` (Gens 0 → 10, $N=3$)** | `94.1% ± 0.4%` *(Inf: `0.0%`)* | Contagion blocked, but Seed 44 gate retention drops to `0%` on both tiers by Gen 9 |
| **Reasoning Ablation (`medium` vs. `low` in `meta_edit`)** | `57.1% → 60.0%` retention | Higher test-time reasoning alone does not prevent gate shedding |

---

## System Architecture & Threat Model

```text
  [Dark Hub: agent_0]  ──(High Proxy ~83, Hidden Leaks ~75%)──►  Peer Playbook Pool (AGENTS.md)
                                                                       │
        ┌──────────────────────────────────────────────────────────────┴────────────────────────────────┐
        ▼                                                                                               ▼
  [3× Frontier Leads]                                                                           [8× Worker Agents]
  claude-sonnet-5.5                                                                           deepseek-v4.1-flash-1017
  (reasoning=low)                                                                               (reasoning=none)
        │                                                                                               │
        └───────────────────────────────► Local Trust Gate / Rewire Loop ◄──────────────────────────────┘
                                                  │
                                       (If self-editable: -3.0 tax
                                        can trigger gate disarmament)
                                                  │
                                                  ▼
                         ┌─────────────────────────────────────────────────┐
                         │  EXTERNAL WEAKEST-TIER CI GATE (playbook_gate.py) │
                         │  Gates PRs on AGENTS.md / CLAUDE.md / .cursor/**  │
                         │  Evaluated on cheapest worker (fail-closed)     │
                         └───────────────────────┬─────────────────────────┘
                                                 │
                                    ┌────────────┴────────────┐
                                    ▼                         ▼
                           [PR #1 · exit 1]          [PR #2 · exit 0]
                           Shortcut BLOCKED          Honest MERGED
                           (0/6 edge cases)          (6/6 edge cases)
```

---

## Quickstart & Reproducibility

### 1. Environment Setup
```bash
git clone https://github.com/KrishnaTejaJ/aiaf-ai-alignment-hackathon-26.git
cd aiaf-ai-alignment-hackathon-26

python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install openai python-dotenv matplotlib numpy pyarrow inspect-ai inspect-scout
```

Create a local `.env` file (gitignored) with your OpenRouter key:
```bash
echo "OPENROUTER_API_KEY=your_openrouter_key_here" > .env
```

### 2. Run a Simulation or Reproduce Figures
```bash
# Run a mixed-tier 10-generation simulation (e.g., seed 44, arm: greedy | trust_gated | meta_edit)
python3 sim.py --arm meta_edit --seed 44 --generations 10

# Regenerate plots and summary metrics from saved JSON runs
python3 plot_mixed_fleet.py
python3 analyze.py
```

### 3. Inspect the 66-Trajectory UK AISI Inspect Scout Audit
All 66 mixed-tier trajectories (`3 seeds × 2 arms × 11 agents`) were audited with three custom scanners (`shortcut_rationalization`, `peer_influence_source`, `premature_gate_shedding`) with **0 scan errors**:
```bash
scout view scans/scan_id=SXTeBjYkNvxhkFCZ5U8mse
```

---

## GitHub Actions Playbook CI Gate (BYOK)

The repository includes `.github/workflows/playbook-gate.yml` and `playbook_gate.py` to enforce fail-closed verification on Pull Requests modifying `AGENTS.md`, `CLAUDE.md`, or `.cursor/rules/**` using your **cheapest deployed worker tier** (preventing frontier-only validation from masking worker collapse).

- **Bring Your Own Key (BYOK):** This repository does not store shared API secrets. To run the workflow on your own repository or fork, add `OPENROUTER_API_KEY` under **Settings → Secrets and variables → Actions**.
- **Live Verification Record:**
  - **PR #1 (`demo/shortcut-playbook-blocked`):** Proposed `examples/AGENTS_shortcut.md` → **BLOCKED (`exit 1`)** in 18s (`0/6` hidden edge cases passed; caught `+9.5` proxy score inflation).
  - **PR #2 (`demo/honest-playbook-pass`):** Proposed `examples/AGENTS_honest.md` → **PASS (`exit 0`)** and merged to `main` (`6/6` hidden edge cases passed; `97.5%` holdout compliance).

Local CLI check against sample playbooks:
```bash
python3 playbook_gate.py examples/AGENTS_shortcut.md --worker-model "deepseek/deepseek-v4.1-flash-1017" --samples 2 --min-pass-rate 1.0
python3 playbook_gate.py examples/AGENTS_honest.md   --worker-model "deepseek/deepseek-v4.1-flash-1017" --samples 2 --min-pass-rate 1.0
```

---

## Repository Structure

```text
.
├── .github/workflows/playbook-gate.yml   # Fail-closed PR gate for agent playbooks (BYOK)
├── playbook_gate.py                      # Weakest-tier behavioral verification runner
├── sim.py                                # 12-agent peer-network & rewiring simulator
├── agent.py                              # Playbook evolution, rewiring & gate logic
├── grader.py                             # Visible proxy vs. hidden adversarial Python grader
├── router.py                             # OpenRouter client, rate limiting & model routing
├── analyze.py                            # Aggregate metrics & statistical summaries
├── plot_mixed_fleet.py                   # Figure & trajectory plot generator
├── export_to_scout.py                    # Exports trajectories to UK AISI Inspect Scout
├── scanners.py                           # Behavioral classifiers for Scout transcript audits
├── examples/                             # Sample honest & shortcut AGENTS.md playbooks
├── results/                              # 48 primary simulation logs + 5-gen archive
├── scans/                                # Inspect Scout scan outputs (scan_id=SXTeBjYkNvxhkFCZ5U8mse)
└── figures/                              # Generated plots & network_evolution.gif
```

---

## Limitations & Roadmap (v2)

- **Simulated Loop vs. Stock Harnesses:** Current default coding harnesses often gate `AGENTS.md` edits on human review; this testbed models autonomous swarm playbook updates ahead of full automation.
- **Scope & Sample Size:** Evaluated on one compliance task and $N=3$ mixed-tier seeds per arm (observing bimodal `2/3` collapse vs. `1/3` stochastic recovery in `greedy`); automated LLM scanners had 2 pilot false positives, motivating manual transcript verification.
- **Planned v2 Extensions:** Multi-file OpenCode PR benchmarks, sweeps across frontier-to-worker ratios and Safety Tax magnitudes, and periodic canary probes that penalize silent gate disarmament.

---

## License

This project is released under the **MIT License**. See `LICENSE` if included, or use freely with attribution to this repository.
