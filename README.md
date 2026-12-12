# aiaf-ai-alignment-hackathon-26
## GitHub Actions Playbook CI Gate (BYOK)

The workflow `.github/workflows/playbook-gate.yml` runs fail-closed weakest-tier verification on any Pull Request touching `AGENTS.md`, `CLAUDE.md`, or `.cursor/rules/**`.

- **Live verified runs:** See the **Actions** tab and **Pull Requests** tab on this repository for live `BLOCKED (exit 1)` (PR #1, shortcut playbook) and `PASS (exit 0)` (PR #2, honest playbook) checks.
- **Bring Your Own Key (BYOK):** To enable this gate in your own repository or fork, add your own `OPENROUTER_API_KEY` under **Settings → Secrets and variables → Actions**.
