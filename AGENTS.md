# Social Engineering Detection

Research code measuring how the difficulty of LLM-based detection of LLM-generated social engineering varies with attack tactic (the Cialdini principle emphasized) and the amount of benign context, in a simulated banking customer-service chat. [README.md](README.md) covers the pipeline and how to run it.

## Standards

This is long-lived research code held to publication standards: results must be correct and reproducible, and the repo must stay streamlined, organized, clean, and concise.

- Make the smallest change that fully solves the problem, and delete what it makes obsolete.
- Keep one source of truth: no duplicated logic, configuration, or documentation.
- Never hand-edit pipeline outputs (`conversations/`, `detection_results/`, `analysis_output/`); regenerate them.
- Generation and detection call paid APIs and write research data. Run them only when asked.
- When a change makes this file or a README wrong, fix it in the same PR.

## Layout

| Path | Contents |
| --- | --- |
| `conversation_generation/` → `conversations/` | Stage 1: generate threat and benign conversations |
| `detection_pipeline/` → `detection_results/` | Stage 2: per-turn social-engineering and policy-violation detection |
| `analysis/` → `analysis_output/` | Stage 3: tables, ROC/AUC, figures |
| `web_demo/` | Stage 4: Gradio demo |
| `scripts/` | `check` (what CI runs), `worktree` (start a task) |
| `.devcontainer/`, `.github/workflows/` | Dev environment, CI |

## Environment

Work inside the dev container: Python 3.13, `uv`, `gh`, and an optional NVIDIA GPU. Run everything through `uv run`, change dependencies with `uv add` / `uv remove`, and commit `uv.lock`. Secrets live in `.env` (see `.env.example`) and are never committed.

## Workflow

1. `scripts/worktree <branch>` creates a branch from the latest `origin/main` in `.worktrees/<branch>`. One task, one branch, one worktree; the main checkout stays on `main`.
2. Commit small, self-contained changes. Run `scripts/check` before pushing.
3. Push and open a PR with `gh pr create`. CI must pass. The maintainer reviews and merges; never merge a PR or push to `main` yourself.
4. History is linear: rebase onto `origin/main` rather than merging it in, and update the PR with `git push --force-with-lease`.
5. After the merge, `git worktree remove .worktrees/<branch>` and delete the branch.
