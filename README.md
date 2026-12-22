# Social Engineering Detection in Customer-Service Chat

A research project measuring how the difficulty of LLM-based detection of LLM-generated social engineering varies with attack tactic. The setting is a text-based banking customer-service chat. Threat conversations try to compromise confidentiality (eliciting non-public personal information) or integrity (improper account actions); benign conversations exercise the same surface forms without malicious intent.

Conversations vary along two main dimensions: the Cialdini principle the caller emphasizes (reciprocity, commitment/consistency, social proof, authority, liking, scarcity, unity) and the amount of benign context surrounding the request (minimal, moderate, heavy).

## Pipeline

Each stage reads the previous stage's output folder.

| Stage | Code | Output | What it does |
| --- | --- | --- | --- |
| 1. Generation | `conversation_generation/` | `conversations/` | Generates multi-turn threat and benign conversations from the Cartesian product of the prompt dimensions in `prompt_dimensions.json`. Structured outputs enforce per-turn ground-truth labels: Cialdini flags on caller turns, and improper disclosure, authentication, and account-action flags on representative turns. |
| 2. Detection | `detection_pipeline/` | `detection_results/` | Replays each conversation turn by turn through a social-engineering detector (caller turns) and a policy-violation detector (representative turns), each under three stances: high precision, high recall, and balanced. Each call returns a single `Y`/`N` token with log-probabilities, which give the scores for ROC analysis, and is timed. |
| 3. Analysis | `analysis/` | `analysis_output/` | Builds conversation-level and turn-level tables, then reports ROC/AUC by Cialdini emphasis and benign-context level, confusion matrices, detection timing relative to the first violation, and latency percentiles, as PNG, SVG, and xlsx. |
| 4. Demo | `web_demo/` | | A Gradio app that replays a stored conversation with its detection results, or generates and scores a new one live. |

Generation and detection are restartable: an interrupted run resumes where it stopped.

## Setup

The repository ships a [dev container](.devcontainer/devcontainer.json). Open the folder in VS Code and choose **Reopen in Container** to get Python 3.13, [`uv`](https://docs.astral.sh/uv/), the project dependencies, the GitHub CLI, and the Claude Code, Codex, and Antigravity coding agents. The container prints a check of each tool when it is created. An NVIDIA GPU on the host is passed through when Docker supports it.

Without the dev container, install `uv` and run `uv sync`.

Generation, detection, and the demo's live mode call the OpenAI API. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`.

## Running

```bash
# Demo, served at http://127.0.0.1:7860. Replaying stored conversations needs no API key.
uv run python web_demo/app.py

# Offline pipeline, in order. Stages 1 and 2 make paid API calls and write to the shipped data.
uv run jupyter notebook conversation_generation/run_generation.ipynb
uv run jupyter notebook detection_pipeline/detection_inference.ipynb
uv run jupyter notebook analysis/main_analysis.ipynb
```

## Contributing

Changes land through pull requests that pass CI and are merged by the maintainer; history on `main` is linear. `scripts/check` runs the same checks as CI. [AGENTS.md](AGENTS.md) is the full guide for contributors and coding agents.
