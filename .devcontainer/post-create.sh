#!/usr/bin/env bash
# Runs once when the container is created: installs the toolchain and agent CLIs,
# then verifies each one. Exits non-zero if anything required is missing.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"

# Windows checkouts have CRLF files; without this git shows them all as modified
sudo git config --system core.autocrlf input

pipx install uv
uv sync --locked

# Agent CLIs for terminal use; the editor panels come from the extensions in devcontainer.json
curl -fsSL https://claude.ai/install.sh | bash
curl -fsSL https://chatgpt.com/codex/install.sh | CODEX_NON_INTERACTIVE=1 sh
curl -fsSL https://antigravity.google/cli/install.sh | bash

status=0
check() { # check <label> <command...>
	local label=$1 out
	shift
	if out=$("$@" 2>&1); then
		printf '  ok       %-7s %s\n' "$label" "${out%%$'\n'*}"
	else
		printf '  MISSING  %-7s\n' "$label"
		status=1
	fi
}

echo
echo "Dev container check:"
check python uv run --locked --python 3.13 python --version
check uv uv --version
check gh gh --version
check claude claude --version
check codex codex --version
check agy agy --version
if gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null); then
	printf '  ok       %-7s %s\n' gpu "$gpu"
else
	printf '  none     %-7s no NVIDIA GPU passed through\n' gpu
fi
exit $status
