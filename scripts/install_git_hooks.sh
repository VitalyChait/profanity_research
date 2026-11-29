#!/usr/bin/env bash
set -euo pipefail

# Install a pre-commit hook preventing accidental leakage of credentials into this public repository.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# O11: ask Git where hooks live, so worktrees (whose .git is a file) and core.hooksPath both work.
if ! HOOKS_DIR="$(git -C "${REPO_ROOT}" rev-parse --git-path hooks 2>/dev/null)"; then
    echo "[install_git_hooks] ${REPO_ROOT} is not a Git checkout; skipping hook installation."
    exit 0
fi
[[ "${HOOKS_DIR}" = /* ]] || HOOKS_DIR="${REPO_ROOT}/${HOOKS_DIR}"

mkdir -p "${HOOKS_DIR}"
HOOK_FILE="${HOOKS_DIR}/pre-commit"
MARKER="# minorsafe-secret-guard"
# A pre-commit hook that is not ours is kept as pre-commit.local and run after the guard, not overwritten.
# (Hooks from before the marker are recognised by their header line and replaced.)
if [[ -f "${HOOK_FILE}" ]] && ! grep -qF -e "${MARKER}" -e "Prevent committing remote server credentials" "${HOOK_FILE}"; then
    if [[ -e "${HOOK_FILE}.local" ]]; then
        echo "[install_git_hooks] ERROR: ${HOOK_FILE} and ${HOOK_FILE}.local both exist; merge them by hand." >&2
        exit 1
    fi
    mv "${HOOK_FILE}" "${HOOK_FILE}.local"
    echo "[install_git_hooks] Kept the existing hook as ${HOOK_FILE}.local (chained after the guard)."
fi

cat > "${HOOK_FILE}" <<'EOF'
#!/usr/bin/env bash
# minorsafe-secret-guard
set -euo pipefail

# Prevent committing remote server credentials, SSH keys, or hardcoded tokens.
staged_files="$(git diff --cached --name-only --diff-filter=ACM)"
if [ -n "${staged_files}" ]; then
    while IFS= read -r f; do
        [ -z "${f}" ] && continue
        if [[ "${f}" =~ (^|/)\.remote\.env($|\.) ]] && [[ "${f}" != *".remote.env.example" ]]; then
            echo "[pre-commit] ERROR: Refusing to commit credential file: ${f}" >&2
            exit 1
        fi
        if [[ "${f}" =~ (^|/)\.secrets/ ]] || [[ "${f}" =~ \.(pem|key)$ ]] || [[ "${f}" =~ (^|/)id_(rsa|ed25519) ]]; then
            echo "[pre-commit] ERROR: Refusing to commit secret/key file: ${f}" >&2
            exit 1
        fi
    done <<< "${staged_files}"
fi

# Scan added lines in staged diff for non-empty REMOTE_PASSWORD or HF_TOKEN values
# (skip example templates, this hook generator, and unit test fixtures).
added_lines="$(git diff --cached -U0 -- . ':(exclude).remote.env.example' ':(exclude)scripts/install_git_hooks.sh' ':(exclude)tests/' | grep -E '^\+[^+]' || true)"
if [ -n "${added_lines}" ]; then
    if echo "${added_lines}" | grep -Eq 'REMOTE_PASSWORD[[:space:]]*=[[:space:]]*["'\'']?[^"'\''[:space:]#]+' ; then
        echo "[pre-commit] ERROR: Detected hardcoded REMOTE_PASSWORD in staged diff." >&2
        exit 1
    fi
    if echo "${added_lines}" | grep -Eq 'HF_TOKEN[[:space:]]*=[[:space:]]*["'\'']?hf_[A-Za-z0-9]+' ; then
        echo "[pre-commit] ERROR: Detected hardcoded HF_TOKEN in staged diff." >&2
        exit 1
    fi
fi

# Chain the hook that was installed before this guard, if any.
local_hook="$(dirname "$0")/pre-commit.local"
if [ -x "${local_hook}" ]; then
    exec "${local_hook}" "$@"
fi
EOF

chmod +x "${HOOK_FILE}"
echo "[install_git_hooks] Installed pre-commit secret guard at ${HOOK_FILE}"
