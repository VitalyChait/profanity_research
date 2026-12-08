#!/usr/bin/env bash
set -euo pipefail

# Automated remote GPU server workflow (designed for a server behind a University VPN).
# Reads gitignored credentials from .remote.env (override path via REMOTE_ENV_FILE).
#
# Usage:
#   bash scripts/remote.sh [--host lab1|lab2] <subcommand> [args...]
# Subcommands:
#   check | users                Verify VPN reachability, user activity (`w`/`ps`), GPU idle status, and exclusivity
#   setup-ssh-key                Generate (if needed) and install an SSH key onto the remote host
#   sync                         Rsync code/configs to REMOTE_DIR (never uploads .remote.env or secrets). Uses
#                                --delete, so REMOTE_DIR must be a dedicated project folder (marker guard, O2)
#   setup                        Sync repo, bootstrap .venv + GPU deps, and run remote preflight
#   preflight [profile]          Run `minorsafe preflight` on the remote host
#   download [profile] [a,b]     Download the profile's models (or only aliases a,b) with the staged HF token
#   test-all [profile] [flags]   Sync and execute full local/GPU verification suite (`run_all_tests.sh`)
#   autopilot [profile] [flags]  Sync, validate setup/preflight/HF gates, then launch full unattended sequence in background
#   run <phase> [profile] [--detach] [--no-sync]
#                                phase may also be comparison_<dev|test|ext|crosscheck|latency|trainseed|unseen|v4dev|v4test|v4mock|v4latency|v4steerablation|v4lorascale|v4loramoderate|v4loradpo|v4tunedfull|v4age15gap|v4age15confirm|v4age15alt>[_<model>]
#                                (scripts/run_comparison.sh); COMPARISON_MODELS=a,b,c sets the backbones of a single-GPU run;
#                                with COMPARISON_GPUS=0,1, an even number of backbones runs as consecutive pairs
#                                Sync and execute a phase, or use the deployed checkout with --no-sync
#   stop                         Stop MinorSafe tmux sessions/processes running inside REMOTE_DIR and clear locks
#                                (other folders' runs and unrelated vLLM workers are never touched)
#   reset [--wipe-data]          Stop remote jobs and wipe stale runs/tomography/pilot. data/processed (the frozen
#                                corpus) and results/artifacts are kept unless --wipe-data is given
#
# Safety rules live in scripts/remote_lib.sh (O2): path validation, the .minorsafe_project marker,
# owned-process matching and the duplicate-launch check.
#   status                       Show remote live status, autopilot state, GPU utilization, and log tail
#   logs                         Stream remote results/logs/latest.log
#   exec '<command>'             Run a command inside REMOTE_DIR without syncing (STAGE_HF_TOKEN=1 stages HF_TOKEN;
#                                STAGE_MISTRAL_KEY=1 also stages MISTRAL_KEY, for a judge served by the Mistral API)
#   pull                         Rsync results/ back from the remote server (excluding weights)
#   pull-artifacts [root]        Rsync every artifact store under results/ (or results/<root>/artifacts) back,
#                                including adapter/guard/steering weights (A2)
#   pull-data                    Copy the remote corpus (data/processed: parquets + build_meta.json) to local
#                                data/processed, so the frozen corpus also exists off the server
#   archive-to-lab2              Rsync local data/processed/ & results/ to REMOTE_ARCHIVE_DIR_LAB2 and verify SHA-256
#   lab1-to-lab2 [--restore] <path>...
#                                Copy paths under the lab1 home straight to lab2 (REMOTE_ARCHIVE_DIR_LAB2/lab1_home/),
#                                then verify every file by checksum; --restore copies them back to lab1. Uses lab2's
#                                SSH key through a temporary agent forwarded for that one connection (no key on lab1)
#
# Set DRY_RUN=1 to print commands without connecting to the server.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

REMOTE_TARGET_HOST="${REMOTE_TARGET_HOST:-lab1}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --host)
            if [[ $# -lt 2 ]]; then
                echo "[remote] ERROR: --host requires a value (lab1 or lab2)." >&2
                exit 1
            fi
            REMOTE_TARGET_HOST="$2"
            shift 2
            ;;
        --host=*)
            REMOTE_TARGET_HOST="${1#--host=}"
            shift
            ;;
        *)
            break
            ;;
    esac
done

case "${REMOTE_TARGET_HOST}" in
    lab1|lab2) ;;
    *)
        echo "[remote] ERROR: Invalid --host '${REMOTE_TARGET_HOST}' (expected lab1 or lab2)." >&2
        exit 1
        ;;
esac

SUBCMD="${1:-}"
if [[ -z "${SUBCMD}" ]]; then
    echo "Usage: bash scripts/remote.sh [--host lab1|lab2] {check|setup-ssh-key|sync|setup|preflight|check-gates|download|run|status|logs|pull|pull-artifacts|pull-data|archive-to-lab2|lab1-to-lab2} ..." >&2
    exit 1
fi
shift
if [[ "${SUBCMD}" == "archive-to-lab2" ]]; then
    REMOTE_TARGET_HOST="lab2"
fi

ENV_FILE="${REMOTE_ENV_FILE:-${REPO_ROOT}/.remote.env}"
if [[ -n "${REMOTE_ENV_FILE:-}" ]] && [[ ! -f "${ENV_FILE}" ]]; then
    echo "[remote] ERROR: REMOTE_ENV_FILE does not exist: ${ENV_FILE}" >&2
    exit 1
fi

# Guard public repository against leaking credentials.
if command -v git >/dev/null 2>&1 && [[ -d "${REPO_ROOT}/.git" ]]; then
    if ! git -C "${REPO_ROOT}" check-ignore -q .remote.env; then
        echo "[remote] ERROR: .remote.env is NOT gitignored! Aborting to protect public repo." >&2
        exit 1
    fi
    if git -C "${REPO_ROOT}" ls-files --error-unmatch .remote.env >/dev/null 2>&1; then
        echo "[remote] ERROR: .remote.env is tracked in git! Run: git rm --cached .remote.env" >&2
        exit 1
    fi
fi

CLI_OVERRIDES=()
# REMOTE_DIR lets a second checkout (e.g. a publication branch) live beside the main one; the path and marker
# guards below still apply to it.
for _var in REQUIRE_EXCLUSIVE MAX_IDLE_GPU_MEM_MB MAX_IDLE_GPU_UTIL_PCT REMOTE_PROFILE VPN_CHECK_TIMEOUT COMPARISON_GPUS \
    COMPARISON_TAG COMPARISON_COUNT COMPARISON_SEED COMPARISON_MODELS MINORSAFE_GPU_LOCK_DIR REMOTE_DIR \
    CUDA_VISIBLE_DEVICES HF_HOME; do
    if [[ -n "${!_var+set}" ]]; then
        CLI_OVERRIDES+=("${_var}=${!_var}")
    fi
done

if [[ -f "${ENV_FILE}" ]]; then
    # Run settings given on the command line (e.g. `REQUIRE_EXCLUSIVE=0 bash scripts/remote.sh run ...`) win over
    # .remote.env. Sourcing the file used to overwrite them silently. Host and credentials always come from the file.
    chmod 600 "${ENV_FILE}" 2>/dev/null || true
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
elif [[ "${DRY_RUN:-0}" != "1" ]] && [[ -z "${REMOTE_HOST:-}" ]] && [[ "${REMOTE_TARGET_HOST}" != "lab2" ]]; then
    echo "[remote] ERROR: Missing ${ENV_FILE}. Run: cp .remote.env.example .remote.env && chmod 600 .remote.env" >&2
    exit 1
fi

if [[ "${REMOTE_TARGET_HOST}" == "lab2" ]]; then
    if [[ -z "${REMOTE_HOST_LAB2:-}" ]]; then
        echo "[remote] ERROR: --host lab2 / archive-to-lab2 requires REMOTE_HOST_LAB2 to be set." >&2
        exit 1
    fi
    REMOTE_HOST="${REMOTE_HOST_LAB2}"
    REMOTE_PORT="${REMOTE_PORT_LAB2:-22}"
    REMOTE_USER="${REMOTE_USER_LAB2:-${REMOTE_USER:-vitaly}}"
    if [[ -n "${REMOTE_HOME_LAB2:-}" ]]; then
        REMOTE_HOME="${REMOTE_HOME_LAB2}"
    elif [[ "${REMOTE_USER}" == "root" ]]; then
        REMOTE_HOME="/root"
    else
        REMOTE_HOME="/home/${REMOTE_USER}"
    fi
    REMOTE_SSH_KEY="${REMOTE_SSH_KEY_LAB2:-${REMOTE_SSH_KEY:-}}"
    REMOTE_PASSWORD="${REMOTE_PASSWORD_LAB2:-}"
    REMOTE_PASSWORD_FILE="${REMOTE_PASSWORD_FILE_LAB2:-}"
    REMOTE_DIR="${REMOTE_DIR_LAB2:-${REMOTE_HOME}/profanity_research}"
    REMOTE_PROFILE="${REMOTE_PROFILE_LAB2:-gpu_gb10}"
    HF_HOME="${HF_HOME_LAB2:-${REMOTE_HOME}/.cache/huggingface}"
fi

for _kv in ${CLI_OVERRIDES[@]+"${CLI_OVERRIDES[@]}"}; do
    export "${_kv?}"
    echo "[remote] Using ${_kv} from the command line (overrides ${ENV_FILE##*/})." >&2
done

REMOTE_HOST="${REMOTE_HOST:-gpu-server.university.edu}"
REMOTE_PORT="${REMOTE_PORT:-22}"
REMOTE_USER="${REMOTE_USER:-std-ai}"
if [[ -z "${REMOTE_HOME:-}" ]]; then
    if [[ "${REMOTE_USER}" == "root" ]]; then
        REMOTE_HOME="/root"
    else
        REMOTE_HOME="/home/${REMOTE_USER}"
    fi
fi
REMOTE_DIR="${REMOTE_DIR:-${REMOTE_HOME}/profanity_research}"
# shellcheck source=scripts/remote_lib.sh
source "${REPO_ROOT}/scripts/remote_lib.sh"
ms_check_dir_path "${REMOTE_DIR}" "${REMOTE_HOME}" || exit 1
REMOTE_DIR="${REMOTE_DIR%/}"
# Remote copy of the safety helpers, comment lines stripped, prepended to remote commands that need them.
REMOTE_LIB="$(grep -v '^[[:space:]]*#' "${REPO_ROOT}/scripts/remote_lib.sh")"
HF_HOME="${HF_HOME:-${REMOTE_HOME}/.cache/huggingface}"
REMOTE_PROFILE="${REMOTE_PROFILE:-auto}"
VPN_CHECK_TIMEOUT="${VPN_CHECK_TIMEOUT:-5}"
REQUIRE_EXCLUSIVE="${REQUIRE_EXCLUSIVE:-1}"
MAX_IDLE_GPU_MEM_MB="${MAX_IDLE_GPU_MEM_MB:-500}"
MAX_IDLE_GPU_UTIL_PCT="${MAX_IDLE_GPU_UTIL_PCT:-10}"
REMOTE_TARGET="${REMOTE_USER}@${REMOTE_HOST}"

# Build SSH & rsync transport arrays.
SSH_OPTS=(
    -p "${REMOTE_PORT}"
    -o "ConnectTimeout=${VPN_CHECK_TIMEOUT}"
    -o StrictHostKeyChecking=accept-new
    -o ServerAliveInterval=30
    -o ServerAliveCountMax=4
)
if [[ -n "${REMOTE_SSH_KEY:-}" ]] && [[ -f "${REMOTE_SSH_KEY}" ]]; then
    SSH_OPTS+=(-i "${REMOTE_SSH_KEY}")
fi

RSYNC_SSH="ssh -p ${REMOTE_PORT} -o ConnectTimeout=${VPN_CHECK_TIMEOUT} -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=4"
if [[ -n "${REMOTE_SSH_KEY:-}" ]] && [[ -f "${REMOTE_SSH_KEY}" ]]; then
    printf -v _remote_ssh_key_q '%q' "${REMOTE_SSH_KEY}"
    RSYNC_SSH+=" -i ${_remote_ssh_key_q}"
fi

_REMOTE_CLEANUP_FILES=()
# O12: each launch stages HF_TOKEN in its own owner-only file, named by this ID, so concurrent launches never
# read or delete each other's credentials. The remote job deletes the file when it reads it.
HF_STAGE_ID="$(date +%s%N 2>/dev/null || date +%s).$$"
HF_STAGE_FILE="~/.cache/minorsafe/.hf_token.${HF_STAGE_ID}.env"
_HF_STAGED=0
_REMOTE_TERM_CODE=""
cleanup_remote() {
    local status="${_REMOTE_TERM_CODE:-$?}"
    local f
    for f in "${_REMOTE_CLEANUP_FILES[@]:-}"; do
        [[ -n "${f}" && -f "${f}" ]] && rm -f "${f}" || true
    done
    # The temporary agent lab1-to-lab2 starts never outlives this script.
    if [[ -n "${_TMP_AGENT_PID:-}" ]]; then
        kill "${_TMP_AGENT_PID}" >/dev/null 2>&1 || true
    fi
    # A launch that failed after staging leaves no credential behind (a successful one hands it to the job,
    # which may not have read it yet, so it is left alone).
    if [[ "${status}" != "0" && "${_HF_STAGED}" == "1" ]]; then
        "${AUTH_PREFIX[@]}" ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" "rm -f ${HF_STAGE_FILE}" >/dev/null 2>&1 || true
    fi
}
on_signal_remote() {
    _REMOTE_TERM_CODE="$1"
    exit "$1"
}
trap cleanup_remote EXIT
trap 'on_signal_remote 130' INT
trap 'on_signal_remote 143' TERM

AUTH_PREFIX=()
_HAS_PASSWORD=0
if [[ -n "${REMOTE_PASSWORD:-}" ]]; then
    export SSHPASS="${REMOTE_PASSWORD}"
    _HAS_PASSWORD=1
elif [[ -n "${REMOTE_PASSWORD_FILE:-}" ]]; then
    if [[ -f "${REMOTE_PASSWORD_FILE}" ]]; then
        export SSHPASS
        SSHPASS="$(cat "${REMOTE_PASSWORD_FILE}")"
        _HAS_PASSWORD=1
    elif [[ "${DRY_RUN:-0}" != "1" ]]; then
        echo "[remote] ERROR: REMOTE_PASSWORD_FILE does not exist: ${REMOTE_PASSWORD_FILE}" >&2
        exit 1
    fi
fi

if [[ "${_HAS_PASSWORD}" == "1" ]]; then
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        AUTH_PREFIX=()
    elif command -v sshpass >/dev/null 2>&1; then
        AUTH_PREFIX=(sshpass -e)
    else
        # OpenSSH >= 8.4 built-in non-interactive password prompt (no external sshpass required)
        _ASKPASS_SCRIPT="$(mktemp)"
        _REMOTE_CLEANUP_FILES+=("${_ASKPASS_SCRIPT}")
        cat > "${_ASKPASS_SCRIPT}" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "${SSHPASS:-}"
EOF
        chmod 700 "${_ASKPASS_SCRIPT}"
        export SSH_ASKPASS="${_ASKPASS_SCRIPT}"
        export SSH_ASKPASS_REQUIRE="force"
        export DISPLAY="${DISPLAY:-minorsafe:0}"
        AUTH_PREFIX=()
    fi
fi

check_vpn_reachable() {
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "[remote] DRY_RUN: tcp check ${REMOTE_HOST}:${REMOTE_PORT} (timeout=${VPN_CHECK_TIMEOUT}s)"
        return 0
    fi
    if ! python3 -c "import socket, sys; s = socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=float(sys.argv[3])); s.close()" "${REMOTE_HOST}" "${REMOTE_PORT}" "${VPN_CHECK_TIMEOUT}" 2>/dev/null; then
        echo "[remote] ERROR: Cannot reach ${REMOTE_HOST}:${REMOTE_PORT} (timeout ${VPN_CHECK_TIMEOUT}s). Ensure the University VPN is connected and REMOTE_HOST/REMOTE_PORT in .remote.env are correct." >&2
        exit 1
    fi
}

run_ssh() {
    local remote_cmd="$1"
    local cmd=("${AUTH_PREFIX[@]}" ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" "${remote_cmd}")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        printf '[remote] DRY_RUN: '
        printf '%q ' "${cmd[@]}"
        echo
        return 0
    fi
    check_vpn_reachable
    "${cmd[@]}"
}

# Record which commit is being synced, and whether the tree has local changes: the remote copy has no .git,
# so builds and runs read this stamp instead (D7, src/minorsafe/utils.py:source_tree).
write_source_stamp() {
    local sha n dirty
    sha="$(git -C "${REPO_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
    if n="$(git -C "${REPO_ROOT}" status --porcelain 2>/dev/null | wc -l | tr -d '[:space:]')"; then
        dirty=$([[ "${n}" == "0" ]] && echo false || echo true)
    else
        n=null
        dirty=null
    fi
    [[ "${sha}" == "unknown" ]] && { n=null; dirty=null; }
    # The confirmatory v4 grid starts only from code at or after the preregistration tag (minorsafe.prereg).
    local prereg=null tag_sha
    if tag_sha="$(git -C "${REPO_ROOT}" rev-parse --verify --quiet 'v4-prereg^{commit}' 2>/dev/null)" \
        && git -C "${REPO_ROOT}" merge-base --is-ancestor "${tag_sha}" HEAD 2>/dev/null; then
        prereg="\"${tag_sha}\""
    fi
    printf '{"git_sha": "%s", "dirty": %s, "dirty_paths": %s, "v4_prereg": %s, "synced_at": "%s"}\n' \
        "${sha}" "${dirty}" "${n}" "${prereg}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"${REPO_ROOT}/.minorsafe_source.json"
    if [[ "${dirty}" != "false" ]]; then
        echo "[remote] Note: syncing ${sha:0:8} with ${n} uncommitted path(s); a build from it cannot be the frozen corpus." >&2
    fi
}

run_rsync_push() {
    # The heavy folders and .git are excluded without a trailing slash, so each pattern also matches a symlink or
    # file of the same name. With "/.venv/" a worktree whose .venv and data are symlinks had --delete replace lab2's
    # environment and corpus copy with dangling links, and with "/.git/" the worktree's .git file (a "gitdir:"
    # pointer) reached the remotes, where git then failed and the credential check refused to launch
    # (2026-12-01). Excluded paths are never deleted on the remote.
    local cmd=(
        "${AUTH_PREFIX[@]}" rsync -az --delete
        -e "${RSYNC_SSH}"
        --exclude=/.git
        --exclude=/.venv
        --exclude=/.uv
        --exclude=/.cache
        --exclude=.remote.env
        --exclude='.remote.env.*'
        --exclude=.secrets/
        --exclude='*.pem'
        --exclude='*.key'
        --exclude='id_ed25519*'
        --exclude='id_rsa*'
        --exclude=.minorsafe.lock
        --exclude=.minorsafe.locks
        --exclude=/.minorsafe_project
        --exclude=/data
        --exclude=/results
        --exclude=/models_cache
        --exclude=__pycache__/
        --exclude=.pytest_cache/
        --exclude=.ruff_cache/
        "${REPO_ROOT}/" "${REMOTE_TARGET}:${REMOTE_DIR}/"
    )
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "[remote] DRY_RUN: source stamp .minorsafe_source.json (commit and local changes)"
        echo "[remote] DRY_RUN: project-folder guard (adopt) on ${REMOTE_DIR}"
        printf '[remote] DRY_RUN: '
        printf '%q ' "${cmd[@]}"
        echo
        return 0
    fi
    check_vpn_reachable
    write_source_stamp
    # rsync --delete only into a folder that is (or becomes) a marked MinorSafe project folder (O2).
    "${AUTH_PREFIX[@]}" ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" \
        "${REMOTE_LIB}"$'\n'"ms_project_guard '${REMOTE_DIR}' adopt"
    "${cmd[@]}"
}

pull_remote_logs() {
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        return 0
    fi
    mkdir -p "${REPO_ROOT}/results/logs"
    "${AUTH_PREFIX[@]}" rsync -az -e "${RSYNC_SSH}" \
        "${REMOTE_TARGET}:${REMOTE_DIR}/results/logs/" \
        "${REPO_ROOT}/results/logs/" >/dev/null 2>&1 || true
}

# Build safe remote env exports without passing secrets on any remote command line (H7)
remote_env_prefix() {
    local prof="${1:-${REMOTE_PROFILE:-auto}}"
    local dual="${2:-0}" no_sync="${3:-0}"
    local parts="export PYTHONNOUSERSITE=1 UV_NO_MODIFY_PATH=1 TOKENIZERS_PARALLELISM=false"
    local vis_gpus="${CUDA_VISIBLE_DEVICES:-${REMOTE_CUDA_VISIBLE_DEVICES:-}}"
    if [[ "${dual}" == "0" && -z "${vis_gpus}" && -f "${REPO_ROOT}/configs/hardware/${prof}.yaml" ]]; then
        vis_gpus="$(sed -n 's/^cuda_visible_devices:[[:space:]]*["'\'']*\([^"'\''# ]*\).*/\1/p' "${REPO_ROOT}/configs/hardware/${prof}.yaml" | head -n 1)"
    fi
    if [[ -n "${vis_gpus}" ]]; then
        parts+=" CUDA_VISIBLE_DEVICES=$(printf '%q' "${vis_gpus}")"
    fi
    if [[ -n "${HF_HOME:-}" ]]; then
        parts+=" HF_HOME=$(printf '%q' "${HF_HOME}")"
    fi
    if [[ -n "${MINORSAFE_GPU_LOCK_DIR:-}" ]]; then
        parts+=" MINORSAFE_GPU_LOCK_DIR=$(printf '%q' "${MINORSAFE_GPU_LOCK_DIR}")"
    fi
    if [[ "${REQUIRE_EXCLUSIVE}" == "0" ]]; then
        parts+=" MINORSAFE_ALLOW_BUSY=1"
    fi
    if [[ "${no_sync}" == "0" && -n "${HF_TOKEN:-}" ]]; then
        # O12: read this launch's own staging file once and delete it; a missing file is an error, not a
        # silent run without the credential.
        parts+="; if [ -f ${HF_STAGE_FILE} ]; then . ${HF_STAGE_FILE} && rm -f ${HF_STAGE_FILE}; else"
        parts+=" echo '[remote] ERROR: staged HF_TOKEN (${HF_STAGE_FILE}) is missing; relaunch to stage it again.' >&2;"
        parts+=" exit 1; fi"
    fi
    echo "${parts};"
}

_stage_mistral_key() {
    [[ "${STAGE_MISTRAL_KEY:-0}" == "1" && -n "${MISTRAL_KEY:-}" ]]
}

_staged_env() {
    # The credentials one launch hands over: HF_TOKEN, and MISTRAL_KEY only when STAGE_MISTRAL_KEY=1.
    if [[ -n "${HF_TOKEN:-}" ]]; then printf 'export HF_TOKEN=%q\n' "${HF_TOKEN}"; fi
    if _stage_mistral_key; then printf 'export MISTRAL_KEY=%q\n' "${MISTRAL_KEY}"; fi
    return 0
}

stage_remote_hf_token() {
    if [[ -z "${HF_TOKEN:-}" ]] && ! _stage_mistral_key; then
        return 0
    fi
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
        local names="HF_TOKEN=***"
        if [[ -z "${HF_TOKEN:-}" ]]; then names=""; fi
        if _stage_mistral_key; then names="${names:+${names} }MISTRAL_KEY=***"; fi
        echo "[remote] DRY_RUN: stage ${names} over ssh stdin to ${HF_STAGE_FILE}"
        return 0
    fi
    check_vpn_reachable
    # Owner-only file per launch; files left by interrupted launches over an hour ago, and the old shared
    # name, are removed first.
    _staged_env | \
        "${AUTH_PREFIX[@]}" ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" \
        "umask 077 && mkdir -p ~/.cache/minorsafe && rm -f ~/.cache/minorsafe/.hf_token.env && find ~/.cache/minorsafe -maxdepth 1 -name '.hf_token.*.env' -mmin +60 -delete 2>/dev/null; cat > ${HF_STAGE_FILE}"
    _HF_STAGED=1
}

_remote_stop_cmd() {
    # Only processes and tmux sessions running inside REMOTE_DIR are stopped (O2).
    printf '%s\nset +e\nms_stop %q\n' "${REMOTE_LIB}" "${REMOTE_DIR}"
}

case "${SUBCMD}" in
    info)
        # Inspect full disk mounts, RAM, CPU cores, OS, CUDA/uv/tmux, and HF cache on remote host.
        REMOTE_INFO_SCRIPT="$(cat <<EOF
echo "=== Host ==="
hostname && uname -a && (cat /etc/os-release | grep PRETTY_NAME || true)
echo "=== CPU & RAM ==="
nproc && free -h
echo "=== Disks (df -h) ==="
df -h -x tmpfs -x devtmpfs -x squashfs 2>/dev/null || df -h
echo "=== Large extra dirs (/mnt /data /scratch /opt /home) ==="
ls -ld /mnt /data /scratch /local /home/* 2>/dev/null || true
echo "=== GPUs ==="
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,driver_version --format=csv,noheader 2>/dev/null || true
echo "=== Toolchain ==="
which python3 uv tmux git nvcc nvidia-smi 2>/dev/null || true
(nvcc --version 2>/dev/null | tail -n 2) || true
echo "=== Repo & HF Cache ==="
ls -ld '${REMOTE_DIR}' '${HF_HOME}' 2>/dev/null || true
du -sh '${REMOTE_DIR}' '${HF_HOME}' 2>/dev/null || true
EOF
)"
        run_ssh "${REMOTE_INFO_SCRIPT}"
        ;;

    check|users|who)
        # Validate VPN connectivity, active users (`w` + `ps`), GPU utilization/processes, and disk space.
        REMOTE_CHECK_SCRIPT="$(cat <<EOF
echo "Host: \$(hostname) | User: \$(whoami) | Date: \$(date -Iseconds)"
echo "--- Disk ---"
df -h "\$( [ -d '${REMOTE_DIR}' ] && echo '${REMOTE_DIR}' || echo / )" | tail -n 1
echo "--- Active sessions (w) ---"
W_OUT="\$(w 2>/dev/null || who -u 2>/dev/null || who 2>/dev/null || true)"
echo "\${W_OUT:-<none>}"
WHO_OUT="\$(who -u 2>/dev/null || who 2>/dev/null || true)"
CANDIDATE_USERS="\$(echo "\${WHO_OUT}" | awk -v me="\$(whoami)" 'NF>0 && \$1!=me {print \$1}' | sort -u)"
ACTIVE_OTHER_USERS=""
IDLE_OTHER_USERS=""
if [[ -n "\${CANDIDATE_USERS}" ]]; then
    echo "--- Other users' processes (top CPU) ---"
    for u in \${CANDIDATE_USERS}; do
        ps -u "\${u}" -o user=,pid=,pcpu=,pmem=,etime=,comm=,args= --sort=-pcpu 2>/dev/null | head -n 8 || true
        HIGH_CPU="\$(ps -u "\${u}" -o pcpu= 2>/dev/null | awk '\$1+0 >= 5.0 {c++} END {print c+0}')"
        COMP_PROC="\$(ps -u "\${u}" -o pcpu=,comm=,args= 2>/dev/null | awk 'tolower(\$0) ~ /(python|pytest|vllm|torchrun|jupyter|ollama|nvcc|minorsafe)/ && \$1+0 >= 1.0 {c++} END {print c+0}')"
        ACTIVE_PTS="\$(echo "\${WHO_OUT}" | awk -v u="\${u}" '\$1==u && \$2 ~ /^pts\\// && (\$5 == "." || \$5 ~ /^00:/) {c++} END {print c+0}')"
        if [[ "\${HIGH_CPU}" -gt 0 ]] || [[ "\${COMP_PROC}" -gt 0 ]] || [[ "\${ACTIVE_PTS}" -gt 0 ]]; then
            ACTIVE_OTHER_USERS="\${ACTIVE_OTHER_USERS:+\${ACTIVE_OTHER_USERS} }\${u}"
        else
            IDLE_OTHER_USERS="\${IDLE_OTHER_USERS:+\${IDLE_OTHER_USERS} }\${u}"
        fi
    done
fi
echo "--- GPUs ---"
BUSY=0
if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_INFO_OUT="\$(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader || true)"
    echo "\${GPU_INFO_OUT}"
    if [[ "\${GPU_INFO_OUT}" == *"N/A"* ]]; then
        echo "--- Unified Memory (free -h) ---"
        free -h | head -n 2
    fi
    APPS="\$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits || true)"
    echo "Compute apps: \${APPS:-<none>}"
    if [[ -n "\${APPS}" ]] && [[ "\${APPS}" != *"No running"* ]] && [[ "\${APPS}" != *"Not Supported"* ]]; then
        BUSY=1
    fi
    while IFS=, read -r _idx _name mem_used _mem_tot util _temp; do
        mem_used="\$(echo "\${mem_used:-0}" | tr -cd '0-9')"
        util="\$(echo "\${util:-0}" | tr -cd '0-9')"
        mem_used="\${mem_used:-0}"
        util="\${util:-0}"
        if [[ "\${mem_used}" -gt "${MAX_IDLE_GPU_MEM_MB}" ]] || [[ "\${util}" -gt "${MAX_IDLE_GPU_UTIL_PCT}" ]]; then
            BUSY=1
        fi
    done < <(nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
else
    echo "nvidia-smi not found"
fi
if [[ -n "\${IDLE_OTHER_USERS}" ]]; then
    echo "[WARN] Idle login session(s) detected (\${IDLE_OTHER_USERS}) — 0 active CPU/GPU tasks; continuing."
fi
if [[ "${REQUIRE_EXCLUSIVE}" == "1" ]]; then
    if [[ -n "\${ACTIVE_OTHER_USERS}" ]]; then
        echo "ERROR: Active user(s) on server: \${ACTIVE_OTHER_USERS}" >&2
        exit 2
    fi
    if [[ "\${BUSY}" == "1" ]]; then
        echo "ERROR: GPU is currently in use (active compute apps or exceeds idle threshold)." >&2
        exit 2
    fi
fi
echo "Server exclusivity check PASSED."
EOF
)"
        run_ssh "${REMOTE_CHECK_SCRIPT}"
        ;;

    setup-ssh-key)
        KEY_PATH="${REMOTE_SSH_KEY:-${HOME}/.ssh/id_ed25519_minorsafe}"
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            echo "[remote] DRY_RUN: ensure key ${KEY_PATH} and install ${KEY_PATH}.pub into ${REMOTE_TARGET}:~/.ssh/authorized_keys"
            exit 0
        fi
        check_vpn_reachable
        if [[ ! -f "${KEY_PATH}" ]]; then
            mkdir -p "$(dirname "${KEY_PATH}")"
            chmod 700 "$(dirname "${KEY_PATH}")"
            ssh-keygen -t ed25519 -f "${KEY_PATH}" -N "" -C "minorsafe@$(hostname)"
        fi
        PUB_KEY="$(cat "${KEY_PATH}.pub" 2>/dev/null || ssh-keygen -y -f "${KEY_PATH}")"
        KEY_SSH_OPTS=("${SSH_OPTS[@]}" -i "${KEY_PATH}")
        "${AUTH_PREFIX[@]}" ssh "${KEY_SSH_OPTS[@]}" "${REMOTE_TARGET}" \
            "mkdir -p ~/.ssh && chmod 700 ~/.ssh && touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && (grep -qxF $(printf '%q' "${PUB_KEY}") ~/.ssh/authorized_keys || printf '%s\n' $(printf '%q' "${PUB_KEY}") >> ~/.ssh/authorized_keys)"
        echo "[remote] Installed SSH public key ${KEY_PATH}.pub on ${REMOTE_TARGET}"
        env -u SSH_ASKPASS -u SSH_ASKPASS_REQUIRE -u SSHPASS ssh -o BatchMode=yes "${KEY_SSH_OPTS[@]}" "${REMOTE_TARGET}" \
            "echo '[remote] Passwordless SSH key auth verified on '\$(hostname)"
        ;;

    sync)
        run_rsync_push
        ;;

    setup)
        PROF="${1:-${REMOTE_PROFILE}}"
        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        set +e
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && bash scripts/setup_server.sh && .venv/bin/python -m minorsafe.cli preflight --hardware '${PROF}'$( [[ "${REQUIRE_EXCLUSIVE}" == "0" ]] && echo ' --allow-busy' || true )"
        RC=$?
        set -e
        if [[ "${RC}" -ne 0 ]]; then
            echo "[remote] Remote command exited with status ${RC}; auto-pulling remote results/logs/ to ${REPO_ROOT}/results/logs/ ..." >&2
            pull_remote_logs
            exit "${RC}"
        fi
        ;;

    preflight)
        PROF="${1:-${REMOTE_PROFILE}}"
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        ALLOW_FLAG=""
        if [[ "${REQUIRE_EXCLUSIVE}" == "0" ]]; then
            ALLOW_FLAG=" --allow-busy"
        fi
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && .venv/bin/python -m minorsafe.cli preflight --hardware '${PROF}'${ALLOW_FLAG}"
        ;;

    check-gates)
        PROF="${1:-${REMOTE_PROFILE}}"
        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && .venv/bin/python scripts/download_models.py --profile '${PROF}' --check-gates"
        ;;

    download)
        # Download one profile's models with the staged HF token, e.g. a newly added backbone:
        #   bash scripts/remote.sh download gpu_lab1 gemma3_4b[,other_alias]
        PROF="${1:-${REMOTE_PROFILE}}"
        ONLY="${2:-}"
        if [[ -n "${ONLY}" && ! "${ONLY}" =~ ^[a-z0-9_,]+$ ]]; then
            echo "Usage: bash scripts/remote.sh download [profile] [alias,alias]" >&2
            exit 2
        fi
        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && .venv/bin/python scripts/download_models.py --profile '${PROF}'${ONLY:+ --only '${ONLY}'}"
        ;;

    run)
        PHASE="${1:-}"
        if [[ ! "${PHASE}" =~ ^[a-z0-9_]+$ ]]; then
            echo "Usage: bash scripts/remote.sh run <phase> [profile] [--detach] [--no-sync]" >&2
            exit 1
        fi
        shift
        RUN_PROFILE="${REMOTE_PROFILE}"
        DETACH_MODE="${DETACH:-0}"
        NO_SYNC=0
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --detach) DETACH_MODE="1" ;;
                --no-sync) NO_SYNC=1 ;;
                *) RUN_PROFILE="$1" ;;
            esac
            shift
        done
        if [[ ! "${RUN_PROFILE}" =~ ^[a-z0-9_]+$ ]]; then
            echo "[remote] ERROR: Invalid hardware profile '${RUN_PROFILE}'." >&2
            exit 2
        fi
        CMP_STAGE=""
        CMP_MODEL=""
        DUAL=0
        if [[ "${PHASE}" =~ ^comparison_(dev|test|ext|crosscheck|latency|trainseed|unseen|v4dev|v4test|v4mock|v4latency|v4steerablation|v4lorascale|v4loramoderate|v4loradpo|v4tunedfull|v4age15gap|v4age15confirm|v4age15alt)(_([a-z0-9_]+))?$ ]]; then
            CMP_STAGE="${BASH_REMATCH[1]}"
            CMP_MODEL="${BASH_REMATCH[3]}"
        fi
        if [[ -n "${COMPARISON_GPUS:-}" && -n "${CMP_STAGE}" ]]; then
            if [[ -n "${CMP_MODEL}" || "${CMP_STAGE}" == crosscheck || "${RUN_PROFILE}" != gpu_lab1 ||
                  ! "${COMPARISON_GPUS}" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ||
                  "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]]; then
                echo "[remote] ERROR: COMPARISON_GPUS requires two distinct indices and a dual GPU comparison stage on gpu_lab1." >&2
                exit 2
            fi
            DUAL=1
        fi
        SESSION="minorsafe_${PHASE}"
        [[ "${DUAL}" == "1" ]] && SESSION+="_dual"
        if [[ "${NO_SYNC}" == "0" ]]; then
            if [[ "${DETACH_MODE}" == "1" ]]; then
                run_ssh "${REMOTE_LIB}"$'\n'"ms_check_not_running '${REMOTE_DIR}' '${SESSION}'"
            fi
            run_ssh "${REMOTE_LIB}"$'\n'"if [ -n \"\$(ms_project_pids '${REMOTE_DIR}')\" ]; then echo '[remote] WARNING: Jobs are active in the checkout. Use run --no-sync.' >&2; exit 4; fi"
            run_rsync_push
            stage_remote_hf_token
        fi
        ENV_PRE="$(remote_env_prefix "${RUN_PROFILE}" "${DUAL}" "${NO_SYNC}")"
        if [[ "${PHASE}" == "msba" ]]; then
            RUN_CMD="${ENV_PRE} cd '${REMOTE_DIR}' && bash backup/scripts/run_msba.sh '${RUN_PROFILE}'"
        elif [[ -n "${CMP_STAGE}" ]]; then
            CMP_ENV=""
            if [[ -n "${COMPARISON_MODELS:-}" && ! "${COMPARISON_MODELS}" =~ ^[a-z0-9_]+(,[a-z0-9_]+)*$ ]]; then
                echo "[remote] ERROR: COMPARISON_MODELS must be comma-separated model aliases." >&2
                exit 2
            fi
            for var in COMPARISON_TAG COMPARISON_COUNT COMPARISON_SEED COMPARISON_GPUS COMPARISON_MODELS AGE15_EVAL_SET AGE15_PAIRS AGE15_CAPABILITY; do
                [[ -n "${!var:-}" ]] && CMP_ENV+=" export ${var}=$(printf '%q' "${!var}");"
            done
            REQUIRE_LAUNCHER=""
            if [[ "${DUAL}" == "1" ]]; then
                REQUIRE_LAUNCHER="(test -f scripts/launch_comparison.py || { echo '[remote] ERROR: Deploy the updated dual-GPU launcher before running.' >&2; exit 3; }) && "
            fi
            RUN_CMD="${ENV_PRE} ${CMP_ENV} cd '${REMOTE_DIR}' && ${REQUIRE_LAUNCHER}bash scripts/run_comparison.sh '${CMP_STAGE}' '${RUN_PROFILE}' ${CMP_MODEL}"
        else
            RUN_CMD="${ENV_PRE} cd '${REMOTE_DIR}' && bash scripts/run_phase.sh '${PHASE}' '${RUN_PROFILE}'"
        fi
        if [[ "${DETACH_MODE}" == "1" ]]; then
            DETACH_SCRIPT="$(cat <<EOF
${REMOTE_LIB}
test -d '${REMOTE_DIR}' || { echo '[remote] ERROR: checkout is missing at ${REMOTE_DIR}.' >&2; exit 3; }
ms_check_not_running '${REMOTE_DIR}' '${SESSION}' || exit 4
mkdir -p '${REMOTE_DIR}/results/logs'
PIDFILE="\$(ms_launch_pidfile '${REMOTE_DIR}' '${SESSION}')"
if command -v tmux >/dev/null 2>&1; then
    tmux new-session -d -s '${SESSION}' bash -lc $(printf '%q' "${RUN_CMD}")
    tmux display-message -p -t '=${SESSION}:' '#{pane_pid}' > "\${PIDFILE}" 2>/dev/null || true
    echo "[remote] Started detached tmux session '${SESSION}'. Monitor with: bash scripts/remote.sh logs"
else
    setsid nohup bash -lc $(printf '%q' "${RUN_CMD}") > '${REMOTE_DIR}/results/logs/${PHASE}_detached.log' 2>&1 < /dev/null &
    DETACH_PID="\$!"
    echo "\${DETACH_PID}" > "\${PIDFILE}"
    sleep 1
    kill -0 "\${DETACH_PID}" 2>/dev/null || { echo "[remote] ERROR: Detached process exited immediately." >&2; exit 1; }
    echo "[remote] Started detached PID \${DETACH_PID}. Safe to disconnect; monitor with: bash scripts/remote.sh status"
fi
EOF
)"
            run_ssh "${DETACH_SCRIPT}"
        else
            set +e
            run_ssh "${RUN_CMD}"
            RC=$?
            set -e
            if [[ "${RC}" -ne 0 ]]; then
                echo "[remote] Remote command exited with status ${RC}; auto-pulling remote results/logs/ to ${REPO_ROOT}/results/logs/ ..." >&2
                pull_remote_logs
                exit "${RC}"
            fi
        fi
        ;;

    stop)
        run_ssh "$(_remote_stop_cmd)"
        ;;

    reset)
        # The corpus is frozen (issues_found.md §6 step 2): a rebuild costs ~40 GPU minutes and samples a
        # different corpus, so reset keeps data/processed unless --wipe-data asks otherwise.
        KEEP_DATA=1
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --keep-data) KEEP_DATA=1 ;;  # the default; still accepted
                --wipe-data) KEEP_DATA=0 ;;
                *)
                    echo "Unknown reset option: $1" >&2
                    echo "Usage: bash scripts/remote.sh reset [--wipe-data]" >&2
                    exit 1
                    ;;
            esac
            shift
        done
        # Nothing is stopped or deleted unless REMOTE_DIR already carries the project marker (O2).
        RESET_CMD="${REMOTE_LIB}"$'\n'"ms_project_guard '${REMOTE_DIR}' require || exit 3"
        RESET_CMD+=$'\n'"set +e"$'\n'"ms_stop '${REMOTE_DIR}'"
        RESET_CMD+=$'\n'"rm -rf '${REMOTE_DIR}/results/runs' '${REMOTE_DIR}/results/tomography' '${REMOTE_DIR}/results/pilot_archive' '${REMOTE_DIR}/results/REPORT.md' '${REMOTE_DIR}/results/cost_table.csv' '${REMOTE_DIR}/results/summary.parquet' '${REMOTE_DIR}/results/figures' '${REMOTE_DIR}/results/tables' '${REMOTE_DIR}/results/shard_admission.csv' '${REMOTE_DIR}/results/analysis_status.json' '${REMOTE_DIR}/results/analysis_manifest.json' '${REMOTE_DIR}/results/pseudo_profanity_summary.csv' '${REMOTE_DIR}/results/obfuscation_by_transform.csv'"
        # results/artifacts (the shared trained-artifact store, A2) is kept: its keys cover every input (R3).
        if [[ "${KEEP_DATA}" == "0" ]]; then
            RESET_CMD+=$'\n'"rm -rf '${REMOTE_DIR}/data/processed' '${REMOTE_DIR}/results/data_card.md' '${REMOTE_DIR}/results/data_synth_setup.json'"
            RESET_CMD+=$'\n'"echo '[remote] --wipe-data: deleted data/processed; the next data phase rebuilds the corpus.'"
        else
            RESET_CMD+=$'\n'"echo '[remote] Kept data/processed (the corpus); pass --wipe-data to delete it.'"
        fi
        RESET_CMD+=$'\n'"echo '[remote] Cleared stale remote experiment artifacts (logs and HF cache preserved).'"
        run_ssh "${RESET_CMD}"
        ;;

    status)
        run_ssh "cd '${REMOTE_DIR}' && ( .venv/bin/python -m minorsafe.cli status || true ) && echo '--- autopilot ---' && ( [ -f results/logs/autopilot.status ] && cat results/logs/autopilot.status || echo 'no autopilot status' ) && echo '--- tmux ---' && ( tmux ls 2>/dev/null || echo 'no tmux sessions' ) && echo '--- background procs ---' && ( ( pgrep -af '[r]un_autopilot\.sh|[m]inorsafe\.cli|[r]un_msba\.sh|[r]un_all_tests\.sh|[r]un_phase\.sh|[r]un_comparison\.sh|[l]aunch_comparison\.py|[d]ownload_models\.py|[V]LLM::EngineCore|[v]llm\.worker' || echo 'no detached minorsafe procs' ) | sed -E 's/HF_TOKEN=[^[:space:]]+/HF_TOKEN=***/g' ) && echo '--- GPUs ---' && ( nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader 2>/dev/null || echo 'no nvidia-smi' ) && echo '--- latest log ---' && ( [ -f results/logs/latest.log ] && tail -n 15 results/logs/latest.log || echo 'no logs yet' )"
        ;;

    logs)
        run_ssh "tail -n 50 -f '${REMOTE_DIR}/results/logs/latest.log'"
        ;;

    exec)
        # Run one command inside REMOTE_DIR without syncing (inspection: ls, cat, tail, nvidia-smi).
        if [[ $# -lt 1 ]]; then
            echo "Usage: bash scripts/remote.sh exec '<command>'" >&2
            exit 1
        fi
        # STAGE_HF_TOKEN=1 stages HF_TOKEN as a launch does (owner-only file over ssh stdin, deleted when read),
        # for a command that reads gated Hub data, e.g. the release exporter. The token never enters argv.
        EXEC_PRE=""
        if { [[ "${STAGE_HF_TOKEN:-0}" == "1" && -n "${HF_TOKEN:-}" ]]; } || _stage_mistral_key; then
            stage_remote_hf_token
            EXEC_PRE="if [ -f ${HF_STAGE_FILE} ]; then . ${HF_STAGE_FILE} && rm -f ${HF_STAGE_FILE}; fi; "
        fi
        run_ssh "cd '${REMOTE_DIR}' && ${EXEC_PRE}$*"
        ;;

    pull)
        mkdir -p "${REPO_ROOT}/results"
        cmd=(
            "${AUTH_PREFIX[@]}" rsync -avz
            -e "${RSYNC_SSH}"
            --exclude='*.safetensors'
            --exclude='*.pt'
            "${REMOTE_TARGET}:${REMOTE_DIR}/results/" "${REPO_ROOT}/results/"
        )
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            printf '[remote] DRY_RUN: '
            printf '%q ' "${cmd[@]}"
            echo
            exit 0
        fi
        check_vpn_reachable
        "${cmd[@]}"
        ;;

    pull-artifacts)
        # A2: trained adapters, guard checkpoints and steering vectors WITH their weights. No argument: every
        # artifact store under results/ (the shared results/artifacts and each study root's <root>/artifacts,
        # e.g. results/method_comparison_test_v2/artifacts). With a root name: that root's store only.
        ART_ROOT="${1:-}"
        if [[ -n "${ART_ROOT}" ]]; then
            if [[ ! "${ART_ROOT}" =~ ^[A-Za-z0-9_.-]+$ || "${ART_ROOT}" == "." || "${ART_ROOT}" == ".." ]]; then
                echo "[remote] ERROR: pull-artifacts takes a results/ subfolder name, got '${ART_ROOT}'." >&2
                exit 1
            fi
            mkdir -p "${REPO_ROOT}/results/${ART_ROOT}/artifacts"
            cmd=(
                "${AUTH_PREFIX[@]}" rsync -avz
                -e "${RSYNC_SSH}"
                "${REMOTE_TARGET}:${REMOTE_DIR}/results/${ART_ROOT}/artifacts/"
                "${REPO_ROOT}/results/${ART_ROOT}/artifacts/"
            )
        else
            mkdir -p "${REPO_ROOT}/results"
            cmd=(
                "${AUTH_PREFIX[@]}" rsync -avz
                -e "${RSYNC_SSH}"
                --prune-empty-dirs
                --include='*/'
                --include='artifacts/***'
                --exclude='*'
                "${REMOTE_TARGET}:${REMOTE_DIR}/results/" "${REPO_ROOT}/results/"
            )
        fi
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            printf '[remote] DRY_RUN: '
            printf '%q ' "${cmd[@]}"
            echo
            exit 0
        fi
        check_vpn_reachable
        "${cmd[@]}"
        ;;

    pull-data)
        # The corpus files only; results/data_card.md and data_synth_setup.json come with `pull`.
        mkdir -p "${REPO_ROOT}/data/processed"
        cmd=(
            "${AUTH_PREFIX[@]}" rsync -avz
            -e "${RSYNC_SSH}"
            "${REMOTE_TARGET}:${REMOTE_DIR}/data/processed/" "${REPO_ROOT}/data/processed/"
        )
        if [[ "${DRY_RUN:-0}" == "1" ]]; then
            printf '[remote] DRY_RUN: '
            printf '%q ' "${cmd[@]}"
            echo
            exit 0
        fi
        check_vpn_reachable
        "${cmd[@]}"
        echo "[remote] Corpus copied to ${REPO_ROOT}/data/processed (check it with: .venv/bin/python -m minorsafe.cli data status)."
        ;;

    archive-to-lab2)
        ARCHIVE_DIR="${REMOTE_ARCHIVE_DIR_LAB2:-}"
        if [[ -z "${ARCHIVE_DIR}" ]]; then
            echo "[remote] ERROR: REMOTE_ARCHIVE_DIR_LAB2 must be set for archive-to-lab2." >&2
            exit 1
        fi
        ms_check_dir_path "${ARCHIVE_DIR}" "${REMOTE_HOME}" || exit 1
        ARCHIVE_DIR="${ARCHIVE_DIR%/}"
        run_ssh "mkdir -p '${ARCHIVE_DIR}/data/processed' '${ARCHIVE_DIR}/results'"
        if [[ -d "${REPO_ROOT}/data/processed" ]] || [[ "${DRY_RUN:-0}" == "1" ]]; then
            cmd_data=(
                "${AUTH_PREFIX[@]}" rsync -avz
                -e "${RSYNC_SSH}"
                "${REPO_ROOT}/data/processed/" "${REMOTE_TARGET}:${ARCHIVE_DIR}/data/processed/"
            )
            if [[ "${DRY_RUN:-0}" == "1" ]]; then
                printf '[remote] DRY_RUN: '
                printf '%q ' "${cmd_data[@]}"
                echo
            else
                check_vpn_reachable
                "${cmd_data[@]}"
            fi
        fi
        if [[ -d "${REPO_ROOT}/results" ]] || [[ "${DRY_RUN:-0}" == "1" ]]; then
            # Trained weights inside artifact stores are archived (A2; fetch them first with pull-artifacts);
            # any other weight file under results/ stays behind.
            cmd_res=(
                "${AUTH_PREFIX[@]}" rsync -avz
                -e "${RSYNC_SSH}"
                --include='artifacts/***'
                --exclude='*.safetensors'
                --exclude='*.pt'
                "${REPO_ROOT}/results/" "${REMOTE_TARGET}:${ARCHIVE_DIR}/results/"
            )
            if [[ "${DRY_RUN:-0}" == "1" ]]; then
                printf '[remote] DRY_RUN: '
                printf '%q ' "${cmd_res[@]}"
                echo
            else
                check_vpn_reachable
                "${cmd_res[@]}"
            fi
        fi
        if [[ -f "${REPO_ROOT}/data/processed/build_meta.json" ]]; then
            LOCAL_SHA="$(sha256sum "${REPO_ROOT}/data/processed/build_meta.json" | awk '{print $1}')"
            run_ssh "echo '${LOCAL_SHA}  ${ARCHIVE_DIR}/data/processed/build_meta.json' | sha256sum -c -"
        elif [[ "${DRY_RUN:-0}" == "1" ]]; then
            run_ssh "sha256sum '${ARCHIVE_DIR}/data/processed/build_meta.json'"
        fi
        ;;

    lab1-to-lab2)
        # Server-to-server copy (lab1 reaches lab2 directly), so large model caches never cross the VPN twice.
        RESTORE=0
        if [[ "${1:-}" == "--restore" ]]; then
            RESTORE=1
            shift
        fi
        if [[ $# -lt 1 ]]; then
            echo "Usage: bash scripts/remote.sh lab1-to-lab2 [--restore] <path under the lab1 home> ..." >&2
            exit 1
        fi
        if [[ "${REMOTE_TARGET_HOST}" != "lab1" ]]; then
            echo "[remote] ERROR: lab1-to-lab2 runs on lab1; drop --host ${REMOTE_TARGET_HOST}." >&2
            exit 1
        fi
        L2_HOST="${REMOTE_HOST_LAB2:-}"
        L2_USER="${REMOTE_USER_LAB2:-${REMOTE_USER}}"
        L2_PORT="${REMOTE_PORT_LAB2:-22}"
        L2_KEY="${REMOTE_SSH_KEY_LAB2:-${REMOTE_SSH_KEY:-}}"
        ARCHIVE_DIR="${REMOTE_ARCHIVE_DIR_LAB2:-}"
        if [[ -z "${L2_HOST}" || -z "${ARCHIVE_DIR}" ]]; then
            echo "[remote] ERROR: lab1-to-lab2 needs REMOTE_HOST_LAB2 and REMOTE_ARCHIVE_DIR_LAB2." >&2
            exit 1
        fi
        if [[ -z "${L2_KEY}" ]]; then
            echo "[remote] ERROR: lab1-to-lab2 needs an SSH key for lab2 (REMOTE_SSH_KEY_LAB2 or REMOTE_SSH_KEY); a password cannot be forwarded." >&2
            exit 1
        fi
        ms_check_dir_path "${ARCHIVE_DIR}" "${REMOTE_HOME_LAB2:-/home/${L2_USER}}" || exit 1
        DEST_ROOT="${ARCHIVE_DIR%/}/lab1_home"
        for rel in "$@"; do
            rel="${rel%/}"
            if [[ ! "${rel}" =~ ^[A-Za-z0-9._][A-Za-z0-9._/-]*$ ]] || [[ "/${rel}/" == */../* || "/${rel}/" == */./* ]]; then
                echo "[remote] ERROR: '${rel}' must be a relative path under the lab1 home (letters, digits, . _ / -; no . or .. parts)." >&2
                exit 1
            fi
        done
        L2_SSH="ssh -p ${L2_PORT} -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 -o ServerAliveInterval=30"
        L2="${L2_USER}@${L2_HOST}"
        if [[ "${DRY_RUN:-0}" != "1" ]]; then
            # A private agent holding only lab2's key, for this run (killed by the EXIT trap; keys expire anyway).
            eval "$(ssh-agent -s -t 14400)" >/dev/null
            _TMP_AGENT_PID="${SSH_AGENT_PID}"
            if ! ssh-add -q "${L2_KEY}" 2>/dev/null; then
                echo "[remote] ERROR: could not load the lab2 key into the temporary agent (${L2_KEY})." >&2
                exit 1
            fi
        fi
        SSH_OPTS+=(-o ForwardAgent=yes)
        for rel in "$@"; do
            rel="${rel%/}"
            parent="$(dirname "${rel}")"
            if [[ "${RESTORE}" == "1" ]]; then
                SRC="${L2}:${DEST_ROOT}/${rel}"
                DST="\${HOME}/${parent}/"
            else
                SRC="\${HOME}/${rel}"
                DST="${L2}:${DEST_ROOT}/${parent}/"
            fi
            # Copy, then a checksum dry run that must list nothing: every file's content matches on both sides.
            run_ssh "set -e; rsync -a --mkpath --info=stats1 -e '${L2_SSH}' \"${SRC}\" \"${DST}\"; \
diff=\"\$(rsync -a --checksum --dry-run --itemize-changes -e '${L2_SSH}' \"${SRC}\" \"${DST}\")\"; \
if [ -n \"\${diff}\" ]; then echo '[lab1-to-lab2] ERROR: checksum verification failed for ${rel}:' >&2; printf '%s\n' \"\${diff}\" | head -20 >&2; exit 1; fi; \
echo '[lab1-to-lab2] verified ${rel}'"
        done
        ;;

    gpu-test)
        PROF="${1:-${REMOTE_PROFILE}}"
        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && .venv/bin/python -m pytest -v -p no:cacheprovider -m gpu tests/gpu/"
        ;;

    test-all)
        PROF="${REMOTE_PROFILE}"
        if [[ $# -ge 1 && "$1" != -* ]]; then
            PROF="$1"
            shift
        fi
        EXTRA_FLAGS=""
        if [[ $# -gt 0 ]]; then
            printf -v EXTRA_FLAGS ' %q' "$@"
        fi
        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        run_ssh "${ENV_PRE} cd '${REMOTE_DIR}' && bash scripts/run_all_tests.sh '${PROF}'${EXTRA_FLAGS}"
        ;;

    autopilot)
        PROF="${REMOTE_PROFILE}"
        if [[ $# -ge 1 && "$1" != --* ]]; then
            PROF="$1"
            shift
        fi
        SKIP_SETUP=0
        AUTO_ARGS=()
        while [[ $# -gt 0 ]]; do
            case "$1" in
                --skip-setup) SKIP_SETUP=1 ;;
                --skip-tests|--skip-download|--skip-pilot|--skip-quant|--with-tomography|--rebuild-data|--keep-data)
                    AUTO_ARGS+=("$1")
                    ;;
                *)
                    echo "Unknown autopilot option: $1" >&2
                    echo "Usage: bash scripts/remote.sh autopilot [profile] [--skip-setup] [--skip-tests] [--skip-download] [--skip-pilot] [--skip-quant] [--with-tomography] [--rebuild-data | --keep-data]" >&2
                    exit 1
                    ;;
            esac
            shift
        done

        run_rsync_push
        stage_remote_hf_token
        ENV_PRE="$(remote_env_prefix "${PROF}")"
        ALLOW_FLAG=""
        if [[ "${REQUIRE_EXCLUSIVE}" == "0" ]]; then
            ALLOW_FLAG=" --allow-busy"
        fi

        PRE_CMD="${ENV_PRE} cd '${REMOTE_DIR}'"
        if [[ "${SKIP_SETUP}" == "0" ]]; then
            PRE_CMD+=" && bash scripts/setup_server.sh"
        fi
        PRE_CMD+=" && .venv/bin/python -m minorsafe.cli preflight --hardware '${PROF}'${ALLOW_FLAG}"
        PRE_CMD+=" && .venv/bin/python scripts/download_models.py --profile '${PROF}' --check-gates"

        echo "[remote] Running pre-detach setup, preflight, and HF gated-repo check on ${REMOTE_HOST}..."
        set +e
        run_ssh "${PRE_CMD}"
        PRE_RC=$?
        set -e
        if [[ "${PRE_RC}" -ne 0 ]]; then
            echo "[remote] Pre-launch check failed (exit=${PRE_RC}); NOT starting unattended autopilot." >&2
            pull_remote_logs
            exit "${PRE_RC}"
        fi

        stage_remote_hf_token
        AUTO_CMD="${ENV_PRE} cd '${REMOTE_DIR}' && bash backup/scripts/run_autopilot.sh '${PROF}'"
        if [[ "${#AUTO_ARGS[@]}" -gt 0 ]]; then
            for arg in "${AUTO_ARGS[@]}"; do
                AUTO_CMD+=" $(printf '%q' "${arg}")"
            done
        fi

        LAUNCH_SCRIPT="$(cat <<EOF
${REMOTE_LIB}
set -euo pipefail
mkdir -p '${REMOTE_DIR}/results/logs'
ms_check_not_running '${REMOTE_DIR}' 'minorsafe_autopilot' || exit 4
PID_FILE='${REMOTE_DIR}/results/logs/autopilot.pid'
if [ -f "\${PID_FILE}" ]; then
    OLD_PID="\$(cat "\${PID_FILE}" 2>/dev/null || true)"
    if [ -n "\${OLD_PID}" ] && kill -0 "\${OLD_PID}" 2>/dev/null; then
        echo "[remote] ERROR: Autopilot is already running on \$(hostname) (PID=\${OLD_PID})." >&2
        exit 1
    fi
fi
AUTOPILOT_PIDFILE="\$(ms_launch_pidfile '${REMOTE_DIR}' 'minorsafe_autopilot')"
if command -v tmux >/dev/null 2>&1; then
    tmux new-session -d -s 'minorsafe_autopilot' bash -lc $(printf '%q' "${AUTO_CMD}")
    tmux display-message -p -t '=minorsafe_autopilot:' '#{pane_pid}' > "\${AUTOPILOT_PIDFILE}" 2>/dev/null || true
    echo "[remote] Started detached tmux session 'minorsafe_autopilot'."
else
    setsid nohup bash -lc $(printf '%q' "${AUTO_CMD}") > '${REMOTE_DIR}/results/logs/autopilot_detached.log' 2>&1 < /dev/null &
    DETACH_PID="\$!"
    echo "\${DETACH_PID}" > "\${AUTOPILOT_PIDFILE}"
    sleep 2
    kill -0 "\${DETACH_PID}" 2>/dev/null || { echo "[remote] ERROR: Autopilot failed to stay running after launch." >&2; exit 1; }
    echo "[remote] Started detached autopilot PID \${DETACH_PID} on \$(hostname)."
fi
EOF
)"
        run_ssh "${LAUNCH_SCRIPT}"
        echo "[remote] Safe to close or disconnect your laptop now."
        echo "[remote] Monitor anytime: bash scripts/remote.sh status"
        echo "[remote] Stream logs:     bash scripts/remote.sh logs"
        echo "[remote] Pull results:    bash scripts/remote.sh pull"
        ;;

    *)
        echo "Unknown subcommand: ${SUBCMD}" >&2
        echo "Valid subcommands: info check users setup-ssh-key sync setup preflight check-gates download gpu-test test-all autopilot run stop reset status logs pull pull-artifacts pull-data archive-to-lab2 lab1-to-lab2" >&2
        exit 1
        ;;
esac
