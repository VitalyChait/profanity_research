# shellcheck shell=bash
# Safety helpers for scripts/remote.sh (issue O2), used on both sides:
#   - remote.sh sources this file locally (path validation);
#   - remote.sh prepends this file, with comment lines stripped, to remote commands (marker guard, owned
#     processes, duplicate-launch check). Keep it self-contained bash that prints nothing when sourced.
#
# Rules:
#   1. REMOTE_DIR must be an absolute, normalised path at least two levels deep that is neither the home
#      directory nor one of its parents, using only [A-Za-z0-9._/-].
#   2. `rsync --delete` and `reset` only touch a folder holding the project marker (MS_MARKER_NAME). A sync
#      creates the marker in a new or empty folder, or in an existing MinorSafe checkout; any other
#      non-empty folder is refused.
#   3. `stop` and `reset` only signal this account's MinorSafe/vLLM processes whose working directory is
#      inside REMOTE_DIR, and only tmux sessions whose pane is inside REMOTE_DIR.
#   4. A detached launch is refused while the same launch is still running; it never kills it.

MS_MARKER_NAME=".minorsafe_project"
MS_PROC_PATTERN='[r]un_autopilot\.sh|[m]inorsafe\.cli|[r]un_msba\.sh|[r]un_all_tests\.sh|[r]un_phase\.sh|[r]un_comparison\.sh|[l]aunch_comparison\.py|[d]ownload_models\.py|[V]LLM::EngineCore|[v]llm\.worker'

ms_check_dir_path() {
    local dir="$1" home="${2%/}"
    case "${dir}" in
        /*) ;;
        *)
            echo "[remote] ERROR: REMOTE_DIR must be an absolute path, got '${dir}'." >&2
            return 1
            ;;
    esac
    if [[ ! "${dir}" =~ ^[A-Za-z0-9._/-]+$ ]]; then
        echo "[remote] ERROR: REMOTE_DIR may only contain letters, digits and . _ / -, got '${dir}'." >&2
        return 1
    fi
    dir="${dir%/}"
    case "${dir}/" in
        */./* | */../* | *//*)
            echo "[remote] ERROR: REMOTE_DIR must be a normalised path, got '${dir}'." >&2
            return 1
            ;;
    esac
    local slashes="${dir//[^\/]/}"
    if [ "${#slashes}" -lt 2 ]; then
        echo "[remote] ERROR: REMOTE_DIR '${dir:-/}' is too close to the filesystem root; use a dedicated project folder." >&2
        return 1
    fi
    if [ -n "${home}" ] && { [ "${dir}" = "${home}" ] || [ "${home#"${dir}"/}" != "${home}" ]; }; then
        echo "[remote] ERROR: REMOTE_DIR '${dir}' is the home directory or contains it; use a dedicated project folder." >&2
        return 1
    fi
    return 0
}

ms_project_guard() {
    local dir="${1%/}" mode="${2:-require}"
    local marker="${dir}/${MS_MARKER_NAME}"
    if [ -f "${marker}" ]; then
        return 0
    fi
    if [ "${mode}" != "adopt" ]; then
        echo "[remote] ERROR: ${dir} has no ${MS_MARKER_NAME} marker; refusing to modify it. Run 'bash scripts/remote.sh sync' first." >&2
        return 3
    fi
    if [ -e "${dir}" ] && [ ! -d "${dir}" ]; then
        echo "[remote] ERROR: ${dir} exists and is not a directory." >&2
        return 3
    fi
    if [ ! -d "${dir}" ] || [ -z "$(ls -A "${dir}" 2>/dev/null)" ]; then
        mkdir -p "${dir}" || return 3
    elif [ -f "${dir}/pyproject.toml" ] && grep -q '^name = "minorsafe"' "${dir}/pyproject.toml" &&
        [ -d "${dir}/src/minorsafe" ]; then
        echo "[remote] Adopting the existing MinorSafe checkout in ${dir} (marker created)." >&2
    else
        echo "[remote] ERROR: ${dir} is not empty and is not a MinorSafe checkout; refusing to sync into it with --delete. Point REMOTE_DIR at a dedicated folder." >&2
        return 3
    fi
    printf 'MinorSafe project folder: scripts/remote.sh syncs here with rsync --delete.\n' >"${marker}"
}

ms_real_path() {
    readlink -f "$1" 2>/dev/null || printf '%s\n' "$1"
}

ms_inside() {
    local path="$1" root="$2"
    case "${path%/}/" in
        "${root%/}/"*) return 0 ;;
    esac
    return 1
}

ms_project_pids() {
    local root p cwd
    root="$(ms_real_path "$1")"
    for p in $(pgrep -u "$(id -un)" -f "${MS_PROC_PATTERN}" 2>/dev/null || true); do
        if [ "${p}" = "$$" ] || [ "${p}" = "${PPID:-}" ]; then
            continue
        fi
        cwd="$(readlink -f "/proc/${p}/cwd" 2>/dev/null)" || continue
        if ms_inside "${cwd}" "${root}"; then
            echo "${p}"
        fi
    done
}

ms_project_tmux_sessions() {
    command -v tmux >/dev/null 2>&1 || return 0
    local root s path
    root="$(ms_real_path "$1")"
    for s in $(tmux ls -F '#{session_name}' 2>/dev/null | grep -E '^minorsafe_' || true); do
        path="$(tmux display-message -p -t "=${s}:" '#{pane_current_path}' 2>/dev/null)" || continue
        if [ -n "${path}" ] && ms_inside "$(ms_real_path "${path}")" "${root}"; then
            echo "${s}"
        fi
    done
}

ms_stop() {
    local dir="${1%/}" grace="${MS_STOP_GRACE:-3}" s pids rem
    for s in $(ms_project_tmux_sessions "${dir}"); do
        tmux kill-session -t "=${s}" 2>/dev/null && echo "[remote] Killed tmux session ${s}"
    done
    pids="$(ms_project_pids "${dir}" | tr '\n' ' ')"
    if [ -n "${pids// /}" ]; then
        echo "[remote] Stopping PIDs running in ${dir}: ${pids}"
        kill -TERM ${pids} 2>/dev/null || true
        sleep "${grace}"
        rem="$(ms_project_pids "${dir}" | tr '\n' ' ')"
        if [ -n "${rem// /}" ]; then
            kill -KILL ${rem} 2>/dev/null || true
            sleep 1
        fi
    fi
    rm -f "${dir}/.minorsafe.lock" "${dir}/results/logs/autopilot.pid"
    echo "[remote] Stopped MinorSafe processes running in ${dir} (nothing else is touched); locks cleared."
}

ms_launch_pidfile() {
    printf '%s/results/logs/%s.launch.pid\n' "${1%/}" "$2"
}

ms_check_not_running() {
    local dir="${1%/}" name="$2" pidfile pid cwd
    if command -v tmux >/dev/null 2>&1 && tmux has-session -t "=${name}" 2>/dev/null; then
        echo "[remote] ERROR: tmux session '${name}' is already running; not starting a second copy. Check 'bash scripts/remote.sh status', or stop it with 'bash scripts/remote.sh stop'." >&2
        return 4
    fi
    pidfile="$(ms_launch_pidfile "${dir}" "${name}")"
    if [ -f "${pidfile}" ]; then
        pid="$(cat "${pidfile}" 2>/dev/null || true)"
        if [ -n "${pid}" ] && kill -0 "${pid}" 2>/dev/null; then
            cwd="$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)"
            if [ -n "${cwd}" ] && ms_inside "${cwd}" "$(ms_real_path "${dir}")"; then
                echo "[remote] ERROR: '${name}' is already running (PID ${pid}); not starting a second copy. Check 'bash scripts/remote.sh status', or stop it with 'bash scripts/remote.sh stop'." >&2
                return 4
            fi
        fi
    fi
    return 0
}
