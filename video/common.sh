# common.sh - sourced by the shell scripts: loads config.env, memory-capped commands, disk warning.
# The keys of config.env (or $ROOMTWIN_CONFIG) are exported; a variable that is already exported wins.
_repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)
_cfg=$(readlink -f "${ROOMTWIN_CONFIG:-$_repo/config.env}" || true)
if [ -f "$_cfg" ]; then _old=$(export -p); set -a; . "$_cfg"; set +a; eval "$_old"; unset _old; fi
unset _cfg

need() {  # <KEY> <what for>: stop with a clear message when a configured tool is not set or not there
  [ -n "${!1:-}" ] || { echo "ERROR: $1 is not set ($2). Set it in config.env (see config.example.env)."; exit 2; }
  [ -e "${!1}" ] || { echo "ERROR: $1=${!1} does not exist ($2). Fix it in config.env."; exit 2; }
}

cap() {  # <limit, e.g. 12G>: sets CAP = the memory-limit prefix of a command, empty when systemd-run --user does not work here
  if [ -z "${_scope_ok:-}" ]; then
    if systemd-run --user --scope -q true >/dev/null 2>&1; then _scope_ok=1
    else _scope_ok=0; echo "WARNING: systemd-run --user does not work here: the steps run without a memory limit"; fi
  fi
  if [ "$_scope_ok" = 1 ]; then CAP=(systemd-run --user --scope -q -p MemoryMax="$1" -p MemorySwapMax=0 --); else CAP=(); fi
}

warn_disk() {  # <folder>: warning when its disk has less than ROOMTWIN_MIN_FREE_GB (20) free
  local g; g=$(df -Pk "$1" | awk 'NR==2{print int($4/1048576)}')
  [ "$g" -ge "${ROOMTWIN_MIN_FREE_GB:-20}" ] || echo "WARNING: only $g GB free on the disk of $1 (ROOMTWIN_MIN_FREE_GB=${ROOMTWIN_MIN_FREE_GB:-20})"
}
