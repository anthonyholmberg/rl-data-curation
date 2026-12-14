# shellcheck shell=bash
# Runtime "venv": no container. Commands run with the Python environment in VENV (a virtualenv or conda env with
# vLLM, the curate dependencies and verl's reward), or the python3 on PATH if VENV is empty. For clusters that
# provide modules or environments instead of containers, laptops, and the tests.
#   VENV            path of the environment (its bin/activate is sourced)
#   VENV_SETUP      optional shell code run first, e.g. "module load cuda/12.4"

_rt_venv_env() {
  if [ -n "${VENV_SETUP:-}" ]; then eval "$VENV_SETUP"; fi
  if [ -n "${VENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$VENV/bin/activate" || { echo "ERROR: cannot activate VENV=$VENV" >&2; return 1; }
  fi
  if [ -n "${HF_TOKEN_FILE:-}" ] || [ -f "$HOME/.hf_token" ]; then
    HF_TOKEN=${HF_TOKEN:-$(curate_secret "${HF_TOKEN_FILE:-.hf_token}")}
    export HF_TOKEN
  fi
}

declare -F rt_cpu >/dev/null || rt_cpu() { ( _rt_venv_env && "$@" ); }
declare -F rt_job_start >/dev/null || rt_job_start() { _rt_venv_env; }
declare -F rt_job_exec >/dev/null || rt_job_exec() { ( cd "$REPO" && "$@" ); }
declare -F rt_job_stop >/dev/null || rt_job_stop() { :; }