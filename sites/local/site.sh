# shellcheck shell=bash disable=SC2034   # sourced by sites/lib.sh; the variables are read there and by the runtime
# Local site, shell side: the Python environment you are in (or VENV=<path> to activate one first).
RUNTIME=venv
VENV=${CURATE_VENV:-}