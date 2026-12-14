# shellcheck shell=bash disable=SC2034   # sourced by sites/lib.sh; the variables are read there and by the runtime
# Leonardo, shell side. NOT VALIDATED YET (next step of the port): pick one runtime and fill it in.
#
# Option 1, a Python environment (as oellm_grpo runs on Leonardo):
RUNTIME=venv
VENV=TODO                         # the environment with vLLM, verl's reward and this repo's dependencies
VENV_SETUP=""                     # e.g. "module load ..." if the environment needs modules
#
# Option 2, an Apptainer image built from a vLLM image:
# RUNTIME=apptainer
# SIF=TODO.sif
# APPTAINER_GPU=--nv
# BINDS=(TODO)                    # the work area with models and data
[ "$VENV" != TODO ] || die "site leonardo is not set up yet: fill in sites/leonardo/site.sh and site.yaml (sites/leonardo/README.md)"