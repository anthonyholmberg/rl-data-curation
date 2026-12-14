# shellcheck shell=bash disable=SC2034   # sourced by sites/lib.sh; the variables are read there and by the runtime
# LUMI, shell side. A SKELETON: an Apptainer image with a ROCm build of vLLM is the likely route.
RUNTIME=apptainer
SIF=TODO.sif
APPTAINER_GPU=--rocm
BINDS=(TODO)
[ "$SIF" != TODO.sif ] || die "site lumi is a skeleton: fill in sites/lumi/site.sh and site.yaml (docs/sites.md)"