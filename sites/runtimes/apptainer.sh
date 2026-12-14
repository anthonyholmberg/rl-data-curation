# shellcheck shell=bash
# Runtime "apptainer" (also Singularity): commands run in an image file, the usual way on HPC systems without
# Docker. The host's environment is passed in (Apptainer's default), the repo and BINDS are mounted at the
# same paths.
#   SIF             the image (.sif), e.g. built from a Docker image: apptainer build vllm.sif docker://<image>
#   APPTAINER_GPU   --nv (NVIDIA) or --rocm (AMD)
#   BINDS           array of extra host paths to mount (models, scratch, caches)
#   APPTAINER       the command (apptainer or singularity), default apptainer

_rt_apptainer() {
  local gpu=$1 b binds=()
  shift
  binds=(--bind "$REPO")
  for b in "${BINDS[@]+"${BINDS[@]}"}"; do binds+=(--bind "$b"); done
  [ -n "${SIF:-}" ] || { echo "ERROR: site $SITE: SIF (the image) not set in sites/$SITE/site.sh" >&2; return 1; }
  HF_TOKEN=${HF_TOKEN:-$(curate_secret .hf_token)}
  export HF_TOKEN
  # shellcheck disable=SC2086   # $gpu: an option or nothing
  "${APPTAINER:-apptainer}" exec $gpu "${binds[@]}" --pwd "$PWD" "$SIF" "$@"
}

declare -F rt_cpu >/dev/null || rt_cpu() { _rt_apptainer "" "$@"; }
declare -F rt_job_start >/dev/null || rt_job_start() { :; }
declare -F rt_job_exec >/dev/null || rt_job_exec() { ( cd "$REPO" && _rt_apptainer "${APPTAINER_GPU:---nv}" "$@" ); }
declare -F rt_job_stop >/dev/null || rt_job_stop() { :; }