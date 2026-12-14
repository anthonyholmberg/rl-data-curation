# shellcheck shell=bash
# Site loading for bin/curate and curate/jobs/task.sh (sourced, needs REPO).
#
# A site is a folder sites/<site>/ with
#   site.yaml   what the Python side needs: scheduler, GPUs/CPUs per node, paths, time limits, vLLM settings
#   site.sh     what the shell side needs: RUNTIME (docker | apptainer | venv) and that runtime's variables,
#               optionally hook functions, and optionally its own versions of the runtime functions below
#
# The runtime (sites/runtimes/<runtime>.sh) provides four functions:
#   rt_cpu <cmd...>        run a command where you are (login node, workstation), as you, in the environment
#   rt_job_start           inside a job: start the environment on this node (e.g. a container)
#   rt_job_exec <cmd...>   inside a job: run a command in it, from the repo root
#   rt_job_stop            inside a job: clean up (runs on exit, scancel and time limit)
# A site that needs something special defines any of these in its site.sh; the runtime then leaves it alone.

die() { echo "ERROR: $*" >&2; exit 1; }

curate_site_load() {
  SITE=${1:?site name}
  SITE_DIR=$REPO/sites/$SITE
  [ -f "$SITE_DIR/site.yaml" ] || die "unknown site '$SITE': no sites/$SITE/site.yaml (sites: $(cd "$REPO/sites" && ls -d */ 2>/dev/null | tr -d / | tr '\n' ' '))"
  RUNTIME=venv
  # shellcheck disable=SC1090
  [ -f "$SITE_DIR/site.sh" ] && source "$SITE_DIR/site.sh"
  [ -f "$REPO/sites/runtimes/$RUNTIME.sh" ] || die "site $SITE: unknown RUNTIME=$RUNTIME (docker, apptainer, venv)"
  # shellcheck disable=SC1090
  source "$REPO/sites/runtimes/$RUNTIME.sh"
  export CURATE_SITE=$SITE CURATE_RUNTIME=$RUNTIME CURATE_REPO=$REPO
}

# Environment variables a runtime passes into its container: the site and model selection, the job's own
# variables (CURATE_PASS_ENV, written by the launcher), and Slurm's task identity.
# the host's time zone, passed into containers so their log times match the job header's (both print the UTC
# offset as well, so an image without time-zone data shows +0000 rather than a silently different clock)
if [ -z "${TZ:-}" ]; then
  TZ=$(cat /etc/timezone 2>/dev/null || readlink /etc/localtime 2>/dev/null | sed -n 's|.*/zoneinfo/||p')
  if [ -n "$TZ" ]; then export TZ; else unset TZ; fi
fi

curate_env_names() {
  local v
  for v in CURATE_SITE CURATE_MODEL CURATE_RUNTIME CURATE_RUN CURATE_REPO LOG_DIR TZ ${CURATE_PASS_ENV:-} \
           USER SLURM_JOB_ID SLURM_ARRAY_JOB_ID SLURM_ARRAY_TASK_ID SLURM_JOB_NODELIST; do
    [ -n "${!v+x}" ] && echo "$v"
  done | sort -u
}

# Secrets are read from files in your home folder when needed, never stored in the repo
curate_secret() { cat "$HOME/$1" 2>/dev/null || true; }