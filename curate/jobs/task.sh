#!/bin/bash
# One task of a GPU job. Submitted by logs/slurm/<run>/submit.sh, which `python -m curate submit` writes and
# bin/curate runs: starts the site's runtime on this node (sites/<site>/site.sh, sites/runtimes/), runs
# `python -m curate <args>` in it, and cleans up when the command ends, fails, is cancelled or hits its time limit.
# Usage (normally not by hand): CURATE_SITE=<site> bash curate/jobs/task.sh <curate command and options>
set -euo pipefail
# sbatch runs a copy of this file from its spool folder: the repo comes from the environment
REPO=${CURATE_REPO:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}
# shellcheck disable=SC1091
source "$REPO/sites/lib.sh"
curate_site_load "${CURATE_SITE:?CURATE_SITE not set (submit through bin/curate)}"
[ $# -gt 0 ] || die "usage: task.sh <curate command> ..."

echo "=== ${CURATE_RUN:-task} on $(hostname): job ${SLURM_JOB_ID:-local}${SLURM_ARRAY_TASK_ID:+, task $SLURM_ARRAY_TASK_ID}, site $SITE ($RUNTIME), $(date '+%F %T %z')"
trap 'rt_job_stop' EXIT
trap 'exit 143' TERM INT   # scancel / time limit -> clean up through the EXIT trap
rt_job_start
rt_job_exec python3 -m curate "$@" &
wait $!
