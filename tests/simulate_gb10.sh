#!/bin/bash
# Dry run of the gb10 site's whole job path on any Linux machine, without Slurm, Docker or a GPU:
# bin/curate -> python -m curate submit -> logs/slurm/<run>/submit.sh -> sbatch -> curate/jobs/task.sh ->
# sites/gb10/site.sh -> sites/gb10/slurm_lib.sh (container start, page cache, memory sidecar, cleanup) ->
# python -m curate measure --fake. Stand-ins for docker, sbatch, srun, scontrol, ip, free and ss run the commands
# locally and log what the real tools would have been asked to do.
#
# The gb10 site wants the repo under /shared, so this copies the repo to /shared/$USER/curate-sim (needs write
# access to /shared; on a laptop: sudo mkdir /shared && sudo chown $USER /shared). Takes about a minute.
# Usage: bash tests/simulate_gb10.sh        (verl not installed: PYTHONPATH=$PWD/tests/stubs bash tests/simulate_gb10.sh)
set -euo pipefail
SRC=$(cd "$(dirname "$0")/.." && pwd)
SIM=/shared/${USER:-sim}/curate-sim
rm -rf "$SIM" && mkdir -p "$SIM"
tar -C "$SRC" --exclude=./data --exclude=./logs --exclude=./site.local --exclude=./.git -cf - . | tar -C "$SIM" -xf -
STUBS=$SIM/.stubs && mkdir -p "$STUBS"
CALLS=$SIM/.stub_calls.log
export SIM_STATE=$SIM/.docker_state && mkdir -p "$SIM_STATE"
export CALLS
case ":${PYTHONPATH:-}:" in *"/tests/stubs:"*) export PYTHONPATH="$SIM/tests/stubs" ;; esac

cat > "$STUBS/docker" <<'EOF'
#!/bin/bash
# docker stand-in: containers are names in $SIM_STATE; commands "inside" them run here, with -e and -w applied
echo "docker $*" >> "$CALLS"
sub=$1; shift
run_cmd() {   # parse -e/-w/-v/... options up to the image or container, then run the rest locally
  local dir=$PWD envs=() detached=0 privileged=0 name=""
  while [ $# -gt 0 ]; do
    case "$1" in
      -d) detached=1; shift ;;
      --rm|-i|-t|--network|--ipc|--gpus|--label|--user|--device|--cap-add|--ulimit|--entrypoint|-v)
        case "$1" in --rm|-i|-t) shift ;; *) shift 2 ;; esac ;;
      --privileged) privileged=1; shift ;;
      --name) name=$2; shift 2 ;;
      -w) dir=$2; shift 2 ;;
      -e) if [[ "$2" == *=* ]]; then envs+=("$2"); else envs+=("$2=${!2-}"); fi; shift 2 ;;
      --*) shift ;;
      *) break ;;
    esac
  done
  echo "$@" > /dev/null
  if [ "$sub" = run ]; then
    shift   # the image
    if [ "$detached" = 1 ]; then echo "$name" > "$SIM_STATE/$name"; echo "fake-container-id"; return 0; fi
    if [ "$privileged" = 1 ]; then return 0; fi   # drop_caches: nothing to do here
  else
    [ -f "$SIM_STATE/$1" ] || { echo "Error: No such container: $1" >&2; return 1; }
    shift   # the container name
  fi
  (cd "$dir" && env "${envs[@]+"${envs[@]}"}" "$@")
}
case "$sub" in
  run|exec) run_cmd "$@" ;;
  ps) ls "$SIM_STATE" ;;
  rm) for a in "$@"; do [ "$a" = -f ] || rm -f "$SIM_STATE/$a"; done ;;
  *) echo "docker stand-in: $sub not simulated" >&2 ;;
esac
EOF

cat > "$STUBS/sbatch" <<'EOF'
#!/bin/bash
# sbatch stand-in: runs the job script here, once per array task (one after the other), like Slurm would
echo "sbatch $*" >> "$CALLS"
array="" out="slurm-%j.out" opts=()
while [ $# -gt 0 ]; do
  case "$1" in
    --array=*) array=${1#--array=}; shift ;;
    --output=*) out=${1#--output=}; shift ;;
    --*) opts+=("$1"); shift ;;
    *) break ;;
  esac
done
script=$1; shift
range=${array%%\%*}; last=${range#*-}
for i in $(seq 0 "${last:-0}"); do
  f=${out//%A/4242}; f=${f//%a/$i}; f=${f//%j/4242}
  SLURM_JOB_ID=$((4242 + i)) SLURM_ARRAY_JOB_ID=4242 SLURM_ARRAY_TASK_ID=$i SLURM_JOB_NODELIST=gb10-1 \
    SLURM_SUBMIT_DIR=$PWD bash "$script" "$@" > "$f" 2>&1 || echo "task $i failed (see $f)"
done
echo "Submitted batch job 4242"
EOF

cat > "$STUBS/srun" <<'EOF'
#!/bin/bash
echo "srun $*" >> "$CALLS"
while [ $# -gt 0 ]; do case "$1" in --overlap) shift ;; -w) shift 2 ;; --*) shift ;; *) break ;; esac; done
"$@"
EOF
printf '#!/bin/bash\n[ "$1 $2" = "show hostnames" ] && echo "$3"\n' > "$STUBS/scontrol"
printf '#!/bin/bash\necho "2: eth0    inet 10.0.0.11/24 brd 10.0.0.255 scope global eth0"\n' > "$STUBS/ip"
printf '#!/bin/bash\necho "              total        used        free      shared  buff/cache   available"\necho "Mem:            119          20          80           1          19          97"\n' > "$STUBS/free"
printf '#!/bin/bash\nexit 0\n' > "$STUBS/ss"
# squeue stand-in: the sbatch stand-in runs jobs to the end before returning, so nothing is ever queued
printf '#!/bin/bash\necho "squeue $*" >> "%s"\nexit 0\n' "$CALLS" > "$STUBS/squeue"
chmod +x "$STUBS"/*
export PATH=$STUBS:$PATH HOME=$SIM/.home && mkdir -p "$HOME"

cd "$SIM"
sed 's/^IMAGE=.*/IMAGE=gb10-verl:latest/' sites/gb10/cluster.env.example > sites/gb10/cluster.env
echo gb10 > site.local
python3 - "$SIM" <<'EOF'
import sys, yaml
from pathlib import Path
sim = Path(sys.argv[1]); sys.path.insert(0, str(sim / "tests"))
from test_curate import make_data
d = sim / "simdata"; d.mkdir()
make_data(d)
cfg = {"name": "sim", "model": "/shared/sim-model", "source_cache": str(d / "cache"),
       "sources": [{"name": "s1", "kind": "json", "path": str(d / "s1.jsonl"), "problem": "q", "answer": "a",
                    "where": {"keep": "yes"}, "max_problems": 150},
                   {"name": "s2", "kind": "parquet", "path": str(d / "s2.parquet"), "problem": "problem",
                    "answer": "solution", "answer_from": "boxed", "max_problems": 50}],
       "stage_b": {"n": 8, "min_band_prob": 0.25}, "select": {"target_size": 40, "heldout_size": 10, "max_source_share": 0.8},
       "measure": {"shard_problems": 80}}
(sim / "curate/configs/sim.yaml").write_text(yaml.safe_dump(cfg))
# for bin/run-campaign: a second campaign, untouched by the steps below, and its G = 16 variant
(sim / "curate/configs/sim2.yaml").write_text(yaml.safe_dump(dict(cfg, name="sim2", scaling={"sample_size": 30})))
(sim / "curate/configs/sim2_g16.yaml").write_text(yaml.safe_dump(
    {"base": "sim2.yaml", "target": {"group_size": 16},
     "select": {"variant": "g16", "band": [0.03, 0.95], "target_size": 40, "heldout_size": 10}}))
EOF

C=curate/configs/sim.yaml
fail=0
step() { echo "--- bin/curate $*"; bin/curate "$@" > .last.out 2>&1 || { fail=1; cat .last.out; echo "FAILED: $*"; }; tail -n 3 .last.out; }
step pool $C
step submit-measure $C A --fake
step status $C
step plan-b $C
step submit-measure $C B --fake
step estimate $C
step select $C
step report $C
step doctor

echo "--- bin/run-campaign (an unattended run: A, plan-b, B, selections, group-size check), then again"
RC=curate/configs/sim2.yaml
bin/run-campaign $RC --variant curate/configs/sim2_g16.yaml --c-stage 16 --poll 1 -- --fake < /dev/null > .run1.out 2>&1
rc1=$?
tail -n 4 .run1.out
bin/run-campaign $RC --variant curate/configs/sim2_g16.yaml --c-stage 16 --poll 1 -- --fake < /dev/null > .run2.out 2>&1
rc2=$?

R=logs/slurm/measure-sim-sim-model-A
echo "--- checks"
chk() { if eval "$2"; then echo "OK   $1"; else echo "FAIL $1"; fail=1; fi; }
chk "run-campaign: stage A, plan-b, stage B, both selections, group-size check, done" \
    "[ $rc1 = 0 ] && grep -q 'stage B: complete' .run1.out && grep -q 'stage C16: complete' .run1.out && grep -q 'done: ' .run1.out \
     && [ -f data/curation/sim2/sim-model/report.md ] && [ -f data/curation/sim2/sim-model/selections/g16/report.md ] \
     && [ -f data/curation/sim2/sim-model/scaling_C16.json ]"
chk "run-campaign waited on the stage's own Slurm jobs" "grep -q 'squeue -h -u' .stub_calls.log"
chk "run-campaign again: finished stages skipped, nothing submitted" \
    "[ $rc2 = 0 ] && [ \$(grep -c 'submitting' .run2.out) = 0 ] && grep -q 'stage A: complete' .run2.out"
chk "submit.sh written" "[ -f $R/submit.sh ]"
chk "sbatch asked for one GB10 per task, whole nodes, partition batch, 3 at a time" \
    "grep -q -- '--gres=gpu:1 --exclusive --partition=batch --array=0-2%3' .stub_calls.log"
chk "a task output per array task" "[ -f $R/4242_0.out ] && [ -f $R/4242_2.out ]"
chk "page cache dropped before the container started" "grep -q 'page cache' $R/4242_0.out"
chk "container started and removed" "grep -q 'container gb10-.*started' $R/4242_0.out && grep -q 'container gb10-.*removed' $R/4242_0.out"
chk "memory sidecar started" "grep -q -- '--name gb10-.*-mon' .stub_calls.log"
chk "measurement ran inside the container (docker exec ... python3 -m curate measure)" \
    "grep -q 'docker exec -w $SIM .*gb10-.* env -u RAY_ADDRESS python3 -m curate measure' .stub_calls.log"
chk "shard taken from the array task" "grep -q 'shard 2 of 3' $R/4242_2.out"
chk "no containers left" "[ -z \"\$(ls $SIM_STATE)\" ]"
chk "a selection" "[ -f data/curation/sim/sim-model/train.parquet ]"
chk "measurements per model, pool per campaign" "[ -f data/curation/sim/pool.parquet ] && [ -d data/curation/sim/sim-model/measure/A ]"
[ "$fail" = 0 ] && echo "gb10 simulation: all OK ($SIM)" || { echo "gb10 simulation: FAILURES ($SIM)"; exit 1; }
