# Sites

One folder per cluster: `site.yaml` (hardware, scheduler, paths, vLLM settings) and `site.sh` (runtime: Docker,
Apptainer or a venv), plus whatever else that cluster needs (image recipes, training scripts for comparison runs,
notes). `runtimes/` holds the three runtimes; `lib.sh` loads a site.

| Site | Status |
|---|---|
| `gb10` | working: the three Dell GB10s, Docker |
| `local` | working: this machine, no scheduler (tests, workstations) |
| `leonardo` | to port: hardware filled in, `TODO` for account, partition, paths, environment |
| `lumi` | skeleton: hardware filled in, ROCm image and everything else `TODO` |

How sites work and the porting checklist: [docs/sites.md](../docs/sites.md).
