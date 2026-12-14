# Model profiles

One file per model: `models/<name>.yaml`. Campaigns name a profile (`model: prelude-9b`), and any command can
measure another one with `--model <name>`: the same campaign, the same problems, a separate folder
(`data/curation/<campaign>/<model>/`). Everything a pass rate depends on that belongs to the model is here; the
hardware settings (memory share, attention backend, time limits) belong to the site (`sites/<site>/site.yaml`).

```yaml
description: what it is
hf_id: org/name               # for `bin/curate fetch`
revision: <commit>            # pin it: a pass rate belongs to one checkpoint
path: "{models}/<folder>"     # {models}: the site's paths.models
params_b: 30                  # billions of parameters (reports; doctor checks that the weights fit)
vllm:                         # one vLLM instance = tensor_parallel_size x pipeline_parallel_size GPUs, one node
  tensor_parallel_size: 2
  pipeline_parallel_size: 1
  dtype: auto
  quantization: null          # e.g. fp8
  extra: {}                   # any other vllm.LLM argument (max_num_seqs, gpu_memory_utilization override, ...)
sites:                        # per-site overrides, merged over the above on that site
  gb10:
    vllm: {quantization: fp8} # e.g. an 80B model that fits a GB10 only in FP8
```

Sizing a new model: bf16 weights take ~2 GB per billion parameters. An instance needs the weights plus room for
the KV cache within `gpu_memory_utilization` of its GPUs; `bin/curate doctor <campaign> --model <name>` does the
arithmetic, and `--gpu` loads it for real. Instances spanning nodes (e.g. an 80B+ model in bf16 on one-GPU
nodes) are not supported yet; the launcher says so.

Profiles in this repo: `prelude-9b`. Add the 30B and 80B+ models here when their checkpoints exist, then run the
smoke sets for them (smoke/README.md).
