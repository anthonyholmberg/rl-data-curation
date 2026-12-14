# verl image for the three Dell GB10s (aarch64, Blackwell sm_121, CUDA 13).
#
# Base: NVIDIA's NGC vLLM container, which already has torch, vLLM, flash-attn and FlashInfer
# built for the GB10. This file only ADDS verl and its pure-Python dependencies.
# NVIDIA's builds of torch / vLLM / flash-attn must never be replaced by generic pip wheels,
# so step 1 freezes them and the last step fails the build if anything slipped through.
ARG BASE_IMAGE=nvcr.io/nvidia/vllm:26.11-py3
FROM ${BASE_IMAGE}

# Last verl commit before verl started requiring vLLM 0.34 (verl PR #8780, 2026-11-26).
# The 26.11 base ships vLLM 0.33. Move to a newer verl once an NGC release has vLLM >= 0.34.
ARG VERL_COMMIT=d577845e4e5c55bf8cebb57928e01552b271440c

# 1. Freeze NVIDIA's builds. Any later pip install that wants a different version of these
#    errors out instead of silently replacing them. PIP_CONSTRAINT also applies at runtime.
RUN { pip list --format=freeze \
      | grep -iE '^(torch|torchvision|torchaudio|vllm|flash[-_]attn|flashinfer[-_a-z]*|triton|xformers|transformer[-_]engine|transformers|numpy|nvidia-[a-z0-9-]+|cupy[-_a-z0-9]*)=='; \
      [ -n "${PIP_CONSTRAINT:-}" ] && [ -f "${PIP_CONSTRAINT}" ] && cat "${PIP_CONSTRAINT}"; true; } \
    | sort -u > /etc/pip-protect.txt \
 && echo "Protected packages:" && cat /etc/pip-protect.txt
ENV PIP_CONSTRAINT=/etc/pip-protect.txt

# 2. verl itself, pinned to one commit, installed without its dependency list
#    (that list would try to install its own torch/vLLM versions).
RUN git init -q /opt/verl && cd /opt/verl \
 && git remote add origin https://github.com/verl-project/verl.git \
 && git fetch -q --depth 1 origin ${VERL_COMMIT} && git checkout -q FETCH_HEAD \
 && pip install --no-cache-dir --no-deps --no-build-isolation -e .

# 3. verl's runtime dependencies that the base lacks (verl-core extra at that commit, minus
#    video/VL extras and test tools), plus the reward-function deps used in oellm_grpo.
RUN pip install --no-cache-dir \
      "ray[default]>=2.41.0" "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata \
      "TransferQueue>=0.1.12" pyzmq msgspec accelerate codetiming datasets dill hydra-core \
      pandas peft "pyarrow>=19.0.0" pybind11 pylatexenc wandb tensorboard fastapi uvicorn \
      mathruler cachetools einops nvtx \
      math-verify latex2sympy2_extended jsonschema \
      sortedcontainers   # code problems: LeetCode's import header and many solutions use SortedList

# 4. Fix for checkpoints on NFS: verl creates each checkpoint folder from every node at once, and on
#    NFS a node may not see a folder another node just made (patches/nfs_mkdir.py explains).
COPY patches/nfs_mkdir.py /opt/patches/nfs_mkdir.py
RUN python /opt/patches/nfs_mkdir.py /opt/verl/verl/utils/fs.py

# 5. Fail the build if NVIDIA's torch was replaced or a core import is broken.
RUN python -c "import torch, vllm, flash_attn, ray, tensordict, verl; \
assert 'nv' in torch.__version__, 'torch was replaced: ' + torch.__version__; \
print('OK torch', torch.__version__, '| vllm', vllm.__version__, '| flash_attn', flash_attn.__version__, \
      '| ray', ray.__version__, '| tensordict', tensordict.__version__, '| verl', verl.__version__)"

WORKDIR /work
