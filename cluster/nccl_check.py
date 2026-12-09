"""All-reduce bandwidth check across the three containers, through PyTorch's NCCL.

Started by run_nccl_check.sh. Confirms that the containers (not just the host) reach the
RoCE ports, and gives the number that matters for FSDP training: all_reduce bus bandwidth.
"""
import os
import socket
import time

import torch
import torch.distributed as dist


def main():
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    print(f"rank {rank}/{world} on {socket.gethostname()}, NCCL {torch.cuda.nccl.version()}", flush=True)

    x = torch.ones(512 * 1024**2, dtype=torch.bfloat16, device="cuda")  # 1 GiB
    dist.all_reduce(x)
    torch.cuda.synchronize()
    assert x[0].item() == world, f"wrong all_reduce result {x[0].item()} (expected {world})"

    for _ in range(3):  # warm-up
        dist.all_reduce(x)
    torch.cuda.synchronize()
    iters = 10
    start = time.time()
    for _ in range(iters):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    seconds = (time.time() - start) / iters

    size = x.numel() * x.element_size()
    busbw = size / seconds * 2 * (world - 1) / world / 1e9
    if rank == 0:
        print(f"all_reduce of 1 GiB across {world} nodes: {seconds * 1000:.0f} ms, bus bandwidth {busbw:.1f} GB/s")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
