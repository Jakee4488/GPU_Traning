"""torch.distributed DDP worker process, launched via subprocess by 10_distributed.ipynb.

Not importable as a normal module -- run directly, with RANK/WORLD_SIZE/MASTER_ADDR/
MASTER_PORT set in the environment (the standard torch.distributed launch convention).
It has to live in a real .py file rather than a notebook cell: Windows' multiprocessing
"spawn" start method needs to re-import the worker function in each new process, and a
function defined inside a Jupyter cell has no importable module to re-import from.
"""
import json
import os
import sys

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from storyteller.model import GPT, GPTConfig  # noqa: E402


def main():
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # Every rank builds the identical model (same seed) -- real DDP requires all replicas
    # to start from the same weights, or the averaged gradients would be steering
    # different starting points in different directions.
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=32, block_size=16, n_layer=2, n_embd=32, n_head=4)
    model = GPT(cfg)

    # Each rank gets a DIFFERENT data shard -- this is the "data" in data parallelism.
    torch.manual_seed(100 + rank)
    x = torch.randint(0, 32, (8, 16))
    y = torch.randint(0, 32, (8, 16))

    logits, loss = model(x, y)
    loss.backward()

    sample_param = next(model.parameters())
    local_grad_norm = sample_param.grad.norm().item()

    # Manual all-reduce: sum every parameter's gradient across all ranks, then divide by
    # world_size -- this average is exactly what torch.nn.parallel.DistributedDataParallel
    # does automatically (and overlaps with backward for speed); doing it by hand once
    # makes the mechanism itself the thing being demonstrated.
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= world_size

    synced_grad_norm = sample_param.grad.norm().item()

    print(json.dumps({
        "rank": rank,
        "local_loss": loss.item(),
        "local_grad_norm": local_grad_norm,
        "synced_grad_norm": synced_grad_norm,
    }))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
