"""The communication hooks for the gradient all-reduce of DDP: one for PENNY, one for NCCL."""

import time

import torch
import torch.distributed as dist


class HookState:
    def __init__(self, comm=None):
        self.comm = comm  # the PENNY communicator; None for the NCCL hook
        self.seconds = 0.0  # time in the all-reduce, for the measurements
        self.calls = 0


# my function - i added
def _finish_hook(state, start, buffer, world_size):
    state.seconds += time.perf_counter() - start
    state.calls += 1

    # both collectives sum in place
    # DDP expects mean in a completed future
    buffer.div_(world_size)
    future = torch.futures.Future()
    future.set_result(buffer)
    return future


def penny_allreduce_hook(state, bucket):
    """DDP calls this for each bucket of gradients. Returns the mean over all ranks."""
    # Your code here (3B). Return a completed torch.futures.Future with the result.
    # raise NotImplementedError
    buffer = bucket.buffer()
    start = time.perf_counter()
    state.comm.all_reduce(buffer)
    state.comm.wait()
    return _finish_hook(state, start, buffer, state.comm.size)


def nccl_allreduce_hook(state, bucket):
    """The same hook with the NCCL all-reduce of PyTorch. It also waits for the result,
    so that its time is comparable with the time of the PENNY hook."""
    
    # Your code here (3B). Wait for the result before you stop the clock.
    # raise NotImplementedError

    buffer = bucket.buffer()
    world_size = dist.get_world_size()
    start = time.perf_counter()
    dist.all_reduce(buffer)
    torch.cuda.synchronize(buffer.device)
    return _finish_hook(state, start, buffer, world_size)
