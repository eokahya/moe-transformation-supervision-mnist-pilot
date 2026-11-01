"""Named, independent CPU random streams and precomputed order / Gumbel schedules.

Each stream is a fresh torch.Generator seeded from sha256(seed | name). No stream ever
touches the global RNG, so building or training one arm cannot change another arm's draws.
"""
import hashlib

import numpy as np
import torch

from .config import N_EXPERTS


def stream_seed(base_seed, name):
    digest = hashlib.sha256(f"mts|{int(base_seed)}|{name}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def generator(base_seed, name):
    g = torch.Generator(device="cpu")
    g.manual_seed(stream_seed(base_seed, name))
    return g


def tensor_sha256(t):
    t = t.detach().to("cpu").contiguous()
    h = hashlib.sha256()
    h.update(str(t.dtype).encode())
    h.update(str(tuple(t.shape)).encode())
    h.update(t.numpy().tobytes())
    return h.hexdigest()


def state_sha256(named_tensors):
    """Hash of an ordered mapping name -> tensor (e.g. a state_dict or a sub-module's params)."""
    h = hashlib.sha256()
    for name, t in sorted(named_tensors.items()):
        h.update(name.encode())
        h.update(tensor_sha256(t).encode())
    return h.hexdigest()


def uniform_to_gumbel(u, lo, hi):
    """Bounded FP32 uniform -> standard Gumbel. Finite for every u in [0, 1] including the ends."""
    u = u.to(torch.float32).clamp(min=lo, max=hi)
    return -torch.log(-torch.log(u))


def order_schedule(seed, n_views, epochs):
    g = generator(seed, "order")
    return torch.stack([torch.randperm(n_views, generator=g) for _ in range(epochs)])


def gumbel_schedule(seed, n_views, epochs, clamp):
    g = generator(seed, "gumbel")
    u = torch.rand((epochs, n_views, N_EXPERTS), generator=g, dtype=torch.float32)
    noise = uniform_to_gumbel(u, clamp[0], clamp[1])
    if not torch.isfinite(noise).all():
        raise FloatingPointError("non-finite Gumbel noise after bounded transform")
    return noise


def schedule_hashes(order, noise):
    return {"order_sha256": tensor_sha256(order), "gumbel_sha256": tensor_sha256(noise)}


def numpy_rng(seed):
    return np.random.default_rng(seed)
