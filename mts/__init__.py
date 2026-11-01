"""MoE transformation-supervision pilot (MNIST C4), fixed-recipe six-arm implementation.

Thread limits are set before torch is imported anywhere in this package so that the
protocol's "2 CPU threads" constraint also covers OpenMP/MKL pools.
"""
import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "2")

__all__ = ["config", "data", "rng", "models", "train", "infer", "metrics", "freeze", "campaign", "analysis"]
