"""Decentralised V2V collision avoidance in SUMO."""

import os

# Arrays here are tiny. One BLAS thread is as fast, and saves about 1 GB of buffers per process.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
