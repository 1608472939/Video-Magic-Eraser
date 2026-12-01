"""Measure a ProPainter invocation from its own repository directory."""

import runpy
import sys
from pathlib import Path
from time import perf_counter

import torch


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    sys.argv = ["inference_propainter.py", *sys.argv[1:]]
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    runpy.run_path(sys.argv[0], run_name="__main__")
    torch.cuda.synchronize()
    print(
        f"elapsed_seconds={perf_counter() - started:.3f} "
        f"peak_allocated_bytes={torch.cuda.max_memory_allocated()} "
        f"peak_reserved_bytes={torch.cuda.max_memory_reserved()}"
    )
