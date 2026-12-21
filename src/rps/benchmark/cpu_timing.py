import time
import numpy as np
import torch
from torch import nn

from rps.config import RESCALE_SIZE

def time_measure(model, batch_size=64, n_runs=50, n_warmup=5, seed=42, num_threads=1):
    times = []
    torch.set_num_threads(num_threads)
    model = model.to('cpu')
    model.eval()

    g = torch.Generator().manual_seed(seed)
    w, h = RESCALE_SIZE
    x = torch.randn(batch_size, 3, h, w, generator=g)

    for _ in range(n_warmup):
        with torch.no_grad():
            model(x)

    for _ in range(n_runs):
        start = time.perf_counter()
        with torch.no_grad():
            model(x)
        times.append(time.perf_counter() - start)

    return {
        "mean": np.mean(times),
        "std":  np.std(times) if len(times) > 1 else 0.0,
        "median": np.median(times),
        "all": times,
    }
