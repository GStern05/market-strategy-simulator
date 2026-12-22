"""Measure how long it takes to start and stop worker processes."""

from multiprocessing import Pool
from time import perf_counter

import market_robustness.simulation.monte_carlo  # noqa: F401

if __name__ == "__main__":
    for n_workers in [1, 2, 4, 8]:
        for repeat in range(1, 4):
            start = perf_counter()
            pool = Pool(n_workers)
            pool.close()
            pool.join()
            runtime = perf_counter() - start
            print(f"workers={n_workers} repeat={repeat} {runtime:.2f}s")