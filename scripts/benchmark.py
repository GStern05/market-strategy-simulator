"""Benchmark serial vs parallel Monte Carlo runtime."""

from pathlib import Path
from time import perf_counter
from typing import Any

import pandas as pd

from market_robustness.data.loader import load_price_data
from market_robustness.data.returns import calculate_returns
from market_robustness.simulation.monte_carlo import (
    run_monte_carlo_simulation_parallel,
    run_monte_carlo_simulation_serial,
)
from market_robustness.strategy.moving_average import MovingAverageStrategy

TICKER = "AAPL"
START_DATE = "2020-01-01"
END_DATE = "2025-01-01"
INITIAL_CAPITAL = 10_000
BLOCK_SIZE = 20

SIMULATION_COUNTS = [100]
# SIMULATION_COUNTS = [100, 500, 1000, 5000, 10000]
WORKER_COUNTS = [1, 2, 4, 8]
N_REPEATS = 3

OUTPUT_PATH = Path("results/benchmark_results.csv")


def main() -> None:
    # loaded once so download time isn't included in any measurement
    price_data = load_price_data(TICKER, START_DATE, END_DATE)
    returns = calculate_returns(price_data)
    strategy = MovingAverageStrategy(short_window=20, long_window=50)

    rows: list[dict[str, Any]] = []

    for n_sims in SIMULATION_COUNTS:
        for repeat in range(1, N_REPEATS + 1):
            start = perf_counter()
            run_monte_carlo_simulation_serial(
                returns, BLOCK_SIZE, n_sims, strategy, INITIAL_CAPITAL
            )
            runtime = perf_counter() - start

            rows.append(
                {
                    "method": "serial",
                    "n_simulations": n_sims,
                    "n_workers": 1,
                    "repeat": repeat,
                    "runtime_s": runtime,
                }
            )
            print(f"serial   sims={n_sims} repeat={repeat} {runtime:.2f}s")

        for n_workers in WORKER_COUNTS:
            for repeat in range(1, N_REPEATS + 1):
                start = perf_counter()
                run_monte_carlo_simulation_parallel(
                    returns, BLOCK_SIZE, n_sims, strategy, INITIAL_CAPITAL, n_workers
                )
                runtime = perf_counter() - start

                rows.append(
                    {
                        "method": "parallel",
                        "n_simulations": n_sims,
                        "n_workers": n_workers,
                        "repeat": repeat,
                        "runtime_s": runtime,
                    }
                )
                print(
                    f"parallel sims={n_sims} workers={n_workers} "
                    f"repeat={repeat} {runtime:.2f}s"
                )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved {len(df)} rows to {OUTPUT_PATH}")



if __name__ == "__main__":
    main()