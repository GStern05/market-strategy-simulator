"""Profile single simulations to find the slowest parts."""

import cProfile
import pstats

from market_robustness.data.loader import load_price_data
from market_robustness.data.returns import calculate_returns
from market_robustness.simulation.monte_carlo import run_single_simulation
from market_robustness.strategy.moving_average import MovingAverageStrategy

N_SIMULATIONS = 500
BLOCK_SIZE = 20
INITIAL_CAPITAL = 10_000

price_data = load_price_data("AAPL", "2020-01-01", "2025-01-01")
returns = calculate_returns(price_data).dropna()
strategy = MovingAverageStrategy(short_window=20, long_window=50)

# warm-up run, so one-off start-up costs aren't measured
run_single_simulation(returns, BLOCK_SIZE, 0, 0, strategy, INITIAL_CAPITAL)

profiler = cProfile.Profile()
profiler.enable()
for seed in range(N_SIMULATIONS):
    run_single_simulation(returns, BLOCK_SIZE, seed, seed, strategy, INITIAL_CAPITAL)
profiler.disable()

stats = pstats.Stats(profiler)
stats.sort_stats("cumulative").print_stats("market_robustness")