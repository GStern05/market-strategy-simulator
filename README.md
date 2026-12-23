# Market Strategy Robustness Simulator

A Python tool for evaluating how robust a trading strategy really is, by backtesting it across thousands of statistically generated versions of market history. Simulations run in parallel across CPU cores, and the performance is benchmarked below.

## Overview

A conventional backtest only tests a trading strategy against one historical sequence of events. If a strategy performs well over that period, it is difficult to know whether the result reflects a genuinely robust strategy or whether it benefited from the particular order in which market events happened.

This project takes historical market data and generates thousands of alternative but statistically realistic market histories using a block-bootstrap approach. Resampling blocks of consecutive days, rather than individual days, preserves short-term structure in the data such as volatility clustering. The same trading strategy is then backtested against each simulated history, producing a distribution of returns, drawdowns and other performance measures rather than a single historical result.

## Parallel performance

Each simulation is independent and has its own seed, so the work can be split across CPU cores. A test checks that the serial and parallel versions give exactly the same results.

Results for 10,000 simulations on a laptop with 2 physical cores (4 logical), using the median of 3 runs:

| Version | Runtime | Speedup |
|---|---|---|
| Serial | 150.5s | 1.00x |
| 2 workers | 104.1s | 1.45x |
| 4 workers | 88.0s | 1.71x |
| 8 workers | 91.2s | 1.65x |

![Speedup against number of workers](results/speedup.png)

- 8 workers gave no benefit over 4, as only 4 can run at once.
- Starting the workers took under 0.1s after the first time, so it doesn't explain the limited speedup.
- With 2 workers, both stayed near 100% CPU, so each was probably running slower than serial. Lower clock speeds and shared memory are likely reasons, but I haven't tested this.

Limitations: serial always ran first, there were only 3 repeats, and I only tested on one laptop. Differences of a few percent may just be noise.

## Features

- Loads historical price data, validates it and calculates daily returns
- Generates simulated market histories using a block bootstrap
- Backtests a moving-average strategy on each one
- Calculates returns, volatility, Sharpe ratio, drawdown and win rate
- Compares the historical result with the simulated distribution
- Runs simulations in serial or in parallel

## Tech stack

Python (pandas, NumPy, Matplotlib, multiprocessing), pytest, ruff, mypy, Git

## Setup

Developed with Python 3.14 on Ubuntu (WSL). Clone the repository and set up the environment:

```bash
git clone https://github.com/GStern05/market-strategy-simulator.git
cd market-strategy-simulator
python3 -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running tests

```bash
pytest -v
```

## Running the benchmark

The full benchmark takes over an hour.

```bash
python3 scripts/benchmark.py
python3 scripts/analyse_benchmark.py
python3 scripts/plot_benchmark.py
```