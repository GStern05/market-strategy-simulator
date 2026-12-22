import pandas as pd

path = 'results/benchmark_results.csv'

df = pd.read_csv(path)

df1 = (
    df.groupby(["method", "n_simulations", "n_workers"])["runtime_s"]
    .median()
    .reset_index()
)


serial = df1[df1["method"] == "serial"][["n_simulations", "runtime_s"]].rename(
    columns={"runtime_s": "serial_runtime_s"}
)

comparison_serial = pd.merge(df1, serial, on="n_simulations")

comparison_serial["speedup"] = (
    comparison_serial["serial_runtime_s"] / comparison_serial["runtime_s"]
)

comparison_serial["efficiency"] = (
    comparison_serial["speedup"] / comparison_serial["n_workers"]
)

comparison_serial.to_csv("results/benchmark_summary.csv", index=False)