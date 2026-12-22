"""Plot speedup against number of workers from the benchmark summary."""

import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/benchmark_summary.csv")
parallel = df[df["method"] == "parallel"]

fig, ax = plt.subplots()

# this loops over each sub-table for each n_simulations value
for n_sims, group in parallel.groupby("n_simulations"):
    print(group["speedup"])
    ax.plot(group["n_workers"], group["speedup"], marker="o", label=f"{n_sims} simulations")

# perfect scaling, for comparison
ax.plot([1, 2, 4, 8], [1, 2, 4, 8], linestyle="--", color="grey", label="Ideal speedup")

ax.set_xticks([1, 2, 4, 8])
ax.set_xlabel("Number of workers")
ax.set_ylabel("Speedup compared with serial")
ax.legend()
fig.savefig("results/speedup.png", dpi=150, bbox_inches="tight")