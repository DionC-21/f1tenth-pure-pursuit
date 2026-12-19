"""Part 6: does smoothing the lidar distance stop KD from hurting?"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wall_follow import run, TIMESTEP

ALPHAS = [1.0, 0.2, 0.05]    # 1.0 = no filter
KDS = [0.0, 0.1, 0.3]
RESULTS_DIR = "results"
PLOT_SECONDS = 5.0           # how much of the lap to show in the steering plot


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    traces = {}

    for alpha in ALPHAS:
        for kd in KDS:
            result = run(render=False, kd=kd, alpha=alpha)
            rows.append({
                "alpha": alpha,
                "kd": kd,
                "finished": result["finished"],
                "lap_time_s": round(result["time"], 2),
                "jitter_rad": round(result["jitter"], 4),
            })
            traces[(alpha, kd)] = result["steers"]
            print(rows[-1])

    with open(os.path.join(RESULTS_DIR, "filter_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    n = int(PLOT_SECONDS / TIMESTEP)
    times = np.arange(n) * TIMESTEP
    fig, axes = plt.subplots(len(ALPHAS), 1, figsize=(9, 6.5), sharex=True, sharey=True)
    for ax, alpha in zip(axes, ALPHAS):
        ax.plot(times, np.degrees(traces[(alpha, 0.1)][:n]), linewidth=0.8)
        label = "no filter" if alpha == 1.0 else f"filter alpha = {alpha}"
        ax.set_title(f"KD = 0.1, {label}", fontsize=10)
        ax.set_ylabel("Steering (deg)")
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Time into the lap (s)")
    fig.suptitle("Wall follower steering in the first 5 seconds")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "filter_steering.png"), dpi=150)


if __name__ == "__main__":
    main()