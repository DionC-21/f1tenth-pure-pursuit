import csv
import os

import matplotlib
matplotlib.use("Agg")          # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from pure_pursuit import run, TIMESTEP

LOOKAHEADS = [0.5, 1.0, 1.5]   # metres
RESULTS_DIR = "results"


def point_to_segment(p, a, b):
    """Shortest distance from point p to the line segment from a to b."""
    ab = b - a
    length_sq = np.dot(ab, ab)
    if length_sq == 0.0:                     # a and b are the same point
        return float(np.hypot(*(p - a)))
    t = np.dot(p - a, ab) / length_sq        # how far along the segment, 0 to 1
    t = np.clip(t, 0.0, 1.0)
    closest = a + t * ab
    return float(np.hypot(*(p - closest)))


def cross_track_errors(trail, path):
    """Distance from every trail point to the path, in metres."""
    xy = path[:, :2]
    n = len(xy)
    errors = np.empty(len(trail))
    for k, p in enumerate(trail):
        i = int(np.argmin(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1])))
        before = point_to_segment(p, xy[(i - 1) % n], xy[i])
        after = point_to_segment(p, xy[i], xy[(i + 1) % n])
        errors[k] = min(before, after)
    return errors


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    fig, ax = plt.subplots(figsize=(10, 4.5))

    for lookahead in LOOKAHEADS:
        result = run(lookahead=lookahead, render=False)
        errors = cross_track_errors(result["trail"], result["path"])
        times = np.arange(len(errors)) * TIMESTEP

        rows.append({
            "lookahead_m": lookahead,
            "finished": result["finished"],
            "lap_time_s": round(result["time"], 2),
            "mean_error_m": round(float(errors.mean()), 4),
            "max_error_m": round(float(errors.max()), 4),
        })
        ax.plot(times, errors * 100, linewidth=1, label=f"lookahead {lookahead} m")
        print(rows[-1])

    ax.set_xlabel("Time into the lap (s)")
    ax.set_ylabel("Cross-track error (cm)")
    ax.set_title("Pure pursuit: distance from the raceline at three lookaheads")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "cross_track_error.png"), dpi=150)

    with open(os.path.join(RESULTS_DIR, "lookahead_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()