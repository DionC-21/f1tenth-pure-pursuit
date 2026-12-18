
import csv
import os

import wall_follow

RESULTS_DIR = "results"


def main():
    rows = []

    wall = wall_follow.run(render=False)
    rows.append(["Wall following (PID)", "none", "-",
                 f"{wall['time']:.2f}" if wall["finished"] else "crashed", "-", "-"])

    with open(os.path.join(RESULTS_DIR, "lookahead_results.csv")) as f:
        for r in csv.DictReader(f):
            rows.append(["Pure pursuit", "raceline", r["lookahead_m"], r["lap_time_s"],
                         f"{float(r['mean_error_m']) * 100:.1f}",
                         f"{float(r['max_error_m']) * 100:.1f}"])

    header = ["Controller", "Map needed", "Lookahead (m)", "Lap time (s)",
              "Mean error (cm)", "Max error (cm)"]
    lines = ["| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    table = "\n".join(lines)

    with open(os.path.join(RESULTS_DIR, "comparison.md"), "w") as f:
        f.write(table + "\n")
    print(table)


if __name__ == "__main__":
    main()