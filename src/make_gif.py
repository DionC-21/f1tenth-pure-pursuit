"""Part 5b: save an animated GIF of one pure pursuit lap, seen from above."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from pure_pursuit import run, TIMESTEP

LOOKAHEAD = 0.5        # metres; the best one from Part 4
FRAME_EVERY = 50       # keep one position in every 50 (0.5 s of driving per frame)
FPS = 20               # frames per second in the GIF, so it plays 10x real time
OUT_FILE = os.path.join("results", "lap.gif")


def main():
    result = run(lookahead=LOOKAHEAD, render=False)
    path, trail = result["path"], result["trail"]
    frames = trail[::FRAME_EVERY]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(path[:, 0], path[:, 1], color="0.75", linewidth=1, label="raceline")
    driven, = ax.plot([], [], color="tab:blue", linewidth=2, label="driven so far")
    car, = ax.plot([], [], "o", color="tab:red", markersize=7, label="car")
    clock = ax.text(0.02, 0.04, "", transform=ax.transAxes)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title(f"Pure pursuit lap, lookahead {LOOKAHEAD} m")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()

    def draw(k):
        driven.set_data(frames[:k + 1, 0], frames[:k + 1, 1])
        car.set_data([frames[k, 0]], [frames[k, 1]])
        clock.set_text(f"t = {k * FRAME_EVERY * TIMESTEP:5.1f} s")
        return driven, car, clock

    animation = FuncAnimation(fig, draw, frames=len(frames), blit=True)
    animation.save(OUT_FILE, writer=PillowWriter(fps=FPS), dpi=80)
    print(f"Saved {OUT_FILE} with {len(frames)} frames")


if __name__ == "__main__":
    main()