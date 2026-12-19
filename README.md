# Pure pursuit path tracking in F1TENTH Gym

Two controllers that drive a simulated 1/10-scale race car around the Spielberg
track, with measurements comparing them.

![One lap with pure pursuit](results/lap.gif)

 **A low-pass filter fixed the twitching, and showed what D is for.** Smoothing
the wall distance (alpha = 0.2) cut steering jitter about five times at the
same lap time. With the filter, KD no longer hurt, but it did not make the car
faster either. D only paid off with a heavy filter (alpha = 0.05): the lag it
added slowed the lap to 116 s with no D, and KD = 0.1 brought it back to 89 s.

![Steering with and without the filter](results/filter_steering.png)

## What is here

- **Wall following with PID** (`src/wall_follow.py`): no map. Two lidar beams
  estimate the distance to the left wall one metre ahead, and a PID controller
  steers to hold it at 1 m.
- **Pure pursuit** (`src/pure_pursuit.py`): follows the track's raceline by
  steering along the arc to a point a fixed lookahead distance ahead.

  **Filter experiment** (`src/filter_experiment.py`): lap time and steering
  jitter for three filter strengths at three values of KD.
- **Experiment** (`src/experiment.py`): cross-track error at three lookaheads.

## Results

| Controller | Map needed | Lookahead (m) | Lap time (s) | Mean error (cm) | Max error (cm) |
|---|---|---|---|---|---|
| Wall following (PID) | none | - | 89.22 | - | - |
| Pure pursuit | raceline | 0.5 | 75.58 | 0.5 | 3.0 |
| Pure pursuit | raceline | 1.0 | 75.62 | 1.1 | 6.7 |
| Pure pursuit | raceline | 1.5 | 75.67 | 2.4 | 12.3 |

![Cross-track error at three lookaheads](results/cross_track_error.png)

Lap times are not a like-for-like comparison: the wall follower switches
between 2 and 4 m/s, and pure pursuit drives at 60% of the raceline's planned
speed.

## What I found

**Longer lookahead cuts corners.** Each 0.5 m of extra lookahead roughly
doubled the cross-track error. On straights all three track the line; the error
appears in corners, where a far goal point pulls the car across the inside. At
2.0 m the car hit the inside wall after 8.6 s.

**The derivative term made the wall follower slower.** Raising KD from 0 to
0.3 took the lap from 89 s to 166 s. The lidar reading has about a centimetre
of noise, and dividing its change by a 0.01 s time step turns that into
steering twitches, which trigger the slower cornering speed.

## Run it

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

python src/drive_keyboard.py     # drive by hand with the arrow keys
python src/wall_follow.py        # PID wall following
python src/pure_pursuit.py       # pure pursuit, add --lookahead 0.5
python src/experiment.py         # writes the plot and results table
python src/compare.py            # writes results/comparison.md
python src/make_gif.py           # writes results/lap.gif
```

Tested on macOS with Python 3.12 and the `v1.0.0` branch of f1tenth_gym.

## Next

- Filter the lidar distance before taking the derivative, then re-test KD.
- Make the lookahead grow with speed and compare with the fixed values.