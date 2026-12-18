import argparse

import gymnasium as gym
import numpy as np

TIMESTEP = 0.01      # seconds of simulated time per step
WHEELBASE = 0.33     # metres between front and rear axles
LOOKAHEAD = 1.0      # metres ahead on the path to aim for
SPEED_GAIN = 0.6     
MAX_STEER = 0.4 

def make_env(render):
    return gym.make(
        "f1tenth_gym:f1tenth-v0",
        config={
            "map": "Spielberg",
            "num_agents": 1,
            "timestep": TIMESTEP,
            "control_input": ["speed", "steering_angle"],
            "observation_config": {
                "type": "features",
                "features": ["pose_x", "pose_y", "pose_theta", "lap_count"],
            },
        },
        render_mode="human" if render else None,
    )

def load_path(env):
    """Return the raceline as an array with one row per waypoint: x, y, speed."""
    line = env.unwrapped.track.raceline
    return np.column_stack([line.xs, line.ys, line.vxs])


def nearest_index(path, x, y):
    """Index of the waypoint closest to the car."""
    dists = np.hypot(path[:, 0] - x, path[:, 1] - y)
    return int(np.argmin(dists))


def goal_index(path, x, y, start, lookahead):
    """Walk forward from `start` to the first waypoint at least `lookahead` away."""
    n = len(path)
    for step in range(n):
        i = (start + step) % n
        if np.hypot(path[i, 0] - x, path[i, 1] - y) >= lookahead:
            return i
    return start


def steering_to(goal_x, goal_y, x, y, theta):
    """Steering angle whose arc passes through the goal point."""
    dx, dy = goal_x - x, goal_y - y
    side = -np.sin(theta) * dx + np.cos(theta) * dy   
    dist_sq = dx * dx + dy * dy
    curvature = 2.0 * side / dist_sq
    return float(np.arctan(WHEELBASE * curvature))


def run(lookahead=LOOKAHEAD, render=True, laps=1):
    """Drive until `laps` laps are done or the car crashes. Returns a summary."""
    env = make_env(render)
    path = load_path(env)
    start = np.array([[path[0, 0], path[0, 1], env.unwrapped.track.raceline.yaws[0]]])
    obs, info = env.reset(options={"poses": start})

    trail = []       
    sim_time = 0.0
    done = False
    while not done and obs["agent_0"]["lap_count"] < laps:
        car = obs["agent_0"]
        x, y, theta = float(car["pose_x"]), float(car["pose_y"]), float(car["pose_theta"])
        trail.append((x, y))

        near = nearest_index(path, x, y)
        goal = goal_index(path, x, y, near, lookahead)
        steer = steering_to(path[goal, 0], path[goal, 1], x, y, theta)
        steer = float(np.clip(steer, -MAX_STEER, MAX_STEER))
        speed = SPEED_GAIN * path[near, 2]

        action = np.array([[steer, speed]], dtype=np.float32)
        obs, reward, done, truncated, info = env.step(action)
        sim_time += TIMESTEP
        if render:
            env.render()

    finished = obs["agent_0"]["lap_count"] >= laps
    env.close()
    return {"finished": bool(finished), "time": sim_time,
            "trail": np.array(trail), "path": path}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--lookahead", type=float, default=LOOKAHEAD)
    args = parser.parse_args()

    result = run(lookahead=args.lookahead, render=not args.no_render)
    if result["finished"]:
        print(f"Lap finished in {result['time']:.2f} s")
    else:
        print(f"Crashed after {result['time']:.2f} s")