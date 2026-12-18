import argparse

import gymnasium as gym
import numpy as np

TIMESTEP = 0.01 #seconds of simulated time per step
FOV = 4.7 #lidar field of view
NUM_BEAMS = 1080 #lidar beams per scan

TARGET_DIST = 1.0
LOOKAHEAD = 1.0
BEAM_SIDE = np.radians(90)
BEAM_FRONT = np.radians(45)

KP, KI, KD = 1.0, 0.0, 0.0
MAX_STEER = 0.4
SPEED_STRAIGHT = 4.0
SPEED_TURN = 2.0

class PID:
  def __init__(self, kp, ki, kd, dt):
    self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
    self.integral = 0.0
    self.prev_error = None
  
  def update(self, error):
    self.integral += error * self.dt
    if self.prev_error is None:
      derivative = 0.0
    else:
      derivative = (error - self.prev_error) / self.dt
    self.prev_error = error
    return self.kp * error + self.ki * self.integral + self.kd * derivative

def beam_index(angle):
  return int(round((angle + FOV / 2) / FOV * (NUM_BEAMS - 1)))

def wall_distance(scan):
  a = scan[beam_index(BEAM_FRONT)]
  b = scan[beam_index(BEAM_SIDE)]
  theta = BEAM_SIDE - BEAM_FRONT
  alpha = np.arctan2(a * np.cos(theta) - b, a * np.sin(theta))
  dist_now = b * np.cos(alpha)
  return dist_now + LOOKAHEAD * np.sin(alpha)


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
                "features": ["scan", "pose_x", "pose_y", "lap_count"],
            },
        },
        render_mode="human" if render else None,
    )

def start_pose(env):
    line = env.unwrapped.track.centerline
    return np.array([[line.xs[0], line.ys[0], line.yaws[0]]])

def run(render=True, laps=1):
  # drives until car finishes laps or crashes
  env = make_env(render)
  obs, info = env.reset(options={"poses": start_pose(env)})
  pid = PID(KP, KI, KD, TIMESTEP)

  sim_time = 0.0
  done = False

  while not done and obs["agent_0"]["lap_count"] < laps:
    dist = wall_distance(obs["agent_0"]["scan"])
    error = dist - TARGET_DIST
    steer = float(np.clip(pid.update(error), -MAX_STEER, MAX_STEER))
    speed = SPEED_STRAIGHT if abs(steer) < 0.1 else SPEED_TURN

    action = np.array([[steer, speed]], dtype=np.float32)
    obs, reward, done, truncated, info = env.step(action)
    sim_time += TIMESTEP
    if render:
      env.render()
  finished = obs["agent_0"]["lap_count"] >= laps
  env.close()
  return {"finished": bool(finished), "time": sim_time}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    result = run(render=not args.no_render)
    if result["finished"]:
        print(f"Lap finished in {result['time']:.2f} s")
    else:
        print(f"Crashed after {result['time']:.2f} s")