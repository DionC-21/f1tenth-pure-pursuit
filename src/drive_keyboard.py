import gymnasium as gym
import numpy as np
import pygame


MAX_SPEED = 2.0 # max speed for the car in meters per second
MAX_STEER = 0.25 # radians, around 14 degrees
TIMESTEP = 0.01 

def make_env():
  return gym.make(
    "f1tenth_gym:f1tenth-v0",
    config={
      "map": "Spielberg",
      "num_agents": 1,
      "timestep": TIMESTEP,
      "control_input": ["speed", "steering_angle"],
      "observation_config": {"type": "kinematic_state"}
    },
    render_mode = "human"
  )

def start_pose(env):
  line = env.unwrapped.track.centerline
  return np.array([[line.xs[0], line.ys[0], line.yaws[0]]])

def keys_to_action(keys):
  speed = 0.0
  steer = 0.0
  if keys[pygame.K_UP]:
    speed = MAX_SPEED
  if keys[pygame.K_DOWN]:
    speed = -1.0
  if keys[pygame.K_LEFT]:
    steer = MAX_STEER
  if keys[pygame.K_RIGHT]:
    steer = -MAX_SPEED
  return np.array([[steer, speed]], dtype=np.float32)

def main():
  env = make_env()
  obs, info = env.reset(options={"poses": start_pose(env)})
  env.render()

  done = False
  sim_time = 0.0
  while not done:
    keys = pygame.key.get_pressed()
    if keys[pygame.K_ESCAPE]:
      break
    action = keys_to_action(keys)
    obs, reward, done, truncated, info = env.step(action)
    sim_time += TIMESTEP
    env.render()
  car = obs["agent_0"]
  print(f"Stopped after {sim_time:.1f} s of simulated time")
  print(f"Final position: x={car['pose_x']:.2f} m, y={car['pose_y']:.2f} m")
  env.close()

if __name__ == "__main__":
  main()