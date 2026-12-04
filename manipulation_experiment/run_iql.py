import sys

import numpy as np
import torch

sys.path.append("./iql")
from iql.IQL import IQL
from jetrover_gym.manipulation_env import JetRoverManipulationEnv


MODEL_PATH = "iql/results/models/actor.pth"

def main():
    # Hyperparameters
    expectile = 0.7
    temperature = 3.0
    tau = 0.005
    discount = 0.99
    max_timesteps = 100

    env = JetRoverManipulationEnv()
    state_dim = env.observation_space
    action_dim = env.action_space

    obs, _ = env.reset()

    state_dim = env.state_dim  # == obs["state"].shape[0]
    action_dim = 5

    policy = IQL(state_dim=state_dim,
                 action_dim=action_dim,
                 expectile=expectile,
                 discount=discount,
                 tau=tau,
                 temperature=temperature)

    policy.actor.load_state_dict(torch.load(MODEL_PATH))

    # The policy never saw "cube unknown" states in training, so wait (without moving) until the
    # camera has detected the cube before handing control to the policy.
    for _ in range(5):
        if obs['state'][13] > 0.5:   # cube known
            break
        print("Waiting for the cube to be detected...")
        obs, _, _, _, _ = env.step(np.zeros(5, dtype=np.float32))
    else:
        print("Cube not detected after reset - check the camera / cube placement. Exiting.")
        env.close()
        return

    for _ in range(max_timesteps):
        obs = obs['state']
        action = policy.select_action(obs)
        obs, _, _, _, _ = env.step(action)
        print("ACTION:", action)
    env.close()

if __name__ == "__main__":
    main()
