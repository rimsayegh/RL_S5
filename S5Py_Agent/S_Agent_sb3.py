import gymnasium as gym
from gymnasium import spaces
import numpy as np
import zmq
import json
import torch
import time
from stable_baselines3 import DQN
import os
import shutil

from stable_baselines3.common.callbacks import BaseCallback

class EpisodeLoggingCallback(BaseCallback):
    def __init__(self, log_dir="logs/episode_logs", verbose=0):
        super().__init__(verbose)
        self.log_dir = log_dir
        self.episode_num = 0

    def manage_simu5g_logs(self):
        files_to_manage = [
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/DLdelays.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/LBD.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Load.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/migration.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/output.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/request.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Speed.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/State.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/ualcmp.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/ULdelays.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Vehicle.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Vinfo.txt"
        ]
        ep_dir = os.path.join(self.log_dir, f"ep_{self.episode_num}")
        os.makedirs(ep_dir, exist_ok=True)

        for fname in files_to_manage:
            if os.path.exists(fname):
                # Copy the file to the episode folder
                shutil.copy(fname, os.path.join(ep_dir, fname))
                # Then delete the original file
                os.remove(fname)

        if self.verbose > 0:
            print(f"✅ Files saved and deleted for episode {self.episode_num}")

        if self.verbose > 0:
            print(f"✅ Saved and cleared files for episode {self.episode_num}")

    def _on_step(self) -> bool:
        # Check if episode is done
        dones = self.locals.get("dones")
        if dones is not None and any(dones):
            self.manage_simu5g_logs()
            self.episode_num += 1
        return True
    
class Simu5GEnv(gym.Env):

    def __init__(self, n_mec):
        super(Simu5GEnv, self).__init__()
        self.num_episodes = 0
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5560")
        print("✅ Unified socket bound and waiting on port 5560")

        self.action_dim = n_mec
        self.action_space = spaces.Discrete(self.action_dim)

        # You must define observation space properly later
        self.observation_space = spaces.Box(low=-1e10, high=1e10, shape=(6*n_mec+11,), dtype=np.float32)

    def wait_for_handshake(self):
        print("⏳ Waiting for handshake from Simu5G...")
        msg = self.socket.recv_string()
        if msg == "READY":
            print("🤝 Received handshake message from Simu5G")
            self.socket.send_string("OK")
        else:
            print("❌ Unexpected handshake message")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.num_episodes +=1
        print("[Agent] Waiting for new state from Simu5G...")
        msg = self.socket.recv_json()
        # print(json.dumps(msg, indent=2))
        #self.socket.send_string("ACK_STATE")
        obs = self._parse_state(msg)
        return obs, {}

    def step(self, action):

        print(action)
        # self.socket.send_json({"selected_mec": int(action)})
        self.socket.send_string(f"{int(action)}")
        print("[Python] Sent action:", action)

        reward_msg = self.socket.recv_json()
        self.socket.send_string("ACK_REWARD")
        print("[Python] Received reward:", reward_msg)

        reward = reward_msg["reward"]
        success = reward_msg.get("success", False)
        info = {"success": success}

        termineted = False  # Set to True if applicable
        truncated = False   # Set to True if episode ends abnormally

        next_state_msg = self.socket.recv_json()
        self.socket.send_string("ACK_NEXT_STATE")
        print("[Python] Received next state:", next_state_msg)

        next_state = self._parse_state(next_state_msg)
        return next_state, reward, termineted, truncated, info

    def _parse_state(self, msg):
        vec = []

        vec.append(msg["vehicle"]["vid"])
        vec.append(msg["vehicle"]["vehicleX"])
        vec.append(msg["vehicle"]["vehicleY"])
        vec.append(msg["vehicle"]["speed_x"])
        vec.append(msg["vehicle"]["speed_y"])
        vec.append(msg["vehicle"]["currentMEC"])
        vec.append(msg["lbd"])
        vec.append(msg["lbd_threshold"])

        for mec in msg["mec_list"]:
            vec.append(mec["index"])
            vec.append(mec["cpu"])
            vec.append(mec["ram"])
            vec.append(mec["disk"])
            vec.append(mec["distance"])
            vec.append(mec["load"])

        vec.append(msg["Requirements"]["cpuR"])
        vec.append(msg["Requirements"]["ramR"])
        vec.append(msg["Requirements"]["diskR"])

        return np.array(vec, dtype=np.float32)

    def render(self):
        pass  # Optional

    def close(self):
        self.socket.close()
        self.context.term()




if __name__ == '__main__':

    n = 3
    env = Simu5GEnv(n)
    env.wait_for_handshake()

    model = DQN("MlpPolicy", env, verbose=1)

    callback = EpisodeLoggingCallback(log_dir="logs/episode_logs", verbose=1)

    model.learn(total_timesteps=50000, callback=callback)
    # model.save()