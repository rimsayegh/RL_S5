import gymnasium as gym
from gymnasium import spaces
import numpy as np
import zmq
import json
import torch
import time
import os
import shutil
import pickle

import subprocess
import signal

import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy
from stable_baselines3.common.callbacks import BaseCallback

# 1. Define a custom DQN policy
class CustomDQNPolicy(DQNPolicy):
    def __init__(self,  *args, **kwargs):
        super().__init__(*args, **kwargs, net_arch=[], activation_fn=nn.ReLU)

    def _build_mlp_extractor(self):
        input_size = self.q_net[0].in_features
        hidden1 = 5 * input_size + 8
        hidden2 = 3 * input_size
        hidden3 = 2 * input_size

        # Define Q-network with specified architecture
        self.q_net = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.Tanh(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden3),
            nn.Tanh(),
            nn.Linear(hidden3, self.action_space.n),
            nn.ReLU(),
        )

        # Copy architecture for target network
        self.q_net_target = nn.Sequential(
            nn.Linear(input_size, hidden1),
            nn.Tanh(),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Linear(hidden2, hidden3),
            nn.Tanh(),
            nn.Linear(hidden3, self.action_space.n),
            nn.ReLU(),
        )

    def make_optimizer(self):
        # Override to use RMSprop optimizer
        self.optimizer = optim.RMSprop(self.parameters(), lr=self.lr_schedule(1), alpha=0.99)



# === 3. Epsilon Decay Callback ===
class EpsilonDecayCallback(BaseCallback):
    def __init__(self, epsilon_start=0.1, beta_eps=0.0001, verbose=0):
        super().__init__(verbose)
        self.epsilon = epsilon_start
        self.beta_eps = beta_eps

    def _on_step(self) -> bool:
        self.epsilon = max(0, (1 - self.beta_eps) * self.epsilon)
        self.model.exploration_rate = self.epsilon
        return True
    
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


class CustomTrainingCallback(BaseCallback):
    def __init__(self):
        super().__init__()
        self.x_bg = []
        self.save_path = "data.pkl"
        
    def _on_step(self) -> None:
        # Save the observation and action to X_BG
        obs = self.locals['obs']
        action = self.locals['actions']
        self.x_bg.append((obs.copy(), action))

    def _on_training_end(self):
        with open(self.save_path, "wb") as f:
            pickle.dump(self.x_bg, f)


class Simu5GEnv(gym.Env):

    def __init__(self, n_mec):
        super(Simu5GEnv, self).__init__()
        self.num_episodes = 0
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5560")
        self.replay_buffer = []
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
        print("[Python] Received reward:", reward_msg)
        self.socket.send_string("ACK_REWARD")
        reward = reward_msg["reward"]
        success = reward_msg.get("success", False)
        info = {"success": success}
       

        termineted = False  # Set to True if applicable
        truncated = False   # Set to True if episode ends abnormally
        
        msg = self.socket.recv_json()
        
        if msg.get("done", False):
            #self.socket.send_string("ACK_DONE")
            print("✅ [Python] Received DONE from Simu5G — ending episode.")
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            termineted = True
            #return obs, 0.0, True, False, {}
        else:
            #msg_json = json.loads(msg)
            print("[Python] Received next state:", msg)
            next_state = self._parse_state(msg)
            #return next_state, reward, terminated, truncated, info
        
        """
        next_state_msg = self.socket.recv_json()
        #self.socket.send_string("ACK_NEXT_STATE")
        print("[Python] Received next state:", next_state_msg)
        
        next_state = self._parse_state(next_state_msg)
        """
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

    def _restart_simulation(self):
        # Kill any previous instances of Simu5G
        os.system("killall -q opp_run opp_run_release inet")
        time.sleep(1)

        # Start Simu5G as a subprocess
        self.simu5g_process = subprocess.Popen(
            ["bash", "start.sh"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            preexec_fn=os.setsid
        )
        time.sleep(2)

    def close(self):
        if self.simu5g_process:
            os.killpg(os.getpgid(self.simu5g_process.pid), signal.SIGTERM)
            self.simu5g_process = None
        self.socket.close()
        self.context.term()


def exp_schedule(initial_value, decay=0.99):
    def schedule(progress_remaining):
        return initial_value * (decay ** (1 - progress_remaining))
    return schedule


if __name__ == '__main__':
    

    n = 3
    env = Simu5GEnv(n)
    env.wait_for_handshake()
    model = DQN(policy=CustomDQNPolicy, env=env, learning_rate= exp_schedule(0.01),target_update_interval = 100 , learning_starts = 100, verbose=1)

    # callback = EpisodeLoggingCallback(log_dir="logs/episode_logs", verbose=1)
    callback = CustomTrainingCallback()
    model.learn(total_timesteps=50000)
    #try:
     #   model.learn(total_timesteps=50000, callback=callback)
    # model.save()
    #except KeyboardInterrupt as e:
      #  print('end')