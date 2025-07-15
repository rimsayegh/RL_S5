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
import copy
import pandas as pd
import wandb
from wandb.integration.sb3 import WandbCallback
import optuna

import subprocess
import signal
import shutil
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy
from stable_baselines3.common.callbacks import BaseCallback
from torch.utils.tensorboard import SummaryWriter
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecNormalize

#from sb3_contrib.common.maskable.utils import ActionMasker
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib import MaskablePPO
from pathlib import Path
script_dir = Path(__file__).resolve().parent
best_mean_reward = -float('inf')  # Global tracker

#custom DQN policy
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

        #target network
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



class EpsilonDecayCallback(BaseCallback):
    def __init__(self, epsilon_start=0.1, beta_eps=0.0001, verbose=0):
        super().__init__(verbose)
        self.epsilon = epsilon_start
        self.beta_eps = beta_eps

    def _on_step(self) -> bool:
        self.epsilon = max(0, (1 - self.beta_eps) * self.epsilon)
        self.model.exploration_rate = self.epsilon
        return True


class TensorboardCallback(BaseCallback):
    def __init__(self, log_dir="/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/S5Py_Agent/ppo_simu5g", verbose=0):
        super().__init__(verbose)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.episode_rewards = []
        self.episode_successes = []
        self.total_tasks = 0
        self.success_tasks = 0

    def _on_step(self) -> bool:
        info = self.locals.get("infos", [{}])
        if info and isinstance(info[0], dict):
            success = info[0].get("success")
            if success is not None:
                self.total_tasks += 1
                if success:
                    self.success_tasks += 1
        return True

    def _on_rollout_end(self) -> None:
        reward = np.sum(self.locals["rewards"])
        self.episode_rewards.append(reward)

        success_rate = (self.success_tasks / self.total_tasks) if self.total_tasks else 0.0
        self.episode_successes.append(success_rate)

        self.writer.add_scalar("Reward/Episode", reward, self.num_timesteps)
        self.writer.add_scalar("SuccessRate/Episode", success_rate, self.num_timesteps)

        # Reset for next episode
        self.total_tasks = 0
        self.success_tasks = 0

    def _on_training_end(self) -> None:
        self.writer.close()


class SaveEveryNEpisodesCallback(BaseCallback):
    def __init__(self, save_freq_episodes, save_path, verbose=1):
        super().__init__(verbose)
        self.save_freq_episodes = save_freq_episodes
        self.save_path = save_path
        self.episode_counter = 0
        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        print("Step callback triggered")
        done_array = self.locals.get("dones")
        print(f"dones: {done_array}")  # Debug
        if done_array is not None and any(done_array):
            self.episode_counter += 1
            if self.episode_counter % self.save_freq_episodes == 0:
                
                path = f"{self.save_path}/model_episode_{self.episode_counter}"
                self.model.save(path)
                if self.verbose:
                    print(f"✅ Model saved to {path}")
        return True

class CustomTrainingCallback(BaseCallback):
    def __init__(self, save_every_episodes=100, verbose: int = 0):
        super().__init__(verbose)
        self.save_every_episodes = save_every_episodes
        self.buffer = []
        self.episode_counter = 0
        self.step_counter = 0
        self.print_limit = 5
        self.base_save_dir = "/home/hela/Documents/XBG"
        os.makedirs(self.base_save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        obs     = self.locals["new_obs"]
        actions = self.locals["actions"]
        rewards = self.locals["rewards"]
        dones   = self.locals["dones"]  # we need this to detect end of episodes

        for env_idx in range(len(actions)):
            transition = {
                "step":   self.step_counter,
                "env_id": env_idx,
                "obs":    obs[env_idx].copy(),
                "action": int(actions[env_idx]),
                "reward": float(rewards[env_idx]),
            }
            self.buffer.append(transition)

            if self.step_counter < self.print_limit:
                print(f"[DBG] step={self.step_counter:04d}  env={env_idx}")
                print("      obs[0:8]:", transition["obs"][:8])
                print("      action  :", transition['action'])
                print("      reward  :", transition['reward'])
                print("-" * 50)

            # if episode is done, count it
            if dones[env_idx]:
                self.episode_counter += 1

                if self.episode_counter % self.save_every_episodes == 0:
                    self._save_buffer(self.episode_counter)

        self.step_counter += 1
        return True

    def _save_buffer(self, episode_number):
        filename = f"data_ep{episode_number}.pkl"
        save_path = os.path.join(self.base_save_dir, filename)
        with open(save_path, "wb") as f:
            pickle.dump(self.buffer, f)
        print(f"[Callback] Saved {len(self.buffer)} transitions → {save_path}")
        self.buffer.clear()  # optional: clear buffer to avoid resaving same data

    def _on_training_end(self):
        if self.buffer:
            self._save_buffer(self.episode_counter)
"""
class CustomTrainingCallback(BaseCallback):
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        os.makedirs("/home/hela/Documents/XBG", exist_ok=True)
        self.buffer       = []
        self.save_path    = "/home/hela/Documents/XBG/data.pkl"
        self.step_counter = 0
        self.print_limit  = 5          # how many steps to echo to stdout

    def _on_step(self) -> bool:
        # keys present in self.locals for PPO runner
        obs     = self.locals["new_obs"]     # ndarray (n_envs, obs_dim)
        actions = self.locals["actions"]     # ndarray (n_envs,)
        rewards = self.locals["rewards"]     # ndarray (n_envs,)

        for env_idx in range(len(actions)):
            transition = {
                "step":   self.step_counter,
                "env_id": env_idx,
                "obs":    obs[env_idx].copy(),
                "action": int(actions[env_idx]),
                "reward": float(rewards[env_idx]),
            }
            self.buffer.append(transition)

            # ── debug print ──
            if self.step_counter < self.print_limit:
                print(f"[DBG] step={self.step_counter:04d}  env={env_idx}")
                # first 8 features just to keep output short
                print("      obs[0:8]:", transition["obs"][:8])
                print("      action  :", transition['action'])
                print("      reward  :", transition['reward'])
                print("-" * 50)

        self.step_counter += 1
        return True

    def _on_training_end(self):
        with open(self.save_path, "wb") as f:
            pickle.dump(self.buffer, f)
        print(f"[Callback] saved {len(self.buffer)} transitions → {self.save_path}")
"""
class Simu5GEnv(gym.Env):

    def __init__(self, n_mec):
        super(Simu5GEnv, self).__init__()
        self.num_episodes = 0
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5560")

        self.context = zmq.Context()
        self.donesocket = self.context.socket(zmq.REP)
        self.donesocket.bind("tcp://*:5555")

       
        self.last_state_msg: dict | None = None
        self.acceptance_ratios = []
        self.replay_buffer = []
        self.total_task = 0
        self.suc_tasks = 0
        self.A_R= 0

        print("✅ Unified socket bound and waiting on port 5560")

        self.action_dim = n_mec
        self.action_space = spaces.Discrete(self.action_dim)

        self.observation_space = spaces.Box(low=-1e10, high=1e10, shape=(6*n_mec+13,), dtype=np.float32)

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
        self.num_episodes += 1

        # List of files to handle
        files_to_manage = [
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/DLdelays.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/LBD.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Load.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/migration.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/output.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/request.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Speed.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/State.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/ualcmp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/ULdelays.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Vehicle.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Vinfo.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Enter.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Interruption.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/loc.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Migrate.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/success.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/device.txt"
        
        ]

            # Save logs if not first episode
        if self.num_episodes > 1:
            self.A_R = self.suc_tasks/self.total_task
            self.acceptance_ratios.append(self.A_R)
            print (f"The acceptance ratio in episode {self.num_episodes -1} is: ", self.A_R)

            self.manage_simulation_logs(files_to_manage=files_to_manage, episode_num=self.num_episodes - 1)

            # Kill previous Simu5G
            os.system("killall -q opp_run opp_run_release")
            time.sleep(20)

            # Restart Simu5G
            self.simu5g_process = subprocess.Popen(
                ["bash", "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/S5Py_Agent/start.sh"]
                #stdout=subprocess.DEVNULL,
                #stderr=subprocess.DEVNULL,
                #preexec_fn=os.setsid
            )
            print(f"🚀 Episode {self.num_episodes} started.")
            self.context = zmq.Context()
            self.socket = self.context.socket(zmq.REP)
            self.socket.bind("tcp://*:5560")           
            print("✅ Unified socket bound and waiting on port 5560")

            time.sleep(100)
            self.wait_for_handshake()
            time.sleep(2)
        else:
            print(f"🚀 Episode {self.num_episodes} started — using already running Simu5G.")

        

        print("[Agent] Waiting for new state from Simu5G...")

        msg = self.socket.recv_json()

        obs = self._parse_state(msg)

        return obs, {}


    def step(self, action):
        termineted = False  # Set to True if applicable
        truncated = False   # Set to True if episode ends abnormally
        MAX_WAIT_TIME_MS = 20 * 60 * 1000

        self.total_task+=1
        print(action)
        # self.socket.send_json({"selected_mec": int(action)})
        self.socket.send_string(f"{int(action)}")
        print("[Python] Sent action:", action)

        
        if self.socket.poll(MAX_WAIT_TIME_MS) == 0:
            print("⏰ [Python] No response from Simu5G after 30 minutes.")
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            termineted = True
            reward = 0
            info = {"success": False}
            return next_state, reward, termineted, truncated, info
            #raise TimeoutError("Simu5G did not respond within 30 minutes.")
        reward_msg = self.socket.recv_json()

        if reward_msg.get("done", False):
            #self.socket.send_string("ACK_DONE")
            print("✅ [Python] Received DONE from Simu5G — ending episode.")
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            termineted = True
            reward = 8
            info = {"success": True}
            if success is True:
                self.suc_tasks+=1
            return next_state, reward, termineted, truncated, info

        else:
            print("[Python] Received reward:", reward_msg)
            self.socket.send_string("ACK_REWARD")
            reward = reward_msg["reward"]
            success = reward_msg.get("success", False)
            info = {"success": success}
            if success is True:
                self.suc_tasks+=1
        

        if self.socket.poll(MAX_WAIT_TIME_MS) == 0:
            print("⏰ [Python] No response from Simu5G after 30 minutes.")
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            termineted = True
            reward = 0
            info = {"success": False}
            return next_state, reward, termineted, truncated, info
            #raise TimeoutError("Simu5G did not respond within 30 minutes.")
        msg = self.socket.recv_json()
        
        if msg.get("done", False):
            #self.socket.send_string("ACK_DONE")
            print("✅ [Python] Received DONE from Simu5G — ending episode.")
            next_state = np.zeros(self.observation_space.shape, dtype=np.float32)
            reward = self.A_R
            termineted = True
            #return obs, 0.0, True, False, {}
        else:
            #msg_json = json.loads(msg)
            print("[Python] Received next state:", msg)
            self.last_state_msg = msg 
            next_state = self._parse_state(msg)
            #return next_state, reward, terminated, truncated, info
      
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

        vec.append(msg["Traffic"]["direction"])
        vec.append(msg["Traffic"]["density"])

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

        self.last_state_msg = msg 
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

    def manage_simulation_logs(self, files_to_manage, episode_num, log_root="/home/hela/Documents/ppo_simu5g/savedmodels"):
        #ep_dir = os.path.join(log_root, f"ep_{episode_num}")
        #os.makedirs(ep_dir, exist_ok=True)
        os.remove("/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/.cmdenv-log")
        #os.remove("/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/results")
        for filepath in files_to_manage:
            if os.path.exists(filepath):
                filename = os.path.basename(filepath)
                #shutil.copy(filepath, os.path.join(ep_dir, filename))
                os.remove(filepath)  # delete original file
        print(f"📁 Logs saved and cleaned for episode {episode_num}")

        results_dir = "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/results"
        extensions_to_delete = [".vec", ".sca", ".vci", ".csv", ".elog"]
        
        if os.path.exists(results_dir):
            for file in os.listdir(results_dir):
                print("Checking file:", file)
                if any(file.endswith(ext) for ext in extensions_to_delete):
                    full_path = os.path.join(results_dir, file)
                    os.remove(full_path)
                    print("Deleted:", full_path)
        else:
            print("❗ Results folder does not exist.")

    # ------------------- NEW --------------------------------
    def get_action_mask(self) -> np.ndarray:
        """
        Return a binary vector of length `self.action_dim`.
        1  => MEC can host the current request
        0  => infeasible (insufficient CPU/RAM/disk or other hard constraint)
        """
        msg = self.last_state_msg        # <-- store the last state you parsed
        req = msg["Requirements"]

        mask = np.zeros(self.action_dim, dtype=np.int8)
        for mec in msg["mec_list"]:
            ok = (mec["cpu"]  >= req["cpuR"]  and
                mec["ram"]  >= req["ramR"]  and
                mec["disk"] >= req["diskR"])
            mask[mec["index"]] = 1 if ok else 0

        # safety net: if *nothing* is feasible, allow all
        if mask.sum() == 0:
            mask[:] = 1

        print("❗Mask: ", mask)
        return mask
    # --------------------------------------------------------


    def close(self):
        files_to_manage = [
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/DLdelays.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/LBD.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Load.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/migration.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/output.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/request.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Speed.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/State.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/ualcmp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/ULdelays.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Vehicle.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Vinfo.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Enter.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Interruption.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/loc.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/Migrate.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/success.txt",
            "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/simulations/NR/mec/alertMultiMec/device.txt"
        
        ]
        self.manage_simulation_logs(files_to_manage=files_to_manage, episode_num=self.num_episodes - 1)
        os.system ("/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/S5Py_Agent/stop.sh")
        self.socket.close()
        self.donesocket.close()
        self.context.term()
        self.simu5g_process = subprocess.Popen(
                ["bash", "/home/hela/Documents/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/samples/simu5g/S5Py_Agent/start.sh"]
                #stdout=subprocess.DEVNULL,
                #stderr=subprocess.DEVNULL,
                #preexec_fn=os.setsid
            )


def exp_schedule(initial_value, decay=0.99):
    def schedule(progress_remaining):
        return initial_value * (decay ** (1 - progress_remaining))
    return schedule

def make_env(idx: int):
    """
    Factory needed by DummyVecEnv; idx lets you pass a different ZMQ port
    if you decide to run multiple envs later.
    """
    def _thunk():
        env = Simu5GEnv(n_mec=3)             # (add zmq_port=… when you parallelise)
        monitored = Monitor(env)  
        # wrap with ActionMasker so the mask is injected in infos
        return ActionMasker(env, lambda _env: _env.get_action_mask())
    return _thunk

import os
os.environ["WANDB_API_KEY"] = "c258a28fb1cda154ac94763d8e7794c9593a3ca8"

def objective(trial):
    global best_mean_reward

    n = 3
    raw_env = DummyVecEnv([make_env(0)])
    raw_env = VecMonitor(raw_env)
    raw_env.env_method("wait_for_handshake")

    model_path = "/home/hela/Documents/ppo_simu5g/models/optuna_trial_0/best_model_ppo_simu5g.zip"
    norm_path = "/home/hela/Documents/ppo_simu5g/models/optuna_trial_0/best_norm.pkl"
    wandb_log_dir = "/home/hela/Documents/wandb_logs"
    # Check if model already exists (i.e., resume training)
    if os.path.exists(model_path) and os.path.exists(norm_path):
        print("🔁 Loading existing model and VecNormalize...")
        env = VecNormalize.load(norm_path, raw_env)
        env.training = True
        env.norm_obs = True
        env.norm_reward = True
        run = wandb.init(project="ppo-RL-MEC", sync_tensorboard=True, dir=wandb_log_dir)

        model = MaskablePPO.load(model_path, env=env)

    else:
        print("🆕 Creating new model and VecNormalize...")
        env = VecNormalize(raw_env, norm_obs=True, norm_reward=True)

        # === Hyperparameter suggestions ===
        learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        gamma = trial.suggest_float("gamma", 0.95, 0.999)
        n_steps = trial.suggest_categorical("n_steps", [64, 128, 256, 512])
        ent_coef = trial.suggest_float("ent_coef", 0.0, 0.05)
        gae_lambda = trial.suggest_float("gae_lambda", 0.8, 1.0)
        clip_range = trial.suggest_float("clip_range", 0.1, 0.3)

        # === Actor-Critic network architecture ===
        n_layers = trial.suggest_int("n_layers", 1, 3)
        layer_size = trial.suggest_categorical("layer_size", [32, 64, 128, 256])
        pi_arch = [layer_size] * n_layers
        vf_arch = [layer_size] * n_layers

        policy_kwargs = {
            "net_arch": [{"pi": pi_arch, "vf": vf_arch}]
        }

        # === Tensorboard logging ===
        base_dir = "/home/hela/Documents/ppo_simu5g"
        trial_dir = os.path.join(base_dir, f"optuna_trial_{trial.number}")
        wandb_log_dir = "/home/hela/Documents/wandb_logs"
        run = wandb.init(project="ppo-RL-MEC", sync_tensorboard=True, dir=wandb_log_dir)

        os.makedirs(trial_dir, exist_ok=True)

        config = {
                "learning_rate": float(learning_rate),
                "gamma": float(gamma),
                "n_steps": int(n_steps),
                "ent_coef": float(ent_coef),
                "gae_lambda": float(gae_lambda),
                "clip_range": float(clip_range),
                "pi_arch": pi_arch,
                "vf_arch": vf_arch,
                #"mean_reward": float(mean_reward)
                }

        with open(os.path.join(trial_dir, "model_config.json"), "w") as f:
                json.dump(config, f, indent=4)

        model = MaskablePPO(
            policy="MlpPolicy",
            env=env,
            policy_kwargs=policy_kwargs,
            tensorboard_log=f"{base_dir}/tb/{run.id}",
            gamma=gamma,
            n_steps=n_steps,
            ent_coef=ent_coef,
            gae_lambda=gae_lambda,
            clip_range=clip_range,
            verbose=1
        )

    callback = CustomTrainingCallback()
    model.learn(
        total_timesteps=5000,
        callback=[callback, WandbCallback(
            log="all",
            model_save_path="/home/hela/Documents/ppo_simu5g/models",
            verbose=1),
            SaveEveryNEpisodesCallback(
                save_freq_episodes=100,
                save_path="/home/hela/Documents/ppo_simu5g/savedmodels",
                verbose=1)],
        log_interval=1,
        reset_num_timesteps=False # Important: continue from existing training
    )

    print("Start the evaluation")
    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=5, deterministic=True)
    env.close()

    if mean_reward > best_mean_reward:
        best_mean_reward = mean_reward
        model_path = os.path.join(trial_dir, "best_model_ppo_simu5g.zip")
        model.save(model_path)
        norm_path = os.path.join(trial_dir, "best_norm.pkl")
        env.save(norm_path)
        ratios = env.venv.get_attr("acceptance_ratios")[0]
        pd.DataFrame(ratios, columns=["acceptance_ratio"]).to_csv(os.path.join(trial_dir, "acceptance_ratios.csv"), index=False)

        """
        config = {
        "learning_rate": float(learning_rate),
        "gamma": float(gamma),
        "n_steps": int(n_steps),
        "ent_coef": float(ent_coef),
        "gae_lambda": float(gae_lambda),
        "clip_range": float(clip_range),
        "pi_arch": pi_arch,
        "vf_arch": vf_arch,
        "mean_reward": float(mean_reward)
        }

        with open(os.path.join(trial_dir, "best_model_config.json"), "w") as f:
            json.dump(config, f, indent=4)

        """
    return mean_reward

"""
def objective(trial):
    global best_mean_reward

    n = 3
    #raw_env = Simu5GEnv(n)
    #raw_env.wait_for_handshake()
    raw_env = DummyVecEnv([make_env(0)])
    raw_env = VecMonitor(raw_env)
    # call wait_for_handshake() inside every env
    raw_env.env_method("wait_for_handshake")

    env = VecNormalize(raw_env, norm_obs= False, norm_reward=False)

    #env = VecNormalize(raw_env, norm_obs=True, norm_reward=False)
    #env.wait_for_handshake()

    # Suggested hyperparameters
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    #train_freq = trial.suggest_categorical("train_freq", [1, 5, 10, 20])
    #target_update_interval = trial.suggest_categorical("target_update_interval", [50, 100, 200])
    gamma = trial.suggest_float("gamma", 0.95, 0.999)

    # Trial-specific log directory
    base_dir = "/home/hela/Documents/ppo_simu5g"
    trial_dir = os.path.join(base_dir, f"optuna_trial_{trial.number}")
    #os.makedirs(base_dir, exist_ok=True)
    run = wandb.init(project="ppo-RL-MEC", sync_tensorboard=True)
    # changed
    model = MaskablePPO(
        policy="MlpPolicy",
        env=env,
        tensorboard_log=f"{base_dir}/tb/{run.id}",
        #train_freq=train_freq,
        #target_update_interval=target_update_interval,
        #learning_starts=50,
        gamma=gamma,
        verbose=1,
        n_steps= 128,
    )


    callback = CustomTrainingCallback()
    model.learn(total_timesteps=10000, callback=[callback, WandbCallback(
        log  = "all",      # scores, losses, videos, grads …
        model_save_path  = "/home/hela/Documents/ppo_simu5g/models",
        verbose = 1,
        ), SaveEveryNEpisodesCallback(save_freq_episodes=500, save_path="/home/hela/Documents/ppo_simu5g/savedmodels", verbose=1)], log_interval=1)

    print("Start the evaluation")
    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=5, deterministic=True)
    env.close()

    # Save best model + its hyperparameters
    if mean_reward > best_mean_reward:
        best_mean_reward = mean_reward
        #model.save("/home/hela/Documents/saved_models/best_model_dqn_simu5g.zip")
        model_path = os.path.join(trial_dir, "best_model_dqn_simu5g.zip")
        model.save(model_path)
        env.save("best_norm.pkl") 
        #ratios = env.acceptance_ratios
        #ratios_path = os.path.join(trial_dir, "acceptance_ratios.csv")
        #pd.DataFrame(ratios, columns=["acceptance_ratio"]).to_csv(ratios_path, index=False)
        ratios = env.venv.get_attr("acceptance_ratios")[0]
        ratios_path = os.path.join(trial_dir, "acceptance_ratios.csv")
        pd.DataFrame(ratios, columns=["acceptance_ratio"]).to_csv(ratios_path, index=False)


        config = {
            "learning_rate": learning_rate,
            #"train_freq": train_freq,
            #"target_update_interval": target_update_interval,
            "gamma": gamma,
            "mean_reward": mean_reward
        }

        config_path = os.path.join(trial_dir, "best_model_config.json")
        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)


    return mean_reward
"""
if __name__ == "__main__":
    print("🧠 Checking PyTorch device...")
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=1)

    print("Best trial:")
    print(study.best_trial)

    print("Best hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"{key}: {value}")

# env = DummyVecEnv([lambda: Simu5GEnv(n=3)])
# env = VecNormalize.load("best_norm.pkl", env)
# model = DQN.load("best.zip", env)
