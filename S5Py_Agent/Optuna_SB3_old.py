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
from stable_baselines3.common.evaluation import evaluate_policy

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
    def __init__(self, log_dir="/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/dqn_simu5g", verbose=0):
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


class CustomTrainingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super().__init__(verbose)
        os.makedirs("/home/rim/Documents/XBG", exist_ok=True)
        self.x_bg = []
        self.save_path = "/home/rim/Documents/XBG/data.pkl"
        self.step_counter = 0

    def _on_step(self) -> bool:
        try:
            obs = self.locals.get("obs")
            action = self.locals.get("actions")
            reward = self.locals.get("rewards")
            if obs is not None and action is not None and reward is not None:
                entry = {
                    "step": self.step_counter,
                    "obs": copy.deepcopy(obs),
                    "action": action,
                    "reward": reward
                }
                self.x_bg.append(entry)
                self.step_counter += 1
        except Exception as e:
            print(f"[Callback Error] {e}")
        return True

    def _on_training_end(self):
        try:
            with open(self.save_path, "wb") as f:
                pickle.dump(self.x_bg, f)
            print(f"[Callback] Saved background dataset to {self.save_path}")
        except Exception as e:
            print(f"[Callback Error] Failed to save dataset: {e}")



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
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Vinfo.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Enter.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Interruption.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/loc.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/mecapp.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Migrate.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/success.txt"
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
                ["bash", "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/start.sh"]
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
        
        self.total_task+=1
        print(action)
        # self.socket.send_json({"selected_mec": int(action)})
        self.socket.send_string(f"{int(action)}")
        print("[Python] Sent action:", action)

        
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

    def manage_simulation_logs(self, files_to_manage, episode_num, log_root="/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/simu5g_logs"):
        ep_dir = os.path.join(log_root, f"ep_{episode_num}")
        os.makedirs(ep_dir, exist_ok=True)
        os.remove("/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/.cmdenv-log")
        #os.remove("/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/results")
        for filepath in files_to_manage:
            if os.path.exists(filepath):
                filename = os.path.basename(filepath)
                shutil.copy(filepath, os.path.join(ep_dir, filename))
                os.remove(filepath)  # delete original file
        print(f"📁 Logs saved and cleaned for episode {episode_num}")

        results_dir = "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/results"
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



    def close(self):
        os.system ("stop.sh")
        self.socket.close()
        self.context.term()


def exp_schedule(initial_value, decay=0.99):
    def schedule(progress_remaining):
        return initial_value * (decay ** (1 - progress_remaining))
    return schedule



def objective(trial):
    global best_mean_reward

    n = 3
    env = Simu5GEnv(n)
    env.wait_for_handshake()

    # Suggested hyperparameters
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
    train_freq = trial.suggest_categorical("train_freq", [1, 5, 10, 20])
    target_update_interval = trial.suggest_categorical("target_update_interval", [50, 100, 200])
    gamma = trial.suggest_float("gamma", 0.8, 0.999)

    # Trial-specific log directory
    log_dir = f"dqn_simu5g/optuna_trial_{trial.number}"
    os.makedirs(log_dir, exist_ok=True)

    model = DQN(
        policy=CustomDQNPolicy,
        env=env,
        learning_rate=exp_schedule(learning_rate),
        train_freq=train_freq,
        target_update_interval=target_update_interval,
        learning_starts=50,
        gamma=gamma,
        verbose=0,
        tensorboard_log=log_dir,
    )

    callback = CustomTrainingCallback()
    model.learn(total_timesteps=3000, callback=callback)

    mean_reward, _ = evaluate_policy(model, env, n_eval_episodes=5, deterministic=True)
    env.close()

    # Save best model + its hyperparameters
    if mean_reward > best_mean_reward:
        best_mean_reward = mean_reward
        model.save("best_model_dqn_simu5g.zip")

        config = {
            "learning_rate": learning_rate,
            "train_freq": train_freq,
            "target_update_interval": target_update_interval,
            "gamma": gamma,
            "mean_reward": mean_reward
        }

        with open("best_model_config.json", "w") as f:
            json.dump(config, f, indent=4)

    return mean_reward

if __name__ == "__main__":
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=5)

    print("Best trial:")
    print(study.best_trial)

    print("Best hyperparameters:")
    for key, value in study.best_trial.params.items():
        print(f"{key}: {value}")