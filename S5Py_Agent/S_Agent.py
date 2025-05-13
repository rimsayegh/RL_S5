import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.optim as optim # type: ignore
import random
import numpy as np # type: ignore
from collections import deque

import zmq
import json
import numpy as np
import time

class Simu5GEnv:
    def __init__(self):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.bind("tcp://*:5560")
        print("✅ Unified socket bound and waiting on port 5560")

        self.action_dim = 3

    def wait_for_handshake(self):
        print("⏳ Waiting for handshake from Simu5G...")
        msg = self.socket.recv_string()
        if msg == "READY":
            print("🤝 Received handshake message from Simu5G")
            self.socket.send_string("OK")
        else:
            print("❌ Unexpected handshake message")

    def reset(self):
        print("[Agent] Waiting for new state from Simu5G...")
        msg = self.socket.recv_json()
        #initial_action = {"selected_mec": 0} #test
        #self.socket.send_json(initial_action)
        print("I receive the state: ", msg)
        self.socket.send_string("ACK_STATE")
        return self._parse_state(msg), {}

    def _parse_state(self, msg):
        vec = []

        #  Vehicle info 
        vec.append(msg["vehicle"]["vid"])
        vec.append(msg["vehicle"]["vehicleX"])
        vec.append(msg["vehicle"]["vehicleY"])
        vec.append(msg["vehicle"]["speed_x"])
        vec.append(msg["vehicle"]["speed_y"])
        vec.append(msg["vehicle"]["currentMEC"])
        # LBD info 
        vec.append(msg["lbd"])
        vec.append(msg["lbd_threshold"])

        # MEC list: flat features 
        for mec in msg["mec_list"]:
            vec.append(mec["index"])
            vec.append(mec["cpu"])
            vec.append(mec["ram"])
            vec.append(mec["disk"])
            vec.append(mec["distance"])
            vec.append(mec["load"])

        # Requirements (CPU, RAM, Disk)
        vec.append(msg["Requirements"]["cpuR"])
        vec.append(msg["Requirements"]["ramR"])
        vec.append(msg["Requirements"]["diskR"])

        print("the state vector: ", vec )
        return np.array(vec, dtype=np.float32)
    
    @property
    def observation_space(self):
        class DummySpace:
            def __init__(self, shape):
                self.shape = shape
        return DummySpace((self._state_dim(),))

    @property
    def action_space(self):
        class DummySpace:
            def __init__(self, n):
                self.n = n
        return DummySpace(self.action_dim)

    def _state_dim(self):
        dummy_state, _ = self.reset()
        print("The state dimension: ", len(dummy_state))
        return len(dummy_state)

    def step(self, action):
        self.socket.recv_string()  # Expecting "WAIT_ACTION"
        self.socket.send_json({"selected_mec": action})
        print("[Python] Sent action:", action)

        reward_msg = self.socket.recv_json()
        self.socket.send_string("ACK_REWARD")
        print("[Python] Received reward:", reward_msg)

        reward = reward_msg["reward"]
        success = reward_msg.get("success", False)
        info = {"success": success}
        termineted = False
        truncated = False

        next_state_msg = self.socket.recv_json()
        self.socket.send_string("ACK_NEXT_STATE")
        print("[Python] Received next state:", next_state_msg)
        next_state = self._parse_state(next_state_msg)

        return next_state, reward, termineted, truncated, info

class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 5 * state_dim + 8),
            nn.Tanh(),
            nn.Linear(5 * state_dim + 8, 3 * state_dim),
            nn.ReLU(),
            nn.Linear(3 * state_dim, 2 * state_dim),
            nn.Tanh(),
            nn.Linear(2 * state_dim, action_dim)
        )

    def forward(self, state):
        return self.net(state)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, s, a, r, s_, done):
        self.buffer.append((s, a, r, s_, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s_, d = zip(*batch)
        return (
            torch.FloatTensor(s),
            torch.LongTensor(a),
            torch.FloatTensor(r),
            torch.FloatTensor(s_),
            torch.FloatTensor(d)
        )

    def __len__(self):
        return len(self.buffer)

def select_action(state, epsilon, q_network, action_dim):
    if random.random() < epsilon:
        return random.randint(0, action_dim - 1)
    else:
        with torch.no_grad():
            return q_network(torch.FloatTensor(state).unsqueeze(0)).argmax().item()

def train_one_agent(env, episodes=500, gamma=0.99, batch_size=100, lr=0.01,
                    buffer_capacity=10000, epsilon_start=0.1, epsilon_min=0.01,
                    epsilon_decay=0.0001, target_update_freq=10, burn_in=1000):
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    q_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = optim.RMSprop(q_net.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=1 - 0.0001)

    buffer = ReplayBuffer(buffer_capacity)
    epsilon = epsilon_start
    X_BG = []
    steps = 0

    print("Let's start training...")
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0
        total_tasks = 0
        successful_allocations = 0

        while not done:
            action = select_action(state, epsilon, q_net, action_dim)
            print("The action is:", action)
            next_state, reward, termineted , truncated, info = env.step(action)
            done = termineted or truncated
            total_tasks += 1
            if info.get("success", False):
                successful_allocations += 1

            buffer.push(state, action, reward, next_state, done)
            X_BG.append((state, action))

            state = next_state
            steps += 1
            episode_reward += reward

            if len(buffer) > burn_in:
                s, a, r, s_, d = buffer.sample(batch_size)
                q_values = q_net(s).gather(1, a.unsqueeze(1)).squeeze()
                next_q_values = target_net(s_).max(1)[0]
                target = r + gamma * next_q_values * (1 - d)

                loss = nn.MSELoss()(q_values, target.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                if steps % target_update_freq == 0:
                    target_net.load_state_dict(q_net.state_dict())

            print(f"Episode {ep + 1}/{episodes} — Reward: {episode_reward:.2f} — Epsilon: {epsilon:.3f}")
            epsilon = max(epsilon_min, epsilon - epsilon_decay)

        scheduler.step()
        success_rate = successful_allocations / total_tasks if total_tasks > 0 else 0
        print(f"Episode {ep + 1}/{episodes} — Reward: {episode_reward:.2f} — Success Rate: {success_rate:.2f} — Epsilon: {epsilon:.3f}")

    return q_net, X_BG

def test_agent(env, model, episodes=5, render=False):
    for ep in range(episodes):
        state, _ = env.reset()
        total_reward = 0
        done = False
        while not done:
            if render:
                env.render()
            with torch.no_grad():
                action = model(torch.FloatTensor(state).unsqueeze(0)).argmax().item()
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = next_state
            total_reward += reward
        print(f"[Test] Episode {ep + 1} — Reward: {total_reward:.2f}")
    env.socket.close()
    env.context.term()

import gym # type: ignore
import shap #type: ignore
import pickle
import torch

env = Simu5GEnv()
env.wait_for_handshake()
trained_model, background_dataset = train_one_agent(env)

with open("background_dataset.pkl", "wb") as f:
    pickle.dump(background_dataset, f)

torch.save(trained_model.state_dict(), "trained_dqn.pth")
