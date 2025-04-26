import torch # type: ignore
import torch.nn as nn # type: ignore
import torch.optim as optim # type: ignore
import random
import numpy as np # type: ignore
from collections import deque



import zmq
import json
import numpy as np

class Simu5GEnv:
    def __init__(self):
        context = zmq.Context()

        # Receive state from Simu5G (PULL)
        self.state_receiver = context.socket(zmq.PULL)
        self.state_receiver.bind("tcp://*:5556")  # Simu5G connects here
        print("Simu5G connects to 5556..For state")

        # Send action to Simu5G (PUSH)
        self.action_sender = context.socket(zmq.PUSH)
        self.action_sender.connect("tcp://localhost:5557")  # Simu5G binds here
        print("Simu5G binds to 5557..For action")

        # Receive reward from Simu5G (PULL)
        self.reward_receiver = context.socket(zmq.PULL)
        self.reward_receiver.bind("tcp://*:5558")  # Simu5G connects here
        print("Simu5G connects to 5558..For reward")

        self.last_vid = None
        self.action_dim = 3  # or however many actions you support

    def reset(self):
        print("[Agent] Waiting for new state from Simu5G...")
        #msg = self.state_receiver.recv_json()
        try:
            self.state_receiver.setsockopt(zmq.RCVTIMEO, 100000)  # wait 5 seconds max
            msg = self.state_receiver.recv_json()
        except zmq.Again:
            print("[Agent] Timeout: no state received.")

        #self.last_vid = msg["vid"]
        return self._parse_state(msg), {}

    def _parse_state(self, msg):
        vec = []

        # Vehicle info
        vec.append(msg["vehicle"]["speed_x"])
        vec.append(msg["vehicle"]["speed_y"])

        # LBD info
        vec.append(msg["lbd"])
        vec.append(msg["lbd_threshold"])

        # MEC list: flat features
        for mec in msg["mec_list"]:
            vec.append(mec["cpu"])
            vec.append(mec["ram"])
            vec.append(mec["disk"])
            vec.append(mec["distance"])
            vec.append(mec["load"])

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
        # Estimate the state vector size
        dummy_state, _ = self.reset()
        return len(dummy_state)


    def step(self, action):
        # Send action to Simu5G
        msg = { "selected_mec": action }

        self.action_sender.send_json(msg)
        print("[Python] Sent action:", msg)
        # Wait for reward
        reward_msg = self.reward_receiver.recv_json()
        print("[Python] Received reward:", reward_msg)
        reward = reward_msg["reward"]
        done = False  # You can define done=True if needed
        truncated = False

        # Wait for next state (next RL cycle from Simu5G)
        state_msg = self.state_receiver.recv_json()
        print("[Python] Received state:", msg)
        self.last_vid = state_msg["vid"]
        next_state = self._parse_state(state_msg)

        return next_state, reward, done, truncated, {}

   
# Neural Network (Q-Network)
# Neural Network (Q-Network)
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128),  # Input Layer → Hidden 1
            nn.ReLU(),
            nn.Linear(128, 128),        # Hidden 2
            nn.Tanh(),
            nn.Linear(128, 128),        # Hidden 3
            nn.ReLU(),
            nn.Linear(128, action_dim)  # Output Layer
        )

    def forward(self, state):
        return self.net(state)

# Replay Buffer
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

# ε-greedy action selection
def select_action(state, epsilon, q_network, action_dim):
    if random.random() < epsilon:
        return random.randint(0, action_dim - 1)
    else:
        with torch.no_grad():
            return q_network(torch.FloatTensor(state).unsqueeze(0)).argmax().item()

def train_one_agent(env, episodes=500, gamma=0.99, batch_size=64, lr=1e-3,
                    buffer_capacity=10000, epsilon_start=1.0, epsilon_end=0.1,
                    epsilon_decay=0.995, target_update_freq=10, burn_in=1000):
    #burn_in	Number of steps before starting training (buffer warm-up)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    #q_net: Main DQN that is updated every step.
    #target_net: Target network used to calculate stable Q-value targets. It is updated less frequently to stabilize learning.
    q_net = DQN(state_dim, action_dim)
    target_net = DQN(state_dim, action_dim)
    target_net.load_state_dict(q_net.state_dict())

    optimizer = optim.Adam(q_net.parameters(), lr=lr)
    buffer = ReplayBuffer(buffer_capacity)

    epsilon = epsilon_start
    X_BG = []  # Background dataset

    steps = 0
    print("Let's start training...")
    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        episode_reward = 0

        while not done:
            action = select_action(state, epsilon, q_net, action_dim)
            print("action: ", action)
            #next_state, reward, done, _ = env.step(action)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            buffer.push(state, action, reward, next_state, done)
            X_BG.append((state, action))

            state = next_state
            steps += 1
            episode_reward += reward

            if len(buffer) > burn_in:
                # Sample mini-batch
                s, a, r, s_, d = buffer.sample(batch_size)

                # Q(s, a)
                q_values = q_net(s).gather(1, a.unsqueeze(1)).squeeze()

                # max Q(s', a') from target
                next_q_values = target_net(s_).max(1)[0]
                target = r + gamma * next_q_values * (1 - d)

                # Loss and backprop
                loss = nn.MSELoss()(q_values, target.detach())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                # Update target network
                if steps % target_update_freq == 0:
                    target_net.load_state_dict(q_net.state_dict())
        print(f"Episode {ep + 1}/{episodes} — Reward: {episode_reward:.2f} — Epsilon: {epsilon:.3f}")

        # Decay epsilon
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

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
    env.close()


##
import gym # type: ignore
import shap #type: ignore
import pickle
import torch

env = Simu5GEnv()
trained_model, background_dataset = train_one_agent(env)

# Save background dataset
with open("background_dataset.pkl", "wb") as f:
    pickle.dump(background_dataset, f)

# Save model
torch.save(trained_model.state_dict(), "trained_dqn.pth")

#test_agent(env, trained_model, render=True)
