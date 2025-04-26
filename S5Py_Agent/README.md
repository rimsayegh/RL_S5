Read vehivle Speed: 
1-The location Service can access the vehicle Speed. For this reason, using "CircleNotificationSubscription.cc" in the function "handleSubscription()" we read the vehicles speed when it should be migrated.
Using the function "LocationUtils::getSpeed()
2- Save the vehicle ID and the speed in "Speed.txt": (VId, speed(x,y))
3- The orchestrator saves the (VID, speed(x,y), currentMEC) in "State.txt" Using a function "processSpeedFile()"

In the Simu5G side: 
The orchestrator use the RL.cc to access all the features and send the state to the python RL agent: 
1- Read vehicle Location
2- Save info about all MEC hosts ( name, Load , distance, resources(Ram, disck , cpu))
3- Save MEC info using indices
3- Calculate the Load Balancing degree (LBD)
4- Calculate the LBD threshold 
5- Read Vehicle State ( VId, current MEC host, Speed) USING a function "readAndRemoveStateLine()"
6- Build and send RL State: 
   - Write all the features in a json file
   - Send the state (as a json file) to the python RL agent via "ZeroMQ" (using socket)
7- Builds an index_to_name mapping so Simu5G can decode the agent's action index.

State example:
{
  "vid": 1,
  "vehicle": {
    "speed_x": 0.3,
    "speed_y": -0.2,
    "currentMEC": 0
  },
  "mec_list": [
    {
      "index": 0,
      "cpu": 0.5,
      "ram": 512,
      "disk": 1000,
      "distance": 20.1,
      "load": 0.4
    },
    {
      "index": 1,
      "cpu": 0.7,
      "ram": 256,
      "disk": 800,
      "distance": 10.0,
      "load": 0.6
    }
  ],
  "lbd": 0.18,
  "lbd_threshold": 0.24
}

In the Python RL agent side:
1- Greate a Simu5G environment "Simu5GEnv":
   -Connect to the Simu5G simulator by  tcp socket
   -Receive State
   -Send action (via tcp socket)
   -Receive Reward (via tcp socket) 
   -Read the number of host <=> number of possible actions ( dimension of the action)
   -Parse state 
     - It takes the already-parsed dictionary msg,
      - Extracts values from it,
      - Converts them into a flat list (vec), 
      - Returns that list as a NumPy array of type float32.
   -Observation space: shape of the state space 
   -action space 
   -step function: 
      -Select action
      -wait the reward 
      -wait the next state 


   -Neural Network (Q-Network): DQN
      -1 input layer
      -3 fully connected hidden layers
      -1 output layer
      -We use ReLU → Tanh → ReLU as activation functions between the hidden layers.
    Note: ReLU helps learn fast, and Tanh smooths/normalizes the signals to prevent instability.
          Tanh in the middle can prevent exploding gradients that ReLU sometimes causes.
          Alternating activations helps the network capture both linear and nonlinear patterns more effectively.

   -Replay Buffer: 
    This class implements an experience replay buffer, a core component in deep reinforcement learning algorithms like DQN (Deep Q-Network).
    the agent stores its past experiences ((state, action, reward, next_state, done)) in a buffer. During training, it samples random batches of these experiences to break correlations and stabilize learning.

   -Select action: 
      -the ε-greedy strategy used to balance exploration and exploitation in reinforcement learning.
      -With probability ε (epsilon), select a random action → encourages exploration.
      -With probability 1 - ε, select the best action according to the Q-network → exploits learned knowledge.
    
   -Train agent:
      -This function trains a Deep Q-Network (DQN) agent to interact with Simu5G environment using RL. 
      -The goal is to learn a policy that maximizes cumulative rewards over episodes using experience replay and target network stabilization.
      -q_net: Main DQN that is updated every step.
      -target_net: Target network used to calculate stable Q-value targets. It is updated less frequently to stabilize learning.
      Initialize optimizer and replay buffer.

      -Training over episodes:

        -Reset the environment at the start of each episode.

        -Select actions using an ε-greedy strategy.

        -Store experiences (state, action, reward, next_state, done) in the replay buffer.

        -After burn_in steps, start sampling mini-batches from the buffer to update the Q-network:

            -Compute predicted Q-values: Q(s, a)

            -Compute target Q-values: r + γ * max Q(s', a')

            -Use Mean Squared Error (MSE) loss to minimize the difference.

        -Every target_update_freq steps, copy the Q-network weights to the target network.

        -Accumulate rewards and decay ε to reduce exploration over time.

    -Returns:

        -The trained q_net

        -The background dataset X_BG, containing state-action pairs (optional for later analysis or explainability)



Goal:
Training the agent,

Saving the background dataset (for explainability),

Saving the trained model,

Evaluating the trained agent.