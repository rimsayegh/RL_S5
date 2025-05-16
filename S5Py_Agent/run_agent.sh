#!/bin/bash

# Activate the virtual environment
source /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/rl-env/bin/activate

# Run the RL agent
python /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/S_Agent_sb3_upgrade**.py


# WAIT 3 seconds for Python to open sockets
echo "⏳ Waiting for Python agent to initialize ZMQ sockets..."
sleep 3

