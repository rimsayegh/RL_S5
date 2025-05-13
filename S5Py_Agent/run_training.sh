#!/bin/bash

# === Step 1: Activate Python RL environment ===
source /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/rl-env/bin/activate

echo "✅ Python virtual environment activated."

# === Step 2: Start the Python RL Agent ===
echo "🚀 Starting Python RL agent..."
python /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/S_Agent_sb3.py &
AGENT_PID=$!
echo "✅ Python RL agent running with PID $AGENT_PID."

# WAIT 3 seconds for Python to open sockets
echo "⏳ Waiting for Python agent to initialize ZMQ sockets..."
sleep 3

# === Step 3: Start Simu5G with Cmdenv ===
echo "🚀 Starting Simu5G simulation with Cmdenv..."

cd /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec

# Source the OMNeT++ environment
source /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/setenv

opp_run -u Cmdenv \
-n ../../../../emulation:../../..:../../../../src:../../../../../samples/inet4.5/examples:../../../../../samples/inet4.5/showcases:../../../../../samples/inet4.5/src:../../../../../samples/inet4.5/tests/validation:../../../../../samples/inet4.5/tests/networks:../../../../../samples/inet4.5/tutorials \
-l ../../../../src/simu5g \
-c alertMec \
omnetpp.ini


# === Step 4: After simulation ends ===
echo "🛑 Simulation finished. Killing Python RL agent..."
kill $AGENT_PID

# Deactivate the virtual environment
deactivate

echo "✅ All processes finished. Training episode completed."

