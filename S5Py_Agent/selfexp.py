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
import subprocess
import signal
import shutil
from pathlib import Path

import threading
import subprocess
import os
import shutil
import time

import subprocess
import os
import shutil
import time
import json
# --- CONFIGURATION ---
start_script_path = "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/S5Py_Agent/start.sh"
sim_output_dir = "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec"  # where Track.txt etc. are generated
save_dir = "/home/rim/Documents/ITC_Extension/DLBM/lambda 1.5/10UEs"  # where you want to save outputs
#result_files = ["Track.txt", "cost_log.csv", "Score.txt", "LBD.txt"]
result_files = [
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/DLdelays.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/LBD.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Load.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/loc.txt",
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
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Headway.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Interruption.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Migrate.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/device.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Track.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/cost_log.csv",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/vim.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Score.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/success.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Util.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/vector.txt",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/time_log.csv",
            "/home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec/Info_log.csv"

        
        ]
# --- CONTROL ---
num_runs = 3
# Ports
ZMQ_PORT = "5560"


def zmq_communication():
     
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(f"tcp://*:{ZMQ_PORT}")
    print("🟡 ZMQ socket bound on port 5560.")

    for expected in ["READY", "reward", "done"]:
        msg = socket.recv()
        decoded = msg.decode()

        if decoded == "READY":
            print("🤝 Received handshake: READY")
            socket.send_string("OK")
        else:
            try:
                data = json.loads(decoded)
                print(f"📦 Received JSON: {data}")
                #socket.send_string("ACK")
            except Exception as e:
                print("❌ Error decoding JSON:", e)

    socket.close()
    context.term()


def manage_simulation_logs(files_to_manage, episode_num, log_root="/home/rim/Documents/ITC_Extension/Compare_RL/MATM/120UEs"):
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


# --- MAIN LOOP ---
for run_id in range(1, num_runs + 1):  # Try one first, then increase
    print(f"\n🚀 Starting Simulation Run #{run_id}")

    # 1. Start ZMQ listener in a background thread
    zmq_thread = threading.Thread(target=zmq_communication)
    zmq_thread.start()

    # 2. Start Simu5G (this will connect to ZMQ)
    sim_proc = subprocess.Popen(["bash", start_script_path])

    # 3. Wait for simulation to complete
    sim_proc.wait()
    #zmq_thread.join()

    print("✅ Simulation completed.")

    # 4. Save outputs
    #run_folder = os.path.join(save_dir, f"run_{run_id}")
    #os.makedirs(run_folder, exist_ok=True)

    manage_simulation_logs(files_to_manage=result_files, episode_num=run_id)

    print(f"✅ Run #{run_id} complete.\n{'-'*50}")