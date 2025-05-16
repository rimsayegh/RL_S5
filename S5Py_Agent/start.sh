#!/bin/bash
echo "🚀 Starting Simu5G simulation with Cmdenv..."

cd /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/Simu5G/simulations/NR/mec/alertMultiMec || exit 1

# Load OMNeT++ environment
source /home/rim/Downloads/omnetpp-6.0.1-linux-x86_64/omnetpp-6.0.1/setenv

# Run Simu5G simulation
opp_run -u Cmdenv \
-n ../../../../emulation:../../..:../../../../src:../../../../../samples/inet4.5/examples:../../../../../samples/inet4.5/showcases:../../../../../samples/inet4.5/src:../../../../../samples/inet4.5/tests/validation:../../../../../samples/inet4.5/tests/networks:../../../../../samples/inet4.5/tutorials \
-l ../../../../src/simu5g \
-c alertMec \
omnetpp.ini

