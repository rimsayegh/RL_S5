#!/bin/bash

echo "🛑 Stopping all Simu5G processes..."

# Kill OMNeT++ simulation processes
killall -q opp_run opp_run_release inet

echo "✅ Simu5G stopped."

