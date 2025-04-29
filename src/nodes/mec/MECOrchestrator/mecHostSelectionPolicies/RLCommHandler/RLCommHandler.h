#pragma once
#include "nodes/mec/utils/httpUtils/json.hpp"
#include <zmq.hpp>
//#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <sstream>

class RLCommHandler {
private:
    zmq::context_t context;

    zmq::socket_t sender;   // PUSH to Python (state)
    zmq::socket_t receiver; // PULL from Python (action)
    zmq::socket_t rewardSocket; // PUSH to Python (reward)

public:
    RLCommHandler();                      // Constructor
    ~RLCommHandler();                     // Destructor

    void sendTestMessage();
    void sendState(const nlohmann::json& state);
    nlohmann::json receiveAction(int timeout);
    void sendReward(double lbd, double delay, double power, bool success);
};
