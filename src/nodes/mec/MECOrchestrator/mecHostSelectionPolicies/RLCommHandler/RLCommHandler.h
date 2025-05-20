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
    zmq::socket_t clientSocket; // REQ-REP communication (state, action, reward)

public:
    RLCommHandler();                      // Constructor
    ~RLCommHandler();                     // Destructor

    void sendDone();
    void sendTestMessage();
    void sendState(const nlohmann::json& state);
    int receiveAction(int timeout);
    //void sendReward(double lbd, double delay, double power, bool success);
    void sendReward(int R, double delay, double fairness, bool load);
};
