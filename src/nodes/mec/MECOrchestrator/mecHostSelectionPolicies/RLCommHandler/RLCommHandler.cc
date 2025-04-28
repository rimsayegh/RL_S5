/*
 * RLCommHandler.cc
 *
 *  Created on: Apr 22, 2025
 *      Author: rim
 */
#include "RLCommHandler.h"
#include <iostream>
#include <cmath>

RLCommHandler::RLCommHandler()
    : context(1),
      sender(context, zmq::socket_type::push),
      receiver(context, zmq::socket_type::pull),
      rewardSocket(context, zmq::socket_type::push)
{
    try {
        sender.connect("tcp://localhost:5556");   // send state
        receiver.bind("tcp://*:5557");            // receive action
        rewardSocket.connect("tcp://localhost:5558"); // send reward
        std::cout << "[ZMQ] RLCommHandler sockets initialized.\n";
    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Init failed: " << e.what() << std::endl;
    }
}

RLCommHandler::~RLCommHandler() {
    sender.close();
    receiver.close();
    rewardSocket.close();
    context.close();
}

void RLCommHandler::sendTestMessage() {
    nlohmann::json test;
    test["hello"] = "world";
    sendState(test);
}

void RLCommHandler::sendState(const nlohmann::json& state) {
    std::string msgStr = state.dump();
    zmq::message_t msg(msgStr.begin(), msgStr.end());
    try {
        std::cout << "[ZMQ] Sending state: " << msgStr << std::endl;
        //sender.send(msg, zmq::send_flags::none);
        sender.connect("tcp://localhost:5556");
        sender.send(msg, zmq::send_flags::none);
        std::cout <<  "[Simu5G] Sent RL state: " << state.dump() << std::endl;

        delete msg;
    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Sending state failed: " << e.what() << std::endl;
    }
}

nlohmann::json RLCommHandler::receiveAction() {
    zmq::message_t msg;
    try {
        zmq::recv_result_t result = receiver.recv(msg, zmq::recv_flags::none);  ///Wait (block) here until a message is received. Don’t continue until I get something
        //For non blocking mode: receiver.recv(msg, zmq::recv_flags::dontwait);
        if (result) {

            std::cout << "[ZMQ] Received action "<< std::endl;

        } else {
            std::cerr << "[ZMQ] No action received yet.\n";

        }
        std::string reply(static_cast<char*>(msg.data()), msg.size());
        std::cout << "[ZMQ] Received action: " << reply << std::endl;
        return nlohmann::json::parse(reply);
    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Receiving action failed: " << e.what() << std::endl;
        return {};
    }
}

void RLCommHandler::sendReward(double lbd, double delay, double power, bool success) {
    const double maxLBD = 1.0;
    const double maxDelay = 0.5;
    const double maxPower = 10.0;

    double normLBD = std::min(lbd / maxLBD, 1.0);
    double normDelay = std::min(delay / maxDelay, 1.0);
    double normPower = std::min(power / maxPower, 1.0);

    double alpha = 0.3, gamma = 0.3, delta = 0.2;
    double cost = alpha * normLBD + gamma * normDelay + delta * normPower;
    double reward = std::exp(-cost);

    nlohmann::json rewardjson;
    rewardjson["reward"] = reward;
    rewardjson["success"] = success;  // Add success flag to the JSON

    try {
        std::string payload = rewardjson.dump();
        zmq::message_t msg(payload.begin(), payload.end());
        std::cout << "[ZMQ] Sending reward: " << payload << std::endl;
        rewardSocket.send(msg, zmq::send_flags::none);
    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Sending reward failed: " << e.what() << std::endl;
    }
}



