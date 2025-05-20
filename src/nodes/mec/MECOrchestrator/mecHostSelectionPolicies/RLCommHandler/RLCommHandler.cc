/*
 * RLCommHandler.cc
 *
 *  Created on: Apr 22, 2025
 *      Author: rim
 */
#include "RLCommHandler.h"
#include <iostream>
#include <cmath>
#include <chrono>
#include <thread>


RLCommHandler::RLCommHandler()
    : context(1),
      clientSocket(context, zmq::socket_type::req)  // single REQ socket for state, reward, and action
{
    try {
        // --- Step 1: Connect to Python (should already bind)
        clientSocket.connect("tcp://localhost:5560");

        // --- Step 2: Perform handshake
        std::string ready = "READY";
        zmq::message_t handshakeMsg(ready.begin(), ready.end());
        clientSocket.send(handshakeMsg, zmq::send_flags::none);

        zmq::message_t ack;
        clientSocket.recv(ack);
        std::string ackMsg(static_cast<char*>(ack.data()), ack.size());
        if (ackMsg == "OK") {
            std::cout << "[ZMQ] Handshake successful with Python agent.\n";
        } else {
            std::cerr << "[ZMQ] Handshake failed.\n";
        }

    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Initialization failed: " << e.what() << std::endl;
    }
}

RLCommHandler::~RLCommHandler() {
    clientSocket.close();
    context.close();
}

void RLCommHandler::sendTestMessage() {
    nlohmann::json test;
    test["hello"] = "world";
    sendState(test);
}

void RLCommHandler::sendState(const nlohmann::json& state) {
    //try {
        std::string msgStr = state.dump();
        zmq::message_t msg(msgStr.begin(), msgStr.end());
        std::cout << "[ZMQ] Sending state: " << msgStr << std::endl;
        clientSocket.send(msg, zmq::send_flags::none);

       // zmq::message_t response;
        //clientSocket.recv(response);
       // std::string ack(static_cast<char*>(response.data()), response.size());
       // std::cout << "[ZMQ] Python agent acknowledged state with: " << ack << std::endl;

    //} catch (const zmq::error_t& e) {
     //   std::cerr << "[ZMQ Error] Failed to send state: " << e.what() << std::endl;
    //}
}

int RLCommHandler::receiveAction(int timeout_ms) {
    try {
        zmq::message_t actionMsg;
        clientSocket.recv(actionMsg);

        std::string actionStr(static_cast<char*>(actionMsg.data()), actionMsg.size());
        std::cout << "[ZMQ] Received action: " << actionStr << std::endl;
        //return nlohmann::json::parse(actionStr);

        // Convert string to int
        return std::stoi(actionStr);

    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Failed to receive action: " << e.what() << std::endl;
        return -1;  // fallback invalid action
    } catch (const std::exception& e) {
        std::cerr << "[Parse Error] Failed to convert action to int: " << e.what() << std::endl;
        return -1;
    }
}
/*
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
    rewardjson["success"] = success;

    try {
        std::string payload = rewardjson.dump();
        zmq::message_t msg(payload.begin(), payload.end());
        std::cout << "[ZMQ] Sending reward: " << payload << std::endl;
        clientSocket.send(msg, zmq::send_flags::none);

        zmq::message_t reply;
        clientSocket.recv(reply);
        std::string replyStr(static_cast<char*>(reply.data()), reply.size());
        std::cout << "[ZMQ] Received ACK for reward: " << replyStr << std::endl;

    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Failed to send reward: " << e.what() << std::endl;
    }
}
*/

void RLCommHandler::sendReward(int R, double delay, double fairness, bool load) {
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
    rewardjson["success"] = success;

    try {
        std::string payload = rewardjson.dump();
        zmq::message_t msg(payload.begin(), payload.end());
        std::cout << "[ZMQ] Sending reward: " << payload << std::endl;
        clientSocket.send(msg, zmq::send_flags::none);

        zmq::message_t reply;
        clientSocket.recv(reply);
        std::string replyStr(static_cast<char*>(reply.data()), reply.size());
        std::cout << "[ZMQ] Received ACK for reward: " << replyStr << std::endl;

    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Failed to send reward: " << e.what() << std::endl;
    }
}
void RLCommHandler::sendDone() {
    try {
        nlohmann::json doneMsg;
        doneMsg["done"] = true;

        std::string payload = doneMsg.dump();
        zmq::message_t msg(payload.begin(), payload.end());

        std::cout << "[ZMQ] Sending done message to Python agent...\n";
        clientSocket.send(msg, zmq::send_flags::none);

        //zmq::message_t reply;
        //clientSocket.recv(reply);  // Optional: wait for ACK
        //std::string ack(static_cast<char*>(reply.data()), reply.size());
        //std::cout << "[ZMQ] Received ACK for done: " << ack << "\n";
    } catch (const zmq::error_t& e) {
        std::cerr << "[ZMQ Error] Failed to send done: " << e.what() << "\n";
    }
}

