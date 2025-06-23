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
#include <fstream>
#include <string>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>

std::ofstream rewarddata;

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
    success_users =0;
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
/*
void RLCommHandler::sendReward(int user, double delay, double fairness, bool LBD , double LBDThreshold, double distance) {
    const double maxLBD = 1.0;
    const double minLBD = 0;
    //const double maxDelay = 0.5;
    //const double maxPower = 10.0;
    double safe_distance = std::max(distance, 1e-6);  // avoid division by zero
    //double normLBD = std::min(lbd / maxLBD, 1.0);
    //double normDelay = std::min(delay / maxDelay, 1.0);
    //double normPower = std::min(power / maxPower, 1.0);
    double penalty = std::exp(-1.0 / safe_distance);
    double alpha = 1, gamma = 2, delta = 1;
    //double cost = alpha * normLBD + gamma * normDelay + delta * normPower;
    //double reward = std::exp(-cost);


    double penalty_lbd_raw = std::max(0.0, (LBD - LBDThreshold) / LBDThreshold);
    double penalty_lbd = std::min(penalty_lbd_raw, 1.0);

    double reward = 0;
    //check if it success or not !

    std::ifstream file("success.txt");
    std::string line = "False";
    bool success = false;
    if (file.is_open()) {
        //if (std::getline(file, line)) {
           // Remove leading/trailing whitespace
        int currentLine = 0;
        while (std::getline(file, line)) {
           std::cout << "line:"<< line << std::endl;
           if (currentLine == user-1) {
               // Remove whitespace
               line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
               //std::cout << "line:"<< line << std::endl;
               break;
           }
           currentLine++;
        }
       line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
       std::cout << "line:"<< line << std::endl;
        if (line == "True") {
           std::cout << "Successfully allocated." << std::endl;
           success = true;
           success_users ++;
           std::cout << "the reward components:"<< penalty_lbd<< ";" <<penalty << ";" <<fairness<< std::endl;
           reward = 10 - (alpha * penalty_lbd) - (gamma * penalty) - (delta *(1 - fairness)); //I have to normalize it or use indicator function
           std::cout << "line:"<< line << std::endl;

        } else if (line == "False") {
           std::cout << "Failed to be allocated." << std::endl;
           success = false;
           reward = -10;
           std::cout << "line:"<< line << std::endl;

        } else {
            std::cout << "Unexpected value in the first line: " << line << std::endl;
        }


        file.close();
    } else {
       std::cerr << "Failed to open success.txt" << std::endl;
    }


    ///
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
}*/

/*
void RLCommHandler::sendReward(int user, double avgdist, double fairness, bool PreLoad , double LBDThreshold, double distance, double var_before, double var_after) {

    double alpha = 1, gamma = 2, delta = 1;

    double reward = 0;
    //check if it success or not !
    int load_penalize = 0;
    int dist_penalize = 0;
    int fair_penalize = 0;

    std::ifstream file("success.txt");
    std::string line = "False";
    bool success = false;
    if (file.is_open()) {
        //if (std::getline(file, line)) {
           // Remove leading/trailing whitespace
        int currentLine = 0;
        while (std::getline(file, line)) {
           std::cout << "line:"<< line << std::endl;
           if (currentLine == user-1) {
               // Remove whitespace
               line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
               //std::cout << "line:"<< line << std::endl;
               break;
           }
           currentLine++;
        }
       line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
       std::cout << "line:"<< line << std::endl;

       rewarddata.open("reward_log.csv", std::ios::app);

       if (rewarddata.is_open()) {
           rewarddata << std::fixed << std::setprecision(10);

           static bool headerWritten = false;
           if (!headerWritten) {
               rewarddata << "user,avgdist,fairness,PreLoad,PreDistance\n";
               headerWritten = true;
           }

           rewarddata << user << ","
                   << avgdist << ","
                   << fairness << ","
                   << PreLoad << ","
                   << distance << "\n";

           rewarddata.close();
       }
        if (line == "True") {
           std::cout << "Successfully allocated." << std::endl;
           success = true;
           success_users ++;
           if(PreLoad >= 0.6 ){
               load_penalize = 1;
           }
           if(distance > avgdist){
              dist_penalize = 1;
           }
           if(fairness < 0.5){
              fair_penalize = 1;
           }
           reward = 20 - (alpha * load_penalize) - (gamma * dist_penalize) - (delta *fair_penalize); //I have to normalize it or use indicator function
           std::cout << "line:"<< line << std::endl;

        } else if (line == "False") {
           std::cout << "Failed to be allocated." << std::endl;
           success = false;
           reward = -10;
           std::cout << "line:"<< line << std::endl;

        } else {
            std::cout << "Unexpected value in the first line: " << line << std::endl;
        }


        file.close();
    } else {
       std::cerr << "Failed to open success.txt" << std::endl;
    }


    ///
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

void RLCommHandler::sendReward(int user, double avgdist, double fairness, bool PreLoad , double LBDThreshold, double distance, double var_before, double var_after) {

    double alpha = 1, gamma = 2, delta = 1;

    double reward = 0;
    int M =3;
    double S = (M*M)/(M-1);
    double del = var_before - var_after;


    std::ifstream file("success.txt");
    std::string line = "False";
    bool success = false;
    if (file.is_open()) {
        //if (std::getline(file, line)) {
           // Remove leading/trailing whitespace
        int currentLine = 0;
        while (std::getline(file, line)) {
           std::cout << "line:"<< line << std::endl;
           if (currentLine == user-1) {
               // Remove whitespace
               line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
               //std::cout << "line:"<< line << std::endl;
               break;
           }
           currentLine++;
        }
       line.erase(std::remove_if(line.begin(), line.end(), ::isspace), line.end());
       std::cout << "line:"<< line << std::endl;


        if (line == "True") {
           std::cout << "Successfully allocated." << std::endl;
           success = true;
           success_users ++;

           double rew = S * del;
           reward = 1 + std::clamp(rew, -1.0, 1.0);
           //reward = 20 - (alpha * load_penalize) - (gamma * dist_penalize) - (delta *fair_penalize); //I have to normalize it or use indicator function
           std::cout << "line:"<< line << std::endl;

        } else if (line == "False") {
           std::cout << "Failed to be allocated." << std::endl;
           success = false;
           reward = 0;
           std::cout << "line:"<< line << std::endl;

        } else {
            std::cout << "Unexpected value in the first line: " << line << std::endl;
        }


        file.close();
    } else {
       std::cerr << "Failed to open success.txt" << std::endl;
    }

    rewarddata.open("reward_log.csv", std::ios::app);

   if (rewarddata.is_open()) {
      rewarddata << std::fixed << std::setprecision(10);

      static bool headerWritten = false;
      if (!headerWritten) {
          rewarddata << "user, reward, var_before,var_after,S,delta\n";
          headerWritten = true;
      }

      rewarddata << user << ","
              << reward << ","
              << var_before << ","
              << var_after << ","
              << S << ","
              << del << "\n";

      rewarddata.close();
   }

    ///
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

