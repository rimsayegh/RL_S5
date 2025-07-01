//
//                  Simu5G
//
// Authors: Giovanni Nardini, Giovanni Stea, Antonio Virdis (University of Pisa)
//
// This file is part of a software released under the license included in file
// "license.pdf". Please read LICENSE and README files before using it.
// The above files and the present reference are part of the software itself,
// and cannot be removed from it.
//

#include "nodes/mec/MECPlatformManager/MecPlatformManager.h"
#include "nodes/mec/VirtualisationInfrastructureManager/VirtualisationInfrastructureManager.h"
#include "nodes/mec/MECOrchestrator/mecHostSelectionPolicies/RLCommHandler/RLCommHandler.h"
#include <chrono>
#include <thread>
#include <future>
#include <vector>
#include <cmath>

#include <fstream>
#include <iostream>
#include <iomanip>
#include "UseFunctions.h"

#include <sstream>
#include <vector>
#include <map>
#include <algorithm>
#include <string>
#include <limits>
#include "RL.h"
#include <zmq.hpp>

#include "InfoFunctions.h"

std::ofstream RsFile_;
std::ofstream UTsFile_;
std::ofstream Track_;
std::ofstream csvFile_;

std::vector<double> pastLBDs_; // Store the past LBD values globally
std::vector<double> pastLoads_;
std::vector<double> pastDistances_;

double PreLoad= 0;


RLCommHandler rlComm;  // single reusable instance

RL::~RL() {
    //rlComm.sendDone();
}

bool simulationShouldEnd() {
    std::cout<<"[Simu5G] Check SimTime:"<< simTime()<<std::endl;
    return simTime() >= 78;
}
inline double calculateDistance(double x1, double y1, double x2, double y2)
{
    return std::sqrt(std::pow(x2 - x1, 2) + std::pow(y2 - y1, 2));
}
void printMECVector(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& vec) {
    for (const auto& item : vec) {
        cModule* module;
        double v1, v2, v3, v4, v5;

        std::tie(module, v1, v2, v3, v4, v5) = item;

        std::cout << "Module: " << (module ? module->getFullPath() : "nullptr")
                  << ", Values: " << v1 << ", " << v2 << ", " << v3 << ", " << v4 << ", " << v5 << std::endl;
    }
}
void buildAndSendRLState(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC, const std::vector<std::tuple<double, double, double>>& REQ,
                         double LBD, double LBDThreshold, double vehicleX, double vehicleY) {


    // 1. Read vehicle state from file
    auto [vid, currentMEC, speed] = readAndRemoveStateLine();

    std::cout << "Vehicle state: vid=" << vid << ", currentMEC=" << currentMEC << ", speed=(" << speed.first << "," << speed.second << std::endl;

    // 2. Build the RL state
    nlohmann::json rlState;
    rlState["vehicle"]["vid"] = vid;
    rlState["vehicle"]["vehicleX"] = vehicleX;
    rlState["vehicle"]["vehicleY"] = vehicleY;
    rlState["vehicle"]["speed_x"] = speed.first;
    rlState["vehicle"]["speed_y"] = speed.second;
    //rlState["vehicle"]["currentMEC"] = currentMEC;

    //Traffic info : direction and density (nb of vehicles per km)
    rlState["Traffic"]["direction"] = 0;

    rlState["Traffic"]["density"] = 33;

    for (const auto& req : REQ) {
        rlState["Requirements"]["cpuR"] = std::get<2>(req);
        rlState["Requirements"]["ramR"] = std::get<0>(req);
        rlState["Requirements"]["diskR"] = std::get<1>(req);
    }

    int index = 0;
    int currentMECIndex = -1;
    rlState["mec_list"] = nlohmann::json::array();  // Ensure it's an array

    for (const auto& mec : MEC) {
        cModule* host = std::get<0>(mec);
        std::string name = host->getFullName();
        std::cout << "name: "<< name << std::endl;
        if (name == currentMEC) {
            currentMECIndex = index;
            std::cout << "currentMECIndex: "<< currentMECIndex << std::endl;
        }

        nlohmann::json mecEntry;
        mecEntry["index"] = index;
        mecEntry["cpu"] = std::get<5>(mec);
        mecEntry["ram"] = std::get<3>(mec);
        mecEntry["disk"] = std::get<4>(mec);
        mecEntry["distance"] = std::get<2>(mec);
        mecEntry["load"] = std::get<1>(mec);

        rlState["mec_list"].push_back(mecEntry);  // Now safe to use
        ++index;
    }


    rlState["vehicle"]["currentMEC"] = currentMECIndex;

    rlState["lbd"] = LBD;
    rlState["lbd_threshold"] = LBDThreshold;

    // 3. Send via ZeroMQ
    //std::cout << "[ZMQ] Preparing to send RL state...\n";
    printMECVector(MEC);
    //rlComm.sendTestMessage();
    rlComm.sendState(rlState);

}

cModule* RL::findBestMecHost(const ApplicationDescriptor& appDesc)
{
    auto start = std::chrono::high_resolution_clock::now();
    cModule* bestHost = nullptr;
    cModule* stpHost = nullptr;
    double maxCompositeScore = -1;
    std::vector<std::tuple<cModule*, double, double, double, double, double>> MEC;
    std::vector<std::tuple< double, double, double>> REQ;

    std::map<int, cModule*> indexToMECMap;

    double Load_After[3];


    int index = 0;
    indexToMECMap.clear();
    // Read Base Stations from BS.txt
    auto baseStations = readBaseStations("BS.txt");


    // Read Vehicle coordinates from Vehicle.txt
    std::string line;
    std::ifstream vehicleFile("Vehicle.txt");
    double vehicleX, vehicleY;
    if (std::getline(vehicleFile, line))
    {
        size_t pos = line.find("[");
        if (pos != std::string::npos)
        {
            size_t endPos = line.find("]");
            std::string coords = line.substr(pos + 1, endPos - pos - 1);
            size_t sep = coords.find(";");
            vehicleX = std::stod(coords.substr(0, sep));
            vehicleY = std::stod(coords.substr(sep + 1));
        }
    }
    vehicleFile.close();

    //Reat the Speed and data rate
    std::ifstream vFile("Vinfo.txt");
        double Speed = 0;
        double DataRate = 0;
        if (std::getline(vFile, line))
        {
            std::stringstream ss(line);
            std::string temp;

            while (ss >> temp) {  // Read words
                if (temp == "Speed:") ss >> Speed;
                if (temp == "DataRate:") ss >> DataRate;
            }
        }
        vFile.close();
        //removeFirstLineFromFile("Vinfo.txt");

    int Flag = 0;

    ///current MEC host
    //auto [vid, currentMEC, speed] = readAndRemoveStateLine();
    //EV << "VID: " << vid << ", Current MEC: " << mecName << ", Speed X: " << speed.first << ", Speed Y: " << speed.second << endl;


    int k = 0;
    ///Save info about all MEC hosts ( name, Load, distance, resources)
    for (auto mecHost : mecOrchestrator_->mecHosts)
    {

        VirtualisationInfrastructureManager* vim = check_and_cast<VirtualisationInfrastructureManager*>(mecHost->getSubmodule("vim"));
        ResourceDescriptor resources = appDesc.getVirtualResources();  // Vehicle's application Requirements
        ResourceDescriptor AvResources = vim->getAvailableResources(); //Available Resources in MEC host
        //bool res = vim->isAllocable(resources.ram, resources.disk, resources.cpu);
        //vim->PrintResources();
        REQ.push_back(std::make_tuple(resources.ram, resources.disk, resources.cpu));

        //Calculate the Load and the Distance
        double load = vim->CalculateLoad();
        Load_After[k]= load;
        k++;
        //Distance
        double distance = 0;

        std::string mecHostName = mecHost->getName();

        for (const auto& baseStation : baseStations)
        {
            if (mecHostName == "mecHost" + baseStation.first.substr(2))
            {
                double bsX = baseStation.second.first;
                double bsY = baseStation.second.second;
                distance = calculateDistance(vehicleX, vehicleY, bsX, bsY);
                break;
            }
        }
        /////Distance

        pastLoads_.push_back(load);
        pastDistances_.push_back(distance);


        MEC.push_back(std::make_tuple(mecHost, load, distance, AvResources.ram, AvResources.disk, AvResources.cpu));

        indexToMECMap[index] = mecHost; // to create an index to MEC map
        stpHost = mecHost;
        ++index;

        RsFile_.open("Load.txt", std::ios::app);  // Open file for appending

        if (RsFile_.is_open()) {
            RsFile_ << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
            RsFile_ << "Time:" << simTime() << " / " <<"The mecHost: " << mecHost->getFullPath() << " has load: " << load << std::endl;
            RsFile_.close();
        }

    }

    double minLoad = 0;
    double maxLoad = 0;
    double minDistance = 0;
    double maxDistance = 0;
    double load_norm = 0;
    double distance_norm = 0;

    if (!pastLoads_.empty()) {
              // Compute min/max dynamically before each allocation
              minLoad = *std::min_element(pastLoads_.begin(), pastLoads_.end());
              maxLoad = *std::max_element(pastLoads_.begin(), pastLoads_.end());

              minDistance = *std::min_element(pastDistances_.begin(), pastDistances_.end());
              maxDistance = *std::max_element(pastDistances_.begin(), pastDistances_.end());

              Flag =1;
           }

    //Calculate the Load Balance degree
    double LBD = calculateLBD(MEC);

    // Store the new LBD in the history
    pastLBDs_.push_back(LBD);


    double meanLBD = calculateMean(pastLBDs_);
    double stdDevLBD = calculateStdDev(pastLBDs_, meanLBD);

    double lamda = 1;
    // Compute the dynamic threshold for LBD
    double LBDThreshold = meanLBD + lamda * stdDevLBD;

    double fairness = calculateFairness(MEC);

    RsFile_.open("LBD.txt", std::ios::app);

    if (RsFile_.is_open()) {

        RsFile_ << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
        RsFile_ << "Time:" << simTime() << " / " <<" LBD is: " << LBD << std::endl;

        RsFile_.close();
    }


    RsFile_.open("LBD.txt", std::ios::app);

    if (RsFile_.is_open()) {

        RsFile_ << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
        RsFile_ << "Threshold: " << LBDThreshold << std::endl;

        RsFile_.close();
    }



    removeFirstLineFromFile("Vehicle.txt");

    ////Send REWARD
    //double load = 10;
    //double fairness = 0.5;
    double delay = 20.0;
    double var_before = 0;
    double var_after = 0;

    //double distance = 10.0;
    if (user >=1){
        var_before= calculateVariance(Load_Before,3);
        var_after= calculateVariance(Load_After,3);
        std::cout << "Load_B: "<< Load_Before[0] << ";" << Load_Before[1] << ";" << Load_Before[2] << std::endl;
        //bool success = (allocation_successful && delay <= maxDelay);
        rlComm.sendReward(user,avgdist, fairness, load_norm, LBDThreshold, distance_norm, var_before, var_after);
        //dist = 0;
        for (int i = 0; i < 3; ++i) {
                Load_Before[i] = 0;
            }
    }

    if (simulationShouldEnd()) {
            //rlComm.sendDone();
            //bestHost= stpHost;
            std::cout<<"SimTime Stop:"<< simTime() << "with "<< stpHost <<std::endl;
            //return bestHost;

        }



    ////Send State
    buildAndSendRLState(MEC, REQ, LBD, LBDThreshold, vehicleX, vehicleY);

   ////Receive Action
    int response = rlComm.receiveAction(2000);  // wait max 2 s

    bestHost = indexToMECMap[response];
    int j=0;
    for (const auto& mec : MEC) {
        cModule* host = std::get<0>(mec);
        std::string nam = host->getFullName();
        std::cout << "name: "<< nam << std::endl;

        Load_Before[j]= std::get<1>(mec);

        std::cout << "Load_Before: "<< Load_Before[j] << std::endl;
        j++;
        if (host == bestHost) {
            double Distance = std::get<2>(mec);
             double PreL = std::get<1>(mec);

            if (pastLoads_.empty()) {
                //double minLoad = maxLoad = load;
                //double minDistance = maxDistance = distance;
                load_norm = 0;
                distance_norm = 0;

            }

            if(maxLoad == minLoad){
                maxLoad += 0.001;
            }
            if(maxDistance == minDistance){
                maxDistance += 1;
            }

            // Compute normalized values
            PreLoad = (PreL - minLoad) / (maxLoad - minLoad);
            dist = (Distance - minDistance) / (maxDistance - minDistance);
            double avdist = (minDistance + maxDistance)/2;
            avgdist = (avdist - minDistance) / (maxDistance - minDistance);

            std::cout << "distance : "<< dist << std::endl;
        }
    }
    succ_user++;
    ////Send Reward
    minDist = 0;
    for (const auto& entry : MEC) {
            double distance = std::get<2>(entry);
            double L = std::get<1>(entry);

            if (distance < minDist) {
                minDist = distance;
            }

        }
     minDist = (minDist - minDistance) / (maxDistance - minDistance);
    //}
    /*if (user >=5){
           //bool success = (allocation_successful && delay <= maxDelay);
           rlComm.sendReward(delay, fairness, LBD, LBDThreshold, dist);
           dist = 0;
       }*/

    user++;
    return bestHost;  ///Based on the Action received


    }

/*void RL::finish(){
    //stc::cout<< "[RL] Destructor called, sending done message to Python. \n";
    rlComm.sendDone();
}*/

