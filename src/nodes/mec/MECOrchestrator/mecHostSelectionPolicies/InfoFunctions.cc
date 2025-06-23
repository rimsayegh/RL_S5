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
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>
#include <map>
#include <random>
#include <iostream>
#include <sys/stat.h>
#include "common/binder/Binder.h"
#include "nodes/mec/utils/httpUtils/json.hpp"
#include <sstream>
#include <zmq.hpp>

using namespace omnetpp;
using namespace inet;
using namespace std;

std::ofstream CSVFile;


double calculateVariance(const double arr[], int size) {
    if (size == 0) return 0.0;

    double sum = 0.0;
    for (int i = 0; i < size; ++i)
        sum += arr[i];

    double mean = sum / size;

    double variance = 0.0;
    for (int i = 0; i < size; ++i)
        variance += pow(arr[i] - mean, 2);

    return variance / size;  // Use '/ (size - 1)' for sample variance
}


//Write in a csv file
void writeToCSV(simtime_t time, std::string Type, double Vehicle_x, double Vehicle_y, double Speed, double DataRate,double Distance1,double Distance2,double Distance3, double Min_Distance, double Max_Distance, double MEC_Load1,double MEC_Load2, double MEC_Load3, double Min_Load, double Max_Load, double LBD,
                double CF1, double CF2, cModule* Best_MEC, double alpha, double betta, double lamda) {
    CSVFile.open("metrics_log.csv", std::ios::app);

    if (CSVFile.is_open()) {
        CSVFile << std::fixed << std::setprecision(10);

        static bool headerWritten = false;
        if (!headerWritten) {
            CSVFile << "Time,Type,Vehicle_x,Vehicle_y,Speed,DataRate,Distance1,Distance2,Distance3,Min_Distance,Max_Distance,MEC_Load,Min_Load,Max_Load,LBD,CF1,CF2,Best_MEC,alpha,betta,lamda\n";
            headerWritten = true;
        }

        CSVFile << time << ","
                << Type << ","
                << Vehicle_x << ","
                << Vehicle_y << ","
                << Speed << ","
                << DataRate << ","
                << Distance1 << ","
                << Distance2 << ","
                << Distance3 << ","
                << Min_Distance << ","
                << Max_Distance << ","
                << MEC_Load1 << ","
                << MEC_Load2 << ","
                << MEC_Load3 << ","
                << Min_Load << ","
                << Max_Load << ","
                << LBD << ","
                << CF1 << ","
                << CF2 << ","
                << Best_MEC << ","
                << alpha << ","
                << betta << ","
                << lamda << "\n";

        CSVFile.close();
    } else {
        EV << "Error: Could not open CSV file!" << endl;
    }
}

//Read the locations of BSs
std::vector<std::pair<std::string, std::pair<double, double>>> readBaseStations(const std::string &filename) {
    std::ifstream bsFile(filename);
    std::vector<std::pair<std::string, std::pair<double, double>>> baseStations;

    if (!bsFile.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        return baseStations;  // Return empty vector if file cannot be opened
    }

    std::string line;
    while (std::getline(bsFile, line)) {
        size_t pos = line.find(":");
        if (pos == std::string::npos) continue; // Skip invalid lines

        std::string bsName = line.substr(0, pos);
        size_t coordStart = line.find("[");

        if (coordStart != std::string::npos) {
            size_t coordEnd = line.find("]");
            if (coordEnd == std::string::npos) continue; // Skip invalid lines

            std::string coords = line.substr(coordStart + 1, coordEnd - coordStart - 1);
            size_t sep = coords.find(";");
            if (sep == std::string::npos) continue; // Skip invalid lines

            try {
                double x = std::stod(coords.substr(0, sep));
                double y = std::stod(coords.substr(sep + 1));
                baseStations.emplace_back(bsName, std::make_pair(x, y));
            } catch (const std::exception &e) {
                std::cerr << "Error parsing coordinates for " << bsName << ": " << e.what() << std::endl;
                continue;
            }
        }
    }

    bsFile.close();
    return baseStations;
}


// Function to remove the first line from a given file
void removeFirstLineFromFile(const std::string& filename) {
    std::ifstream inFile(filename);
    std::ofstream tempFile("Vehicle_temp.txt");

    if (!inFile.is_open() || !tempFile.is_open()) {
        std::cerr << "Error: Unable to open file " << filename << std::endl;
        return;
    }

    std::string line;
    bool isFirstLine = true;

    while (std::getline(inFile, line)) {
        if (isFirstLine) {
            isFirstLine = false;
            continue;  // Skip the first line
        }
        tempFile << line << std::endl;
    }

    inFile.close();
    tempFile.close();

    // Replace original file with the new file
    if (std::remove(filename.c_str()) != 0) {
        std::cerr << "Error: Unable to delete original file " << filename << std::endl;
        return;
    }

    if (std::rename("Vehicle_temp.txt", filename.c_str()) != 0) {
        std::cerr << "Error: Unable to rename temporary file" << std::endl;
    }
}


double calculateLoadBalancingDegree(const std::vector<std::tuple<cModule*, double, double, double, double>>& bestHosts) {
    int K = bestHosts.size();
    if (K == 0) return 0.0;  // Avoid division by zero

    // Step 1: Compute the mean Load
    double sumLoad = 0.0;
    for (const auto& entry : bestHosts) {
        sumLoad += std::get<1>(entry);  // Load is the 2nd element in the tuple
    }
    double meanLoad = sumLoad / K;

    // Step 2: Compute the variance (LBD formula)
    double variance = 0.0;
    for (const auto& entry : bestHosts) {
        variance += pow(std::get<1>(entry) - meanLoad, 2);  // Load is the 2nd element
    }
    double loadBalancingDegree = variance / K;

    return loadBalancingDegree;
}

double calculateLBD(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC) {
    int K = MEC.size();
    if (K == 0) return 0.0;  // Avoid division by zero

    // Step 1: Compute the mean Load
    double sumLoad = 0.0;
    for (const auto& entry : MEC) {
        sumLoad += std::get<1>(entry);  // Load is the 2nd element in the tuple
    }
    double meanLoad = sumLoad / K;

    // Step 2: Compute the variance (LBD formula)
    double variance = 0.0;
    for (const auto& entry : MEC) {
        variance += pow(std::get<1>(entry) - meanLoad, 2);  // Load is the 2nd element
    }
    double loadBalancingDegree = variance / K;

    return loadBalancingDegree;
}

double calculateFairness(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC){
    int K = MEC.size();
    if (K == 0) return 0.0;  // Avoid division by zero

    // Step 1: Compute the mean Load
    double sumLoad = 0.0;
    for (const auto& entry : MEC) {
        sumLoad += std::get<1>(entry);  // Load is the 2nd element in the tuple
    }

    // Step 2: Compute the variance (LBD formula)
    double sumLoad_sq = 0.0;
    for (const auto& entry : MEC) {
        sumLoad_sq += pow(std::get<1>(entry),2);  // Load is the 2nd element
    }
    double fairness = pow(sumLoad,2) / (K*sumLoad_sq);

    return fairness;
}


double calculateFair(const std::vector<std::tuple<cModule*, double, double>>& MEC){
    int K = MEC.size();
    if (K == 0) return 0.0;  // Avoid division by zero

    // Step 1: Compute the mean Load
    double sumLoad = 0.0;
    for (const auto& entry : MEC) {
        sumLoad += std::get<1>(entry);  // Load is the 2nd element in the tuple
    }

    // Step 2: Compute the variance (LBD formula)
    double sumLoad_sq = 0.0;
    for (const auto& entry : MEC) {
        sumLoad_sq += pow(std::get<1>(entry),2);  // Load is the 2nd element
    }
    double fairness = pow(sumLoad,2) / (K*sumLoad_sq);

    return fairness;
}

double calculateMean(const std::vector<double>& values) {
    if (values.empty()) return 0.0;
    return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

double calculateStdDev(const std::vector<double>& values, double mean) {
    if (values.size() < 2) return 0.0;
    double variance = 0.0;
    for (double val : values) {
        variance += pow(val - mean, 2);
    }
    return sqrt(variance / values.size());
}


void processSpeedFile(cModule* currentMEC) {
    std::ifstream inputFile("Speed.txt");
    std::ofstream tempFile("temp.txt");
    std::ofstream outputFile("State.txt", std::ios::app);

    std::string line;
    bool firstLineProcessed = false;

    if (inputFile.is_open() && tempFile.is_open() && outputFile.is_open()) {
        while (std::getline(inputFile, line)) {
            if (!firstLineProcessed) {
                std::string mecName = currentMEC ? currentMEC->getFullName() : "UnknownMEC";
                std::string newLine = line + "; CurrentMEC: " + mecName;

                outputFile << newLine << std::endl;
                firstLineProcessed = true;
            } else {
                tempFile << line << std::endl;
            }
        }

        inputFile.close();
        tempFile.close();
        outputFile.close();

        std::remove("Speed.txt");
        std::rename("temp.txt", "Speed.txt");
    } else {
        EV_ERROR << "Failed to open one or more files in processSpeedFile()" << endl;
    }
}


// Function to extract and delete the first line in State.txt
std::tuple<int, std::string, std::pair<double, double>> readAndRemoveStateLine() {
    std::ifstream inputFile("State.txt");
    std::ofstream tempFile("temp.txt");
    std::ifstream MFile("Migrate.txt");

    std::string line;
    bool firstLineProcessed = false;

    int vid = -1;
    std::string currentMEC = "";
    double speedX = 0.0, speedY = 0.0;

    if (inputFile.is_open() && tempFile.is_open() && MFile.is_open()) {
        std::cout << "Heree1111 " << std::endl;
        while (std::getline(inputFile, line)) {
            if (!firstLineProcessed) {
                // Example line: VId: 12;Speed: [5.4;2.1]; CurrentMEC: mecHost3
                std::stringstream ss(line);
                std::string token;
                std::cout << "Heree222 " << std::endl;
                while (std::getline(ss, token, ';')) {
                    if (token.find("VId:") != std::string::npos) {
                        std::cout << "Heree222111 " << std::endl;
                        vid = std::stoi(token.substr(token.find(":") + 1));
                    }
                    if (token.find("Speed:") != std::string::npos) {
                        std::cout << "Heree222222 " << std::endl;
                        size_t open = token.find("[");
                        size_t semi = token.find(",", open);
                        size_t close = token.find("]", semi);
                        if (open != std::string::npos && semi != std::string::npos && close != std::string::npos) {
                                std::string speedX_str = token.substr(open + 1, semi - open - 1);
                                std::string speedY_str = token.substr(semi + 1, close - semi - 1);

                                std::cout << "Extracted strings -> speedX: '" << speedX_str << "', speedY: '" << speedY_str << "'" << std::endl;

                                try {
                                    speedX = std::stod(speedX_str);
                                    speedY = std::stod(speedY_str);
                                    std::cout << "Parsed speeds: " << speedX << ", " << speedY << std::endl;
                                } catch (const std::invalid_argument& e) {
                                    std::cerr << "ERROR: Invalid argument in stod(). speedX_str: '" << speedX_str
                                              << "', speedY_str: '" << speedY_str << "'" << std::endl;
                                }
                            } else {
                                std::cerr << "ERROR: Couldn't find expected delimiters in token: " << token << std::endl;
                            }
                        //speedX = std::stod(token.substr(open + 1, semi - open - 1));
                        //speedY = std::stod(token.substr(semi + 1, close - semi - 1));
                        std::cout << "Heree222222 " << speedX << speedY<< std::endl;
                    } else if (token.find("CurrentMEC:") != std::string::npos) {
                        std::cout << "Heree222333 " << std::endl;
                        currentMEC = token.substr(token.find(":") + 2);  // +2 for ": "
                    }
                }

                firstLineProcessed = true;
            } else {
                tempFile << line << std::endl;  // Preserve other lines
            }
        }

        inputFile.close();
        tempFile.close();

        std::remove("State.txt");
        std::rename("temp.txt", "State.txt");

        return std::make_tuple(vid, currentMEC, std::make_pair(speedX, speedY));
    } else {
        std::cout << "Heree333 " << std::endl;
        int Num = rand() % 101;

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

        double angleDeg = 180.0;          // heading angle in degrees  /////Should be change based on the *.ue[*].mobility.initialMovementHeading
        double angleRad = angleDeg * M_PI / 180.0;  // convert to radians

        double vx = Speed * std::cos(angleRad);
        double vy = Speed * std::sin(angleRad);

        removeFirstLineFromFile("Vinfo.txt");

        std::ofstream SpFile;

        SpFile.open("Speed.txt", std::ios::app);  // Open file for appending

        if (SpFile.is_open()) {
             SpFile << "VId: "<< Num << ";" << "Speed: ["<< vx << ";" << vy << "]" << std::endl;

             SpFile.close();
         }
        std::ifstream inputFile("Speed.txt");
        std::ofstream tempFile("temp.txt");
        std::ofstream outputFile("State.txt", std::ios::app);

        //std::string line;
        //bool firstLineProcessed = false;

        if (inputFile.is_open() && tempFile.is_open() && outputFile.is_open()) {
            std::cout << "Heree444 " << std::endl;
            while (std::getline(inputFile, line)) {
                if (!firstLineProcessed) {
                    std::string mecName = "None";
                    std::string newLine = line + "; CurrentMEC: " + mecName;

                    //outputFile << newLine << std::endl;
                    //firstLineProcessed = true;
                } else {
                    tempFile << line << std::endl;
                }
            }

            inputFile.close();
            tempFile.close();
            outputFile.close();

            std::remove("Speed.txt");
            std::rename("temp.txt", "Speed.txt");

            return std::make_tuple(vid, currentMEC, std::make_pair(vx, vy));

        } else {
            EV_ERROR << "Failed to open one or more files in processSpeedFile()" << endl;
        }
        std::cerr << "Error: Cannot open State.txt or temp.txt" << std::endl;

    }

    //return std::make_tuple(vid, currentMEC, std::make_pair(speedX, speedY));
}

/*
void sendReward(double lbd, double delay, double power) {
    // --- Max values for normalization ---
    const double maxLBD = 1.0;         // Load balance degree in [0, 1]
    const double maxDistance = 500.0;  // meters
    const double maxDelay = 0.5;       // seconds
    const double maxPower = 10.0;      // watts

    // --- Normalize each component ---
    double normLBD = std::min(lbd / maxLBD, 1.0);
    //double normDistance = std::min(distance / maxDistance, 1.0);
    double normDelay = std::min(delay / maxDelay, 1.0);
    double normPower = std::min(power / maxPower, 1.0);

    // --- Define weights ---
    double alpha = 0.3, beta = 0.2, gamma = 0.3, delta = 0.2;

    // --- Compute cost and reward ---
    double cost = alpha * normLBD +
                  //beta  * normDistance +
                  gamma * normDelay +
                  delta * normPower;

    double reward = std::exp(-cost);  // Smooth reward (0, 1]

    //Package reward into JSON
    nlohmann::json rewardjson;
    //rewardjson["vid"] = vid;
    rewardjson["reward"] = reward;

    // --- Send via ZeroMQ ---
    try {
        zmq::context_t context(1);
        zmq::socket_t socket(context, ZMQ_PUSH);
        socket.connect("tcp://localhost:5558");  // Python must bind here to receive rewards

        std::string payload = rewardjson.dump();
        zmq::message_t msg(payload.begin(), payload.end());
        socket.send(msg, zmq::send_flags::none);

       // EV << "Reward sent to agent for vid " << vid << ": " << reward << endl;
    } catch (const std::exception& e) {
        EV_ERROR << "ZeroMQ error in sendRewardToAgent(): " << e.what() << endl;
    }
}*/
