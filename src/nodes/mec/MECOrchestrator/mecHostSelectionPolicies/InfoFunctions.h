// InfoFunctions.h
#ifndef INFOFUNCTIONS_H
#define INFOFUNCTIONS_H

using namespace omnetpp;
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
#include "common/binder/Binder.h"


double calculateVariance(const double arr[], int size);

void writeToCSV(simtime_t time, std::string Type, double Vehicle_x, double Vehicle_y, double Speed, double DataRate,double Distance1,double Distance2,double Distance3, double Min_Distance, double Max_Distance, double MEC_Load1,double MEC_Load2, double MEC_Load3, double Min_Load, double Max_Load, double LBD,
                double CF1, double CF2, cModule* Best_MEC, double alpha, double betta, double lamda);

std::vector<std::pair<std::string, std::pair<double, double>>> readBaseStations(const std::string &filename);

// Function to remove the first line from a given file
void removeFirstLineFromFile(const std::string& filename);

double calculateLoadBalancingDegree(const std::vector<std::tuple<cModule*, double, double, double, double>>& bestHosts);

double calculateLBD(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC);

double calculateFairness(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC);

double calculateFair(const std::vector<std::tuple<cModule*, double, double>>& MEC);

double calculateMean(const std::vector<double>& values);

double calculateStdDev(const std::vector<double>& values, double mean);

//inline double calculateDistance(double x1, double y1, double x2, double y2);

void processSpeedFile(cModule* currentMEC);

// Function to extract and delete the first line in State.txt
std::tuple<int, std::string, std::pair<double, double>> readAndRemoveStateLine();

//void buildAndSendRLState(const std::vector<std::tuple<cModule*, double, double, double, double, double>>& MEC,
//                         double LBD, double LBDThreshold);

void sendReward(double lbd, double delay, double power);

#endif // INFOFUNCTIONS_H
