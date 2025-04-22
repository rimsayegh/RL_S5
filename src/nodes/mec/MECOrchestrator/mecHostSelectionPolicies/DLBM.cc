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
#include "DLBM.h"

#include "InfoFunctions.h"

std::ofstream RsFile;
std::ofstream UTsFile;
std::ofstream Track;
std::ofstream csvFile;

std::vector<double> pastLBDs; // Store the past LBD values globally
std::vector<double> pastLoads;
std::vector<double> pastDistances;

inline double CalculateDistance(double x1, double y1, double x2, double y2)
{
    return std::sqrt(std::pow(x2 - x1, 2) + std::pow(y2 - y1, 2));
}
DLBM::DLBM(MecOrchestrator* mecOrchestrator,double alpha, double betta, double lamda):SelectionPolicyBase(mecOrchestrator)
{
     alpha_ = alpha;
     betta_ = betta;
     lamda_ = lamda;
}

cModule* DLBM::findBestMecHost(const ApplicationDescriptor& appDesc)
{
    auto start = std::chrono::high_resolution_clock::now();
    cModule* bestHost = nullptr;
    double maxCompositeScore = -1;
    std::vector<std::tuple<cModule*, double, double>> MEC;

    std::vector<std::tuple<cModule*, double, double, double, double>> bestHosts;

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
        removeFirstLineFromFile("Vinfo.txt");

    int Flag = 0;

    for (auto mecHost : mecOrchestrator_->mecHosts)
    {

        VirtualisationInfrastructureManager* vim = check_and_cast<VirtualisationInfrastructureManager*>(mecHost->getSubmodule("vim"));
        ResourceDescriptor resources = appDesc.getVirtualResources();
        bool res = vim->isAllocable(resources.ram, resources.disk, resources.cpu);
        vim->PrintResources();
        if (!res)
        {
            continue;
        }

        MecPlatformManager* mecpm = check_and_cast<MecPlatformManager*>(mecHost->getSubmodule("mecPlatformManager"));
        auto mecServices = mecpm->getAvailableMecServices();
        std::string serviceName;

        if (appDesc.getAppServicesRequired().size() > 0)
        {
            serviceName = appDesc.getAppServicesRequired()[0];
        }
        else
        {
            return mecHost;
        }

        for (const auto& mecService : *mecServices)
        {
            if (serviceName.compare(mecService.getName()) == 0 && mecService.getMecHost().compare(mecHost->getName()) == 0)
            {
                //Calculate the Load and the Distance
                double load = vim->CalculateLoad();

                //Distance
                double distance = 0;

                std::string mecHostName = mecHost->getName();

                for (const auto& baseStation : baseStations)
                {
                    if (mecHostName == "mecHost" + baseStation.first.substr(2))
                    {
                        double bsX = baseStation.second.first;
                        double bsY = baseStation.second.second;
                        distance = CalculateDistance(vehicleX, vehicleY, bsX, bsY);
                        break;
                    }
                }
                /////Distance

                pastLoads.push_back(load);
                pastDistances.push_back(distance);


                MEC.push_back(std::make_tuple(mecHost, load, distance));

                RsFile.open("Load.txt", std::ios::app);  // Open file for appending

                if (RsFile.is_open()) {
                    RsFile << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
                    RsFile << "Time:" << simTime() << " / " <<"The mecHost: " << mecHost->getFullPath() << " has load: " << load << std::endl;
                    RsFile.close();
                }

                break;
            }
        }
    }

    //Calulate the cost functions
    double minLoad = 0;
    double maxLoad = 0;
    double minDistance = 0;
    double maxDistance = 0;
    double load_norm = 0;
    double distance_norm = 0;

    if (!pastLoads.empty()) {
               // Compute min/max dynamically before each allocation
               minLoad = *std::min_element(pastLoads.begin(), pastLoads.end());
               maxLoad = *std::max_element(pastLoads.begin(), pastLoads.end());

               minDistance = *std::min_element(pastDistances.begin(), pastDistances.end());
               maxDistance = *std::max_element(pastDistances.begin(), pastDistances.end());

               Flag =1;
           }

    for (const auto& entry : MEC) {
            cModule* mecHost = std::get<0>(entry);
            double load = std::get<1>(entry);
            double distance = std::get<2>(entry);

            if (pastLoads.empty()) {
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
            double load_norm = (load - minLoad) / (maxLoad - minLoad);
            double distance_norm = (distance - minDistance) / (maxDistance - minDistance);

            // Compute Cost Functions
            double CF1 = alpha_ * load_norm + (1 - alpha_) * distance_norm;
            double CF2 = betta_ * distance_norm + (1 - betta_) * load_norm;

            // Store results in bestHosts
            bestHosts.push_back(std::make_tuple(mecHost, load, distance, CF1, CF2));

            RsFile.open("vector.txt", std::ios::app);

            if (RsFile.is_open()) {
               RsFile << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
               RsFile << "Time:" << simTime() << " / " <<"The mecHost: " << mecHost->getFullPath() << " has load: " << load << ", distance: " << distance << ", CF1: "<< CF1 << ", CF2: " << CF2 << std::endl;
               RsFile.close();
            }
        }

    //Calculate the Load Balance degree
    double LBD = calculateLoadBalancingDegree(bestHosts);

    // Store the new LBD in the history
    pastLBDs.push_back(LBD);


    double meanLBD = calculateMean(pastLBDs);
    double stdDevLBD = calculateStdDev(pastLBDs, meanLBD);

    //sensitivity factor
    //double lambda = 2;  //adjust this based on testing

    // Compute the dynamic threshold for LBD
    double LBDThreshold = meanLBD + lamda_ * stdDevLBD;


    RsFile.open("LBD.txt", std::ios::app);

    if (RsFile.is_open()) {

        RsFile << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
        RsFile << "Time:" << simTime() << " / " <<" LBD is: " << LBD << std::endl;

        RsFile.close();
    }


    RsFile.open("LBD.txt", std::ios::app);

    if (RsFile.is_open()) {

        RsFile << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
        RsFile << "Threshold: " << LBDThreshold << std::endl;

        RsFile.close();
    }

    cModule* bestMecHost = nullptr;


    if (LBD > LBDThreshold) {
        //bestMecHost = minLoadIter->first;  // Select MEC host with the smallest load

        //Sort the MEChsots based on the Load-Based Cost Function CF1
        std::sort(bestHosts.begin(), bestHosts.end(), [](const auto& a, const auto& b) {
            return std::get<3>(a) < std::get<3>(b);  // Compare CF1 (4th element)
        });

        // Retrieve the MEC host with the lowest CF1
        cModule* bestMecHost = std::get<0>(bestHosts.front());

        removeFirstLineFromFile("Vehicle.txt");

        Track.open("Track.txt", std::ios::app);

        if (Track.is_open()) {

            Track << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
            Track << "Load Aware - Best Host is: " << bestMecHost << std::endl;

            Track.close();
        }
        //Save the data in the dataset
        /*std::string Type;
        Type = "Load Aware";
        double bestDistance = std::get<2>(bestHosts[0]);
        double Distance2 = std::get<2>(bestHosts[1]);
        double Distance3 = std::get<2>(bestHosts[2]);
        double bestLoad = std::get<1>(bestHosts[0]);
        double Load2 = std::get<1>(bestHosts[1]);
        double Load3 = std::get<1>(bestHosts[2]);
        double C1 = std::get<3>(bestHosts[0]);
        double C2 = std::get<4>(bestHosts[0]);
        writeToCSV(simTime(), Type, vehicleX, vehicleY, Speed, DataRate, bestDistance,Distance2, Distance3, minDistance, maxDistance, bestLoad,Load2, Load3, minLoad, maxLoad, LBD, C1, C2, bestMecHost, alpha_, betta_, lamda_);
*/
        return bestMecHost;
    }
    else{
        cModule* closestMecHost = nullptr;

        //Sort the MEChsots based on the Distance-Based Cost Function CF2
        std::sort(bestHosts.begin(), bestHosts.end(), [](const auto& a, const auto& b) {
            return std::get<4>(a) < std::get<4>(b);  // Compare CF2 (5th element)
        });

        // Retrieve the MEC host with the lowest CF2
        closestMecHost = std::get<0>(bestHosts.front());




        // Delete first row from Vehicle.txt
        removeFirstLineFromFile("Vehicle.txt");


        // Log the minimum distance
        RsFile.open("Score.txt", std::ios::app);
        if (RsFile.is_open()) {
            RsFile << "The minimum distance between vehicle and MEC host is : " << std::get<2>(bestHosts.front()) << " units" << std::endl;
            RsFile.close();
        }

        auto end = std::chrono::high_resolution_clock::now();
        long duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

        RsFile.open("Score.txt", std::ios::app);
        if (RsFile.is_open()) {
            RsFile << "The relocation duration is : " << duration << "ms" << std::endl;
            RsFile.close();
        }

        RsFile.open("Score.txt", std::ios::app);  // Open file for appending

        if (RsFile.is_open()) {
            RsFile << "The closest MEC Host is : " << closestMecHost << std::endl;
            RsFile.close();
        }
        ResourceDescriptor resources = appDesc.getVirtualResources();
        UTsFile.open("Util.txt", std::ios::app);  // Open file for appending
        if (UTsFile.is_open()) {
            UTsFile << "The : " << closestMecHost << " , "<< " CPU "  << resources.cpu << std::endl;
            UTsFile << "The : " << closestMecHost << " , "<< " RAM "  << resources.ram << std::endl;
            UTsFile << "The : " << closestMecHost << " , "<< " Disk "  << resources.disk << std::endl;
            UTsFile.close();
        }
        //VirtualisationInfrastructureManager* vim = check_and_cast<VirtualisationInfrastructureManager*>(closestMecHost->getSubmodule("vim"));
       // vim->PrintResources();
        Track.open("Track.txt", std::ios::app);  // Open file for appending

        if (Track.is_open()) {

            Track << std::fixed << std::setprecision(10);  // Ensures 10 decimal places
            Track << "Distance Aware - Best Host is: " << closestMecHost << std::endl;

            Track.close();
        }
        //Add Data to the Dataset
        /*std::string Type;
        Type = "Distance Aware";
        double bestDistance = std::get<2>(bestHosts[0]);
        double Distance2 = std::get<2>(bestHosts[1]);
        double Distance3 = std::get<2>(bestHosts[2]);
        double bestLoad = std::get<1>(bestHosts[0]);
        double Load2 = std::get<1>(bestHosts[1]);
        double Load3 = std::get<1>(bestHosts[2]);
        double C1 = std::get<3>(bestHosts[0]);
        double C2 = std::get<4>(bestHosts[0]);
        writeToCSV(simTime(), Type, vehicleX, vehicleY, Speed, DataRate, bestDistance,Distance2, Distance3, minDistance, maxDistance, bestLoad,Load2, Load3, minLoad, maxLoad, LBD, C1, C2, closestMecHost, alpha_, betta_, lamda_);
*/
        return closestMecHost;  // Return the closest MEC host
    }

    cModule* mecHost = std::get<0>(bestHosts.front());

    return mecHost;


    }



