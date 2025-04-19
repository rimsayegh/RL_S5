#include <omnetpp.h>
#include <zmq.hpp>
#include <string>
#include <iostream>
//#include "apps/zmqtest/ZmqServer.h"

using namespace omnetpp;

class ZmqServer : public cSimpleModule {
  private:
    zmq::context_t* context;
    zmq::socket_t* socket;

  protected:
    virtual void initialize() override {
        EV << "Starting ZeroMQ REP server...\n";

        context = new zmq::context_t(1);
        socket = new zmq::socket_t(*context, zmq::socket_type::rep);
        socket->bind("tcp://*:5555");

        // Non-blocking receive to test if we get something
        scheduleAt(simTime() + 1.0, new cMessage("checkMsg"));
    }

    virtual void handleMessage(cMessage *msg) override {
        zmq::message_t request;
        if (socket->recv(request, zmq::recv_flags::dontwait)) {
            std::string received((char*)request.data(), request.size());
            EV << "Received from Python: " << received << "\n";

            std::string response = "Hello from Simu5G!";
            zmq::message_t reply(response.size());
            memcpy(reply.data(), response.c_str(), response.size());
            socket->send(reply, zmq::send_flags::none);
        }

        // keep checking every second
        scheduleAt(simTime() + 1.0, new cMessage("checkMsg"));
    }

    virtual void finish() override {
        socket->close();
        delete socket;
        delete context;
    }
};

Define_Module(ZmqServer);

