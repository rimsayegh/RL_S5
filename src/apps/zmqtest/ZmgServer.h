#ifndef __SIMU5G_ZMQSERVER_H
#define __SIMU5G_ZMQSERVER_H

#include <omnetpp.h>
#include <zmq.hpp>

using namespace omnetpp;

/**
 * A simple ZeroMQ REP server module for Simu5G.
 */
class ZmqServer : public cSimpleModule
{
  private:
    zmq::context_t* context;
    zmq::socket_t* socket;

  protected:
    virtual void initialize() override;
    virtual void handleMessage(cMessage *msg) override;
    virtual void finish() override;
};

#endif
