// src/socket/socket_main.cpp - lamina-socket: an engine DLL behind the engine socket on its own (the same entry point
// `lamina-engine` switches to): --engine-library NAME|FILE names the DLL.
#include "lamina/socket/engine.hpp"

int main(int argc, char** argv) { return lamina::socket::run(argc, argv, "", "the engine DLL's model"); }
