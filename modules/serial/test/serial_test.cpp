#include "serial.hpp"
#include "yaml_convert.hpp"

#include <exception>
#include <iostream>

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: serial_test <config.yaml>\n";
        return 2;
    }

    try {
        const auto config = airplan::yaml_convert::LoadYaml<airplan::core::SerialConfig>(argv[1]);
        const airplan::serial::Serial serial{config};
        std::cout << "device=" << config.device << " baud_rate=" << config.baud_rate << '\n';
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
