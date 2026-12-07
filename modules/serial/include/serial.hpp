#pragma once
#include <thread>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <string>
#include <termios.h>
#include <cerrno>
#include <cstring>
#include "core/serial_config.hpp"


namespace airplan::serial{

    class Serial{
    public:
        explicit Serial(const airplan::core::config::SerialConfig & cfg);
        // 禁止拷贝：默认拷贝会复制 fd_，两个对象析构时 close 同一个 fd
        Serial(const Serial&) = delete;
        Serial& operator=(const Serial&) = delete;

        bool open();
        void close();

        ssize_t Read(uint8_t* buffer, std::size_t size);

        ssize_t Write(const uint8_t* data, std::size_t size);

        bool WriteAll(const uint8_t* data, std::size_t size);

        ~Serial() {close();};

    private:
        bool configure();
        bool BaudToSpeed(const int& baud_rate, speed_t& speed); //波特率映射
    



        int fd_ = -1;
        std::string device_;
        int baud_rate_ = 57600;        // 波特率，后面配置时用

    
    };
}
