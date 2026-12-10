#include "../include/serial.hpp"
#include "codlog/codlog.hpp"

namespace airplan::serial{

    Serial::Serial(const airplan::core::SerialConfig & cfg)
        : device_(cfg.device),baud_rate_(cfg.baud_rate) {}

    bool Serial::open(){

        if(fd_ >= 0){
            close();
        }

        fd_ = ::open(device_.c_str() ,O_RDWR | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
        if(fd_ == -1){
              codlog::error("open " + device_ + " failed: " + std::strerror(errno));
            return false;
        }

        if(!configure()){
            close();
            return false;
        }


        return true;

    }

    void Serial::close(){

        if(fd_ >= 0){
            ::close(fd_);
        }

        fd_ = -1;
    }



    bool Serial::configure(){

        speed_t speed;
        if(!BaudToSpeed(baud_rate_,speed)){
            codlog::error("unsupported baud rate: " + std::to_string(baud_rate_));
            return false;
        }

        //获取当前串口的配置参数
        termios tty{};
        if (tcgetattr(fd_, &tty) != 0) {
            codlog::error(std::string("tcgetattr failed: ") + std::strerror(errno));
            return false;
        }

        /*
            将 Linux 串口配置为原始数据传输模式（Raw Mode），采用 8N1 通信格式，并关闭软硬件流控。
            1.Raw Mode是什么，都有什么模式，分别有什么区别
            2.什么是8N1的通信模式
            3.什么是软硬件流控
            4.什么是BREAK信号
        */

        // 输入：关掉校验位/换行/流控等字符处理，（Input Flags）用于控制 Linux 如何处理接收到的数据。
        tty.c_iflag &= ~(IGNBRK | BRKINT | PARMRK | ISTRIP |
                        INLCR | IGNCR | ICRNL | IXON | IXOFF | IXANY);

        // 输出：不做字符转换
        tty.c_oflag &= ~OPOST;

        // 本地：关回显、关行缓冲、关信号字符
        tty.c_lflag &= ~(ECHO | ECHONL | ICANON | ISIG | IEXTEN);

        // 控制：8 数据位、无校验、1 停止位
        tty.c_cflag &= ~(CSIZE | PARENB | CSTOPB);
        tty.c_cflag |= (CS8 | CLOCAL | CREAD);
    #ifdef CRTSCTS
        tty.c_cflag &= ~CRTSCTS;   // 关硬件流控
    #endif
        

        //最多等 100ms，有数据立刻返回，没数据返回 0 
        tty.c_cc[VMIN] = 0;
        tty.c_cc[VTIME] = 1;   // 0.1 秒


        //为输入和输出写入波特率
        if (cfsetispeed(&tty, speed) != 0 ||
            cfsetospeed(&tty, speed) != 0) {
            codlog::error(std::string("cfset speed failed: ") + std::strerror(errno));
            return false;
        }

        //将之前修改好的 tty 串口配置写入 Linux 内核，使新的串口配置正式生效，并检查是否设置成功。
        if (tcsetattr(fd_, TCSANOW, &tty) != 0) {
            codlog::error(std::string("tcsetattr failed: ") + std::strerror(errno));
            return false;
        }

        //获取串口当前的文件状态标志，并关闭 O_NONBLOCK 非阻塞模式，使串口采用阻塞式读取。
        const int flags = fcntl(fd_, F_GETFL, 0);
        if (flags < 0 || fcntl(fd_, F_SETFL, flags & ~O_NONBLOCK) < 0) {
            codlog::error(std::string("fcntl failed: ") + std::strerror(errno));
            return false;
        }


        // 丢掉打开前残留的旧字节
        tcflush(fd_, TCIFLUSH);   
        return true;


    }


    ssize_t Serial::Read(uint8_t* buffer, std::size_t size) {
        if (fd_ < 0) {
            return -1;
        }
        if (buffer == nullptr || size == 0) {
            return 0;
        }

        ssize_t n;
        do {
            n = ::read(fd_, buffer, size);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            codlog::error(std::string("read failed: ") + std::strerror(errno));
            return -1;
        }
        return n;   // 0 表示 100ms 超时
    }

    ssize_t Serial::Write(const uint8_t* data, std::size_t size) {
        if (fd_ < 0) {
            return -1;
        }
        if (data == nullptr || size == 0) {
            return 0;
        }

        ssize_t n;
        do {
            n = ::write(fd_, data, size);
        } while (n < 0 && errno == EINTR);

        if (n < 0) {
            codlog::error(std::string("write failed: ") + std::strerror(errno));
            return -1;
        }
        return n;
    }

    bool Serial::WriteAll(const uint8_t* data, std::size_t size) {
        std::size_t written = 0;
        while (written < size) {
            const ssize_t n = Write(data + written, size - written);
            if (n <= 0) {
                return false;   // n == 0 也不正常，避免死循环
            }
            written += static_cast<std::size_t>(n);
        }
        return true;
    }





    bool Serial::BaudToSpeed(const int& baud_rate, speed_t& speed) {
      switch (baud_rate) {
          case 9600:   speed = B9600;   return true;
          case 19200:  speed = B19200;  return true;
          case 38400:  speed = B38400;  return true;
          case 57600:  speed = B57600;  return true;
          case 115200: speed = B115200; return true;
          case 230400: speed = B230400; return true;
          case 460800: speed = B460800; return true;
          case 500000: speed = B500000; return true;
          case 921600: speed = B921600; return true;
          default:     return false;
      }
  }


}
