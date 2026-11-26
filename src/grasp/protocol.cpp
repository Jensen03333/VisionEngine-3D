#include "vision_engine/grasp/guidance.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace vision_engine::grasp {
std::string packet(const Decision& decision, Format format) {
    const auto* best = decision.best();
    std::array<double, 8> values{};
    if (best) {
        validate_rigid_transform(best->base_from_tcp);
        const auto r = best->base_from_tcp.linear();
        const double cy = std::hypot(r(0, 0), r(1, 0)), degrees = 180. / std::acos(-1.);
        const double rx = cy > 1e-10 ? std::atan2(r(2, 1), r(2, 2)) : std::atan2(-r(1, 2), r(1, 1));
        const double rz = cy > 1e-10 ? std::atan2(r(1, 0), r(0, 0)) : 0.;
        const auto t = best->base_from_tcp.translation();
        values = {1000 * t.x(),
                  1000 * t.y(),
                  1000 * t.z(),
                  degrees * rx,
                  degrees * std::atan2(-r(2, 0), cy),
                  degrees * rz,
                  1000 * best->opening_m,
                  best->score};
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    const bool json = format == Format::json;
    out << (json ? "{\"Status\":" : "[") << (best ? 1 : 0) << (json ? ",\"ObjectID\":" : ",")
        << (best ? best->object_id : 0) << std::fixed << std::setprecision(6);
    constexpr std::array<const char*, 8> names{
        "X_mm", "Y_mm", "Z_mm", "Rx_deg", "Ry_deg", "Rz_deg", "GripperWidth_mm", "Score"};
    for (std::size_t i = 0; i < values.size(); ++i) {
        out << ',';
        if (json)
            out << '"' << names[i] << "\":";
        if (!std::isfinite(values[i]))
            throw std::invalid_argument("Nonfinite guidance field");
        out << (std::abs(values[i]) < .5e-6 ? 0. : values[i]);
    }
    out << (json ? "}\r\n" : "]\r\n");
    return out.str();
}

namespace {
#ifdef _WIN32
using Handle = SOCKET;
constexpr auto invalid = INVALID_SOCKET;
void release(Handle fd) { closesocket(fd); }
struct Network {
    Network() {
        WSADATA data{};
        if (WSAStartup(MAKEWORD(2, 2), &data))
            throw std::runtime_error("WSAStartup failed");
    }
    ~Network() { WSACleanup(); }
};
bool nonblocking(Handle fd) {
    u_long mode = 1;
    return ioctlsocket(fd, FIONBIO, &mode) == 0;
}
bool pending() {
    const auto e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINPROGRESS || e == WSAEINTR;
}
#else
using Handle = int;
constexpr auto invalid = -1;
void release(Handle fd) { close(fd); }
struct Network {};
bool nonblocking(Handle fd) { return fcntl(fd, F_SETFL, O_NONBLOCK) == 0; }
bool pending() { return errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EINTR; }
#endif
struct Socket {
    Handle fd;
    ~Socket() {
        if (fd != invalid)
            release(fd);
    }
};
using Clock = std::chrono::steady_clock;
bool writable(Handle fd, Clock::time_point deadline) {
    const auto remaining =
        std::chrono::duration_cast<std::chrono::microseconds>(deadline - Clock::now()).count();
    if (remaining <= 0)
        return false;
    fd_set write, error;
    FD_ZERO(&write);
    FD_SET(fd, &write);
    FD_ZERO(&error);
    FD_SET(fd, &error);
    timeval timeout{static_cast<long>(remaining / 1000000), static_cast<long>(remaining % 1000000)};
#ifdef _WIN32
    constexpr int count = 0;
#else
    const int count = fd + 1;
#endif
    return select(count, nullptr, &write, &error, &timeout) > 0 && FD_ISSET(fd, &write) &&
           !FD_ISSET(fd, &error);
}
} // namespace

void send_tcp(const std::string& host, unsigned short port, const std::string& message) {
    if (!port || message.size() < 2 || message.size() > 4096 || message.find("\r\n") != message.size() - 2)
        throw std::invalid_argument("Expected a single bounded CRLF packet and a TCP port");
    [[maybe_unused]] Network network;
    addrinfo hints{}, *list = nullptr;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_NUMERICHOST;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &list))
        throw std::invalid_argument("TCP destination must be a numeric IPv4 or IPv6 address");
    const std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(list, freeaddrinfo);
    const auto deadline = Clock::now() + std::chrono::seconds(3);
    for (auto a = list; a; a = a->ai_next) {
        Socket channel{socket(a->ai_family, a->ai_socktype, a->ai_protocol)};
        if (channel.fd == invalid || !nonblocking(channel.fd))
            continue;
        if (connect(channel.fd, a->ai_addr, static_cast<int>(a->ai_addrlen)) != 0 &&
            (!pending() || !writable(channel.fd, deadline)))
            continue;
        int error = 0;
#ifdef _WIN32
        int size = sizeof(error);
        constexpr int flags = 0;
#else
        socklen_t size = sizeof(error);
        constexpr int flags = MSG_NOSIGNAL;
#endif
        if (getsockopt(channel.fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&error), &size) != 0 ||
            error)
            continue;
        std::size_t offset = 0;
        while (offset < message.size() && writable(channel.fd, deadline)) {
            const auto sent =
                send(channel.fd, message.data() + offset, static_cast<int>(message.size() - offset), flags);
            if (sent < 0 && pending())
                continue;
            if (sent <= 0)
                break;
            offset += static_cast<std::size_t>(sent);
        }
        if (offset == message.size())
            return;
        throw std::runtime_error("Incomplete guidance write");
    }
    throw std::runtime_error("TCP connection failed or timed out");
}
} // namespace vision_engine::grasp
