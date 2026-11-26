#pragma once

#include <chrono>

namespace vision_engine {

// One output slot per active scope. The caller owns the slot and its lifetime.
class ScopedProfiler final {
public:
    using Clock = std::chrono::steady_clock;
    using Microseconds = std::chrono::duration<double, std::micro>;

    explicit ScopedProfiler(Microseconds& result) noexcept
        : result_(result), start_(Clock::now()) {}

    ~ScopedProfiler() noexcept { result_ = Clock::now() - start_; }

    ScopedProfiler(const ScopedProfiler&) = delete;
    ScopedProfiler& operator=(const ScopedProfiler&) = delete;
    ScopedProfiler(ScopedProfiler&&) = delete;
    ScopedProfiler& operator=(ScopedProfiler&&) = delete;

private:
    Microseconds& result_;
    Clock::time_point start_;
};

} // namespace vision_engine
