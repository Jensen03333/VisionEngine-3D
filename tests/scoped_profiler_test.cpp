#include "vision_engine/core/scoped_profiler.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace {

using Timer = vision_engine::ScopedProfiler;
using namespace std::chrono_literals;
static_assert(Timer::Clock::is_steady);
static_assert(std::is_nothrow_destructible_v<Timer>);
static_assert(!std::is_copy_constructible_v<Timer>);
static_assert(!std::is_move_constructible_v<Timer>);

TEST(ScopedProfiler, MonotonicBoundsContainMeasuredWork) {
    Timer::Microseconds measured{-1};
    Timer::Microseconds inner{};
    const auto before = Timer::Clock::now();
    {
        const Timer timer(measured);
        const auto work_start = Timer::Clock::now();
        std::this_thread::sleep_for(2ms);
        inner = Timer::Clock::now() - work_start;
    }
    const Timer::Microseconds outer = Timer::Clock::now() - before;
    EXPECT_GT(inner.count(), 0.0);
    EXPECT_GE(measured.count(), inner.count());
    EXPECT_LE(measured.count(), outer.count());
}

TEST(ScopedProfiler, RecordsDuringExceptionUnwind) {
    Timer::Microseconds result{-1};
    const auto failing_stage = [&result] {
        const Timer timer(result);
        throw std::runtime_error("test exception");
    };
    EXPECT_THROW(failing_stage(), std::runtime_error);
    EXPECT_GE(result.count(), 0.0);
}

TEST(ScopedProfiler, NestedScopesHaveIndependentOutputs) {
    Timer::Microseconds outer{-1};
    Timer::Microseconds inner{-1};
    {
        const Timer first(outer);
        {
            const Timer second(inner);
        }
        EXPECT_GE(inner.count(), 0.0);
        EXPECT_LT(outer.count(), 0.0);
    }
    EXPECT_GE(outer.count(), inner.count());
}

} // namespace
