#include "vision_engine/core/parallel.hpp"
#include <gtest/gtest.h>
#include <array>
#include <atomic>
#include <stdexcept>

TEST(GeometryWorkers, ExecutesEveryPartitionOnceAndPropagatesFailureAfterJoining) {
    std::array<std::atomic<int>, 4> visits{};
    for (auto& count : visits)
        count.store(0);
    EXPECT_THROW(vision_engine::parallel_blocks(4,
                                                [&](unsigned block) {
                                                    ++visits[block];
                                                    if (block == 1)
                                                        throw std::runtime_error("worker failure");
                                                }),
                 std::runtime_error);
    for (const auto& count : visits)
        EXPECT_EQ(count.load(), 1);
}
TEST(GeometryWorkers, KeepsSmallInputsSerialAndCapsLargeInputs) {
    EXPECT_EQ(vision_engine::geometry_blocks(0, 300), 1u);
    EXPECT_EQ(vision_engine::geometry_blocks(599, 300), 1u);
    EXPECT_LE(vision_engine::geometry_blocks(1000000, 1), 4u);
    EXPECT_THROW(vision_engine::geometry_blocks(10, 0), std::invalid_argument);
    EXPECT_THROW(vision_engine::parallel_blocks(5, [](unsigned) {}), std::invalid_argument);
}
