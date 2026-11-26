#pragma once
#include "vision_engine/pose/registration.hpp"

namespace benchmark_pcl {
vision_engine::pose::Registration refine(const vision_engine::Cloud& model, const vision_engine::Cloud& scene,
    const vision_engine::pose::Pose& initial, const vision_engine::pose::IcpOptions& options,
    std::optional<vision_engine::pose::Pose>* native_pose_at_limit = nullptr);
const char* version() noexcept;
} // namespace benchmark_pcl
