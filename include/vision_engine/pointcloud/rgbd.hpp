#pragma once
#include "vision_engine/core/frame_context.hpp"
#include "vision_engine/pointcloud/geometry.hpp"

namespace vision_engine {
struct DepthResult {
    std::vector<float> meters;
    Mask rejected_flying;
    std::size_t invalid{}, flying{};
};

std::vector<float> metric_depth(const FrameContext& frame);
DepthResult clean_depth(const std::vector<float>& meters, std::uint32_t width, std::uint32_t height,
                        const DepthOptions& options);
Mask erode_mask(const Mask& mask, std::uint32_t width, std::uint32_t height, int radius);
Cloud backproject(const FrameContext& frame, const std::vector<float>& depth_m, const Mask* mask = nullptr);
} // namespace vision_engine
