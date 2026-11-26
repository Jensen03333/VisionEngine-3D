#pragma once
#include "vision_engine/pointcloud/rgbd.hpp"
#include "vision_engine/core/scoped_profiler.hpp"

namespace vision_engine {
struct CloudCounts {
    std::size_t projected{}, workspace{}, voxels{}, off_plane{}, supported{}, normals{};
};

struct SceneClouds {
    DepthResult depth;
    Cloud raw_workspace, clean;
    Plane support;
    CloudCounts counts;
    ScopedProfiler::Microseconds depth_time{}, geometry_time{};
};

struct InstanceCloud {
    Cloud cloud;
    CloudCounts counts;
    std::size_t mask_pixels{}, eroded_pixels{};
};

SceneClouds process_scene(const FrameContext& frame, const CloudOptions& config);
InstanceCloud process_instance(const FrameContext& frame, const DepthResult& depth, const Mask& visible,
                               const CloudOptions& config);
} // namespace vision_engine
