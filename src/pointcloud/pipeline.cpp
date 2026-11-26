#include "vision_engine/pointcloud/pipeline.hpp"
#include <algorithm>

namespace vision_engine {
namespace {
Cloud finish(const Cloud& points, const CloudOptions& config, CloudCounts& counts) {
    auto supported = radius_filter(points, config.outlier_radius_m, config.min_neighbors);
    counts.supported = supported.size();
    auto with_normals = oriented_normals(supported, config.normal_k, config.normal_radius_m);
    counts.normals = with_normals.size();
    return with_normals;
}

std::size_t foreground(const Mask& m) {
    return static_cast<std::size_t>(std::count_if(m.begin(), m.end(), [](auto p) { return p != 0; }));
}
} // namespace

SceneClouds process_scene(const FrameContext& frame, const CloudOptions& config) {
    SceneClouds out;
    auto raw = metric_depth(frame);
    {
        const ScopedProfiler timer(out.depth_time);
        const auto& k = frame.metadata().camera;
        out.depth = clean_depth(raw, k.width, k.height, config.depth);
    }
    {
        const ScopedProfiler timer(out.geometry_time);
        out.raw_workspace = pass_through(backproject(frame, raw), config.workspace);
        const auto projected = backproject(frame, out.depth.meters);
        out.counts.projected = projected.size();
        auto workspace = pass_through(projected, config.workspace);
        out.counts.workspace = workspace.size();
        auto vox = voxel_centroids(workspace, config.voxel_m);
        out.counts.voxels = vox.size();
        out.support = fit_support_plane(vox, config.plane);
        auto objects = without_plane(vox, out.support, config.plane.threshold_m);
        out.counts.off_plane = objects.size();
        out.clean = finish(objects, config, out.counts);
    }
    return out;
}

InstanceCloud process_instance(const FrameContext& frame, const DepthResult& depth, const Mask& visible,
                               const CloudOptions& config) {
    InstanceCloud out;
    const auto& k = frame.metadata().camera;
    out.mask_pixels = foreground(visible);
    const auto mask = erode_mask(visible, k.width, k.height, config.erosion_radius);
    out.eroded_pixels = foreground(mask);
    const auto projected = backproject(frame, depth.meters, &mask);
    const auto workspace = pass_through(projected, config.workspace);
    auto vox = voxel_centroids(workspace, config.voxel_m);
    out.counts.projected = projected.size();
    out.counts.workspace = workspace.size();
    out.counts.voxels = vox.size();
    // A planar part is a valid target. Fit the support plane only on the full scene.
    out.counts.off_plane = vox.size();
    out.cloud = finish(vox, config, out.counts);
    return out;
}
} // namespace vision_engine
