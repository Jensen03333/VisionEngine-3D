#pragma once
#include "detail.hpp"

namespace vision_engine::pose::detail {
// Both point-to-point implementations use the same voxel pyramid and final support measurement.
using PointLevel = Status(const Cloud&, const Cloud&, const KdTree&, const IcpScale&, const IcpOptions&,
                          Pose&, unsigned& iterations);
Registration point_pyramid(const Cloud& model, const Cloud& scene, const Pose& initial,
                           const IcpOptions& options, PointLevel& solve,
                           std::optional<Pose>* pose_at_limit = nullptr);
} // namespace vision_engine::pose::detail
