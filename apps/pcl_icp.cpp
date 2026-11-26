#include "pcl_icp.hpp"
#include "point_icp.hpp"
#include <pcl/registration/icp.h>

namespace benchmark_pcl {
namespace ve = vision_engine;
namespace vp = ve::pose;
namespace {
using PclCloud = pcl::PointCloud<pcl::PointXYZ>;

PclCloud::Ptr xyz(const ve::Cloud& cloud) {
    auto points = pcl::make_shared<PclCloud>();
    points->reserve(cloud.size());
    for (const auto& p : cloud)
        points->emplace_back(static_cast<float>(p.position.x), static_cast<float>(p.position.y),
                             static_cast<float>(p.position.z));
    return points;
}

vp::Status solve(const ve::Cloud& source, const ve::Cloud& target, const ve::KdTree&, const vp::IcpScale& level,
                 const vp::IcpOptions& o, vp::Pose& pose, unsigned& iterations) {
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(xyz(source));
    icp.setInputTarget(xyz(target));
    icp.setMaximumIterations(static_cast<int>(level.max_iterations));
    icp.setMaxCorrespondenceDistance(level.correspondence_m);
    icp.setTransformationEpsilon(o.translation_tolerance_m * o.translation_tolerance_m);
    icp.setTransformationRotationEpsilon(std::cos(o.rotation_tolerance_rad));
    PclCloud aligned;
    icp.align(aligned, pose.matrix().cast<float>());
    iterations += static_cast<unsigned>(icp.nr_iterations_);
    if (!icp.hasConverged()) return vp::Status::insufficient_overlap;
    const Eigen::Matrix4d t = icp.getFinalTransformation().cast<double>();
    if (!t.allFinite() || std::abs(t.topLeftCorner<3,3>().determinant()-1) > 1e-4 ||
        (t.topLeftCorner<3,3>().transpose()*t.topLeftCorner<3,3>()-Eigen::Matrix3d::Identity()).norm() > 1e-4)
        return vp::Status::degenerate;
    pose.linear() = vp::detail::orthogonal_rotation(t.topLeftCorner<3,3>());
    pose.translation() = t.topRightCorner<3,1>();
    using Criteria = pcl::registration::DefaultConvergenceCriteria<float>;
    return icp.getConvergeCriteria()->getConvergenceState() == Criteria::CONVERGENCE_CRITERIA_ITERATIONS
        ? vp::Status::iteration_limit : vp::Status::converged;
}
} // namespace

vp::Registration refine(const ve::Cloud& model, const ve::Cloud& scene, const vp::Pose& initial,
                        const vp::IcpOptions& options, std::optional<vp::Pose>* native_pose_at_limit) {
    vp::detail::validate(options);
    return vp::detail::point_pyramid(model, scene, initial, options, solve, native_pose_at_limit);
}

const char* version() noexcept { return PCL_VERSION_PRETTY; }
} // namespace benchmark_pcl
