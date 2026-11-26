#include "point_icp.hpp"
#include <Eigen/SVD>

namespace vision_engine::pose {
namespace {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;

template<class Visitor>
detail::Support matches(const Cloud& model, const Cloud& scene, const KdTree& tree, const Pose& pose,
                        const IcpScale& level, Visitor visit) {
    detail::Support support;
    std::vector<KdTree::Hit> hit;
    for (const auto& p : model) {
        const V x = pose * detail::eigen(p.position);
        tree.query(detail::vec(x), level.correspondence_m * level.correspondence_m, 1, hit);
        if (hit.empty()) continue;
        const auto& q = scene[hit.front().second];
        const V y = detail::eigen(q.position);
        support.record(hit.front().first, detail::eigen(q.normal).dot(x-y));
        visit(x, y, static_cast<double>(support.count));
    }
    return support;
}

bool enough(const detail::Support& s, std::size_t total, const IcpOptions& o) {
    return s.count >= o.min_inliers && static_cast<double>(s.count) >= o.min_fitness * static_cast<double>(total);
}

Status solve_point(const Cloud& model, const Cloud& scene, const KdTree& tree, const IcpScale& level,
                   const IcpOptions& o, Pose& pose, unsigned& iterations) {
    for (unsigned i = 0; i < level.max_iterations; ++i) {
        M covariance = M::Zero();
        V source_mean = V::Zero(), target_mean = V::Zero();
        const auto support = matches(model, scene, tree, pose, level, [&](const V& x, const V& y, double n) {
            const V dx = x - source_mean;
            source_mean += dx / n;
            target_mean += (y - target_mean) / n;
            covariance.noalias() += dx * (y - target_mean).transpose();
        });
        if (!enough(support, model.size(), o)) return Status::insufficient_overlap;
        const Eigen::JacobiSVD<M, Eigen::NoQRPreconditioner> svd(covariance, Eigen::ComputeFullU | Eigen::ComputeFullV);
        if (svd.singularValues()[1] <= 1e-10 * svd.singularValues()[0]) return Status::degenerate;
        M v = svd.matrixV();
        if (v.determinant() * svd.matrixU().determinant() < 0) v.col(2) *= -1;
        const M rotation = v * svd.matrixU().transpose();
        pose.translation() = target_mean + rotation * (pose.translation() - source_mean);
        pose.linear() = (rotation * pose.linear()).eval();
        ++iterations;
        if ((target_mean-source_mean).norm() <= o.translation_tolerance_m &&
            Eigen::AngleAxisd(rotation).angle() <= o.rotation_tolerance_rad)
            return Status::converged;
    }
    return Status::iteration_limit;
}
} // namespace

Registration detail::point_pyramid(const Cloud& model, const Cloud& scene, const Pose& initial,
                                   const IcpOptions& o, PointLevel& solve, std::optional<Pose>* pose_at_limit) {
    if (pose_at_limit) pose_at_limit->reset();
    validate_rigid_transform(initial);
    Pose pose = initial;
    pose.linear() = orthogonal_rotation(initial.linear());
    Registration result;
    for (const auto& level : o.scales) {
        const Cloud source = oriented_voxel_centroids(model, level.voxel_m);
        const Cloud target = oriented_voxel_centroids(scene, level.voxel_m);
        Support{}.report(result, source.size());
        if (source.size() < o.min_inliers || target.size() < o.min_inliers) {
            result.status = Status::insufficient_overlap;
            return result;
        }
        const KdTree tree(target);
        result.status = solve(source, target, tree, level, o, pose, result.iterations);
        const auto support = matches(source, target, tree, pose, level, [](const V&, const V&, double) {});
        support.report(result, source.size());
        if (!enough(support, source.size(), o)) result.status = Status::insufficient_overlap;
        if (result.status != Status::converged && result.status != Status::iteration_limit) return result;
    }
    if (result.status == Status::converged) {
        validate_rigid_transform(pose);
        result.camera_from_object = pose;
    } else if (result.status == Status::iteration_limit && pose_at_limit) {
        validate_rigid_transform(pose);
        *pose_at_limit = pose;
    }
    return result;
}

PointToPointIcp::PointToPointIcp(IcpOptions options) : options_(std::move(options)) { detail::validate(options_); }
Registration PointToPointIcp::refine(const Cloud& model, const Cloud& scene, const Pose& initial) const {
    return detail::point_pyramid(model, scene, initial, options_, solve_point);
}
} // namespace vision_engine::pose
