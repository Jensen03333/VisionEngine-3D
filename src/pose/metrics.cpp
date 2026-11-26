#include "detail.hpp"
#include <limits>
#include <stdexcept>

namespace vision_engine::pose {
PoseError evaluate_pose(const ObjectModel& object, const Mesh& mesh, const Pose& estimate, const Pose& truth) {
    validate_rigid_transform(estimate);
    validate_rigid_transform(truth);
    if (!detail::positive(object.diameter_m) || mesh.vertices_m.empty())
        throw std::invalid_argument("Pose evaluation requires CAD vertices and a positive metric diameter");
    if (object.symmetry != Symmetry::asymmetric && object.symmetry != Symmetry::discrete &&
        object.symmetry != Symmetry::continuous)
        throw std::invalid_argument("Unknown object symmetry");
    const bool symmetric = object.symmetry != Symmetry::asymmetric;
    double sum = 0;
    if (symmetric) {
        Cloud vertices;
        vertices.reserve(mesh.vertices_m.size());
        for (const auto v : mesh.vertices_m)
            vertices.push_back({detail::vec(estimate * detail::eigen(v)), {}, {}});
        KdTree tree(vertices);
        std::vector<KdTree::Hit> hit;
        for (const auto v : mesh.vertices_m) {
            tree.query(detail::vec(truth * detail::eigen(v)), std::numeric_limits<double>::infinity(), 1, hit);
            sum += std::sqrt(hit.front().first);
        }
    } else {
        for (const auto v : mesh.vertices_m) {
            const auto p = detail::eigen(v);
            sum += (estimate * p - truth * p).norm();
        }
    }
    if (!std::isfinite(sum))
        throw std::invalid_argument("Invalid CAD coordinates or pose distance");
    const double distance = sum / static_cast<double>(mesh.vertices_m.size());
    const Eigen::Matrix3d relative = detail::orthogonal_rotation(estimate.linear()).transpose() *
                                     detail::orthogonal_rotation(truth.linear());
    const double rotation = Eigen::AngleAxisd(relative).angle() * (180.0 / std::acos(-1.0));
    return {symmetric ? DistanceMetric::adds : DistanceMetric::add,
            1000 * (estimate.translation() - truth.translation()).norm(), rotation,
            1000 * distance, distance < .1 * object.diameter_m};
}
} // namespace vision_engine::pose
