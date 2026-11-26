#include "vision_engine/core/rigid_transform.hpp"
#include <cmath>
#include <stdexcept>

namespace vision_engine {
void validate_rigid_transform(const Eigen::Isometry3d& pose) {
    const Eigen::Matrix3d r = pose.linear();
    if (!pose.matrix().allFinite() ||
        (pose.matrix().row(3) - Eigen::RowVector4d(0, 0, 0, 1)).norm() > 1e-9 ||
        (r.transpose() * r - Eigen::Matrix3d::Identity()).norm() > 1e-5 || std::abs(r.determinant() - 1) > 1e-5)
        throw std::invalid_argument("Expected a finite right-handed SE(3) transform in metres");
}

Eigen::Isometry3d se3_exp(const Twist& twist) {
    const Eigen::Vector3d w = twist.head<3>(), v = twist.tail<3>();
    const double angle = w.norm(), a2 = angle * angle;
    if (!twist.allFinite() || !std::isfinite(a2))
        throw std::invalid_argument("Nonfinite SE(3) increment");
    const double a = angle < 1e-4 ? .5 - a2 / 24 : (1 - std::cos(angle)) / a2;
    const double b = angle < 1e-4 ? 1.0 / 6 - a2 / 120 : (angle - std::sin(angle)) / (a2 * angle);
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    if (angle > 0)
        result.linear() = Eigen::AngleAxisd(angle, w / angle).toRotationMatrix();
    result.translation() = v + a * w.cross(v) + b * w.cross(w.cross(v));
    if (!result.matrix().allFinite())
        throw std::domain_error("SE(3) increment exceeds numeric range");
    return result;
}
} // namespace vision_engine
