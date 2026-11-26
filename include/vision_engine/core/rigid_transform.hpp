#pragma once
#include <Eigen/Geometry>

namespace vision_engine {
using Twist = Eigen::Matrix<double, 6, 1>; // angular part in radians, linear part in metres
void validate_rigid_transform(const Eigen::Isometry3d& pose);
Eigen::Isometry3d se3_exp(const Twist& twist);
} // namespace vision_engine
