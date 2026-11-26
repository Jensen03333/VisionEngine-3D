#pragma once
#include "vision_engine/pose/registration.hpp"
#include "vision_engine/pointcloud/kd_tree.hpp"
#include <cmath>

namespace vision_engine::pose::detail {
inline Eigen::Vector3d eigen(Vec3 v) { return {v.x, v.y, v.z}; }
inline Vec3 vec(const Eigen::Vector3d& v) { return {v.x(), v.y(), v.z()}; }
inline bool positive(double v) { return std::isfinite(v) && v > 0; }
// After SE(3) validation, one Newton polar step removes first-order text roundoff.
inline Eigen::Matrix3d orthogonal_rotation(const Eigen::Matrix3d& r) {
    const Eigen::Matrix3d polar = .5 * r * (3 * Eigen::Matrix3d::Identity() - r.transpose() * r);
    return Eigen::Quaterniond(polar).normalized().toRotationMatrix();
}
void validate(const FpfhOptions& options);
void validate(const PpfOptions& options);
void validate(const IcpOptions& options);

struct Support {
    std::size_t count{};
    double squared{}, plane_squared{};
    void record(double distance2, double residual) {
        ++count;
        squared += distance2;
        plane_squared += residual * residual;
    }
    void report(Registration& result, std::size_t total) const;
};
} // namespace vision_engine::pose::detail
