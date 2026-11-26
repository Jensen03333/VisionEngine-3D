#pragma once
#include "vision_engine/pose/registration.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace benchmark_scene {
namespace ve = vision_engine;
namespace vp = ve::pose;
using V = Eigen::Vector3d;
inline V eigen(ve::Vec3 p) { return {p.x, p.y, p.z}; }
inline ve::Vec3 vec(const V& p) { return {p.x(), p.y(), p.z()}; }

inline vp::Pose rigid(V axis, double angle, V t) {
    auto pose = vp::Pose::Identity();
    pose.linear() = Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
    pose.translation() = t;
    return pose;
}

struct Case {
    ve::Cloud scene;
    std::size_t visible, clutter;
};

inline Case observation(const ve::Cloud& independent_sample, const vp::Pose& truth, unsigned seed,
                 unsigned cut_percent, double noise_mm) {
    Case c{};
    c.scene.reserve(independent_sample.size() * 9 / 8);
    for (const auto& p : independent_sample)
        c.scene.push_back({vec(truth * eigen(p.position)), {}, vec(truth.linear() * eigen(p.normal))});
    const auto cut = c.scene.size() * cut_percent / 100;
    // A contiguous camera-space half-space is removed, not independent dropped points.
    std::sort(c.scene.begin(), c.scene.end(), [](const ve::Point& a, const ve::Point& b) {
        return a.position.x < b.position.x;
    });
    c.scene.erase(c.scene.begin(), c.scene.begin() + static_cast<std::ptrdiff_t>(cut));
    c.visible = c.scene.size();
    std::mt19937 rng(seed);
    std::normal_distribution<double> gaussian(0, 1);
    std::uniform_real_distribution<double> offset(.006, .012);
    for (std::size_t i = 0; i < c.visible; ++i) {
        auto& p = c.scene[i];
        p.position.z += .001 * noise_mm * gaussian(rng);
        if (i % 8 == 0) {
            const ve::Point other{p.position + p.normal * offset(rng), {}, p.normal};
            c.scene.push_back(other);
        }
    }
    c.clutter = c.scene.size() - c.visible;
    std::shuffle(c.scene.begin(), c.scene.end(), rng);
    return c;
}

} // namespace benchmark_scene
