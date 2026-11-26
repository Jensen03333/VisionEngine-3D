#include "vision_engine/pointcloud/geometry.hpp"
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <stdexcept>

namespace vision_engine {
namespace {
Vec3 vector3(const YAML::Node& node) {
    const auto a = node.as<std::array<double, 3>>();
    for (double x : a)
        if (!std::isfinite(x))
            throw std::invalid_argument("Non-finite vector in config");
    return {a[0], a[1], a[2]};
}
} // namespace

CloudOptions load_options(const std::filesystem::path& file) {
    const auto n = YAML::LoadFile(file.string());
    const auto d = n["depth"], p = n["plane"], w = n["workspace"];
    CloudOptions o;
    o.depth = {d["min_m"].as<double>(),         d["max_m"].as<double>(),
               d["jump_m"].as<double>(),        d["sigma_spatial_px"].as<double>(),
               d["sigma_range_m"].as<double>(), d["min_support"].as<int>(),
               d["bilateral_radius"].as<int>()};
    o.workspace = {vector3(w["min"]), vector3(w["max"])};
    o.plane = {p["threshold_m"].as<double>(),  p["min_fraction"].as<double>(),
               p["max_tilt_deg"].as<double>(), p["min_inliers"].as<std::size_t>(),
               p["iterations"].as<unsigned>(), p["seed"].as<unsigned>(),
               vector3(p["prior_normal"])};
    o.voxel_m = n["voxel_m"].as<double>();
    o.outlier_radius_m = n["outlier_radius_m"].as<double>();
    o.normal_radius_m = n["normal_radius_m"].as<double>();
    o.normal_k = n["normal_k"].as<std::size_t>();
    o.min_neighbors = n["min_neighbors"].as<std::size_t>();
    o.erosion_radius = n["erosion_radius"].as<int>();
    const auto a = o.workspace.low, b = o.workspace.high;
    if (!(a.x < b.x && a.y < b.y && a.z < b.z && o.normal_k >= 3 && o.erosion_radius >= 0 &&
          o.erosion_radius <= 16))
        throw std::invalid_argument("Invalid workspace or neighborhood configuration");
    return o;
}
} // namespace vision_engine
