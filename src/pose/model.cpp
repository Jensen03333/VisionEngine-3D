#include "detail.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <limits>
#include <random>
#include <stdexcept>

namespace vision_engine::pose {
const char* name(Status s) {
    switch (s) {
    case Status::consensus: return "consensus";
    case Status::converged: return "converged";
    case Status::insufficient_overlap: return "insufficient_overlap";
    case Status::no_consensus: return "no_consensus";
    case Status::degenerate: return "degenerate";
    case Status::iteration_limit: return "iteration_limit";
    case Status::stalled: return "stalled";
    }
    throw std::invalid_argument("Unknown registration status");
}

void detail::Support::report(Registration& result, std::size_t total) const {
    result.inliers = count;
    result.model_points = total;
    result.fitness = total ? static_cast<double>(count) / static_cast<double>(total) : 0;
    result.rmse_mm.reset();
    result.plane_rmse_mm.reset();
    if (count) {
        result.rmse_mm = 1000 * std::sqrt(squared / static_cast<double>(count));
        result.plane_rmse_mm = 1000 * std::sqrt(plane_squared / static_cast<double>(count));
    }
}

void detail::validate(const FpfhOptions& o) {
    if (!(positive(o.voxel_m) && positive(o.feature_radius_m) && o.feature_radius_m > o.voxel_m &&
          positive(o.correspondence_m) && o.edge_ratio > 0 && o.edge_ratio <= 1 &&
          o.min_fitness > 0 && o.min_fitness <= 1 && o.normal_cosine >= -1 && o.normal_cosine <= 1 &&
          o.max_neighbors >= 4 && o.max_neighbors <= 256 && o.trials > 0))
        throw std::invalid_argument("Invalid FPFH/RANSAC options");
}

void detail::validate(const IcpOptions& o) {
    if (o.scales.empty() || (o.kernel != Kernel::huber && o.kernel != Kernel::tukey) ||
        !(o.normal_cosine >= -1 && o.normal_cosine <= 1 && o.min_fitness > 0 && o.min_fitness <= 1 &&
          o.min_inliers >= 6 && positive(o.translation_tolerance_m) && positive(o.rotation_tolerance_rad)))
        throw std::invalid_argument("Invalid ICP options");
    double previous_leaf = std::numeric_limits<double>::infinity(), previous_radius = previous_leaf;
    for (const auto& level : o.scales) {
        if (!(positive(level.voxel_m) && positive(level.correspondence_m) && positive(level.kernel_m) &&
              level.max_iterations && level.voxel_m < previous_leaf && level.correspondence_m <= previous_radius))
            throw std::invalid_argument("Expected positive, coarse-to-fine ICP schedule");
        previous_leaf = level.voxel_m;
        previous_radius = level.correspondence_m;
    }
}

PoseOptions load_pose_options(const std::filesystem::path& yaml) {
    const auto n = YAML::LoadFile(yaml.string())["pose"];
    const auto c = n["fpfh"], f = n["icp"];
    PoseOptions o;
    if (const auto p = n["ppf"]) {
        auto& v = o.ppf;
        v.voxel_m = p["voxel_m"].as<double>();
        v.distance_step_m = p["distance_step_m"].as<double>();
        v.angle_bins = p["angle_bins"].as<unsigned>();
        v.model_budget = p["model_budget"].as<unsigned>();
        v.scene_budget = p["scene_budget"].as<unsigned>();
        v.references = p["references"].as<unsigned>();
        v.workers = p["workers"].as<unsigned>();
#ifdef VE_PARALLEL_KERNELS
        if (p["parallel_workers"]) v.workers=p["parallel_workers"].as<unsigned>();
#endif
        v.cluster_translation_m = p["cluster_translation_m"].as<double>();
        v.cluster_rotation_deg = p["cluster_rotation_deg"].as<double>();
        v.correspondence_m = p["correspondence_m"].as<double>();
        v.normal_cosine = p["normal_cosine"].as<double>();
        v.min_fitness = p["min_fitness"].as<double>();
        v.min_scene_coverage = p["min_scene_coverage"].as<double>();
        detail::validate(v);
    }
    o.surface_samples = n["surface_samples"].as<std::size_t>();
    o.coarse = {c["voxel_m"].as<double>(), c["feature_radius_m"].as<double>(), c["correspondence_m"].as<double>(),
                c["edge_ratio"].as<double>(), c["min_fitness"].as<double>(), c["normal_cosine"].as<double>(),
                c["max_neighbors"].as<unsigned>(), c["trials"].as<unsigned>(), c["seed"].as<unsigned>()};
    auto& fine = o.fine;
    const auto kernel = f["kernel"].as<std::string>();
    if (kernel != "huber" && kernel != "tukey")
        throw std::invalid_argument("Expected huber or tukey");
    fine.kernel = kernel == "huber" ? Kernel::huber : Kernel::tukey;
    fine.normal_cosine = f["normal_cosine"].as<double>();
    fine.min_fitness = f["min_fitness"].as<double>();
    fine.min_inliers = f["min_inliers"].as<std::size_t>();
    fine.translation_tolerance_m = f["translation_tolerance_m"].as<double>();
    fine.rotation_tolerance_rad = f["rotation_tolerance_rad"].as<double>();
    fine.scales.clear();
    for (const auto& s : f["scales"])
        fine.scales.push_back({s["voxel_m"].as<double>(), s["correspondence_m"].as<double>(),
                               s["kernel_m"].as<double>(), s["max_iterations"].as<unsigned>()});
    detail::validate(o.coarse);
    detail::validate(fine);
    if (o.surface_samples < 3 || o.surface_samples > 1000000)
        throw std::invalid_argument("Invalid CAD surface sample budget");
    return o;
}

Cloud sample_surface(const Mesh& mesh, std::size_t count, unsigned seed) {
    if (!count || count > 1000000 || mesh.triangles.empty())
        throw std::invalid_argument("Invalid CAD surface or sample budget");
    std::vector<double> accumulated;
    accumulated.reserve(mesh.triangles.size());
    double area2 = 0;
    for (const auto& face : mesh.triangles) {
        const auto a = mesh.vertices_m.at(face[0]);
        area2 += length(cross(mesh.vertices_m.at(face[1]) - a, mesh.vertices_m.at(face[2]) - a));
        accumulated.push_back(area2);
    }
    if (!detail::positive(area2))
        throw std::invalid_argument("CAD surface needs positive finite area");
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> uniform(0, 1);
    Cloud cloud;
    cloud.reserve(count);
    std::size_t index = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const double target = (static_cast<double>(i) + uniform(rng)) / static_cast<double>(count) * area2;
        while (index + 1 < accumulated.size() && accumulated[index] <= target)
            ++index;
        const auto& face = mesh.triangles[index];
        const auto a = mesh.vertices_m[face[0]], ab = mesh.vertices_m[face[1]] - a, ac = mesh.vertices_m[face[2]] - a;
        const auto n = cross(ab, ac);
        const double u = std::sqrt(uniform(rng)), v = uniform(rng);
        cloud.push_back({a + ab * (u * (1 - v)) + ac * (u * v), {}, n * (1 / length(n))});
    }
    return cloud;
}
} // namespace vision_engine::pose
