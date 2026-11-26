#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace vision_engine {
struct Vec3 {
    double x{}, y{}, z{};
};

Vec3 operator+(Vec3 a, Vec3 b) noexcept;
Vec3 operator-(Vec3 a, Vec3 b) noexcept;
Vec3 operator*(Vec3 a, double scale) noexcept;
double dot(Vec3 a, Vec3 b) noexcept;
Vec3 cross(Vec3 a, Vec3 b) noexcept;
double length(Vec3 a) noexcept;

using Color = std::array<std::uint8_t, 3>;

struct Point {
    Vec3 position;
    Color rgb{};
    Vec3 normal{};
};

using Cloud = std::vector<Point>;
using Mask = std::vector<std::uint8_t>;

struct Workspace {
    Vec3 low, high;
    bool contains(Vec3 p) const noexcept;
};

struct Plane {
    Vec3 normal{};
    double offset_m{};
    std::size_t inliers{};
    double rms_m{};
};

struct PlaneOptions {
    double threshold_m{}, min_fraction{}, max_tilt_deg{};
    std::size_t min_inliers{};
    unsigned iterations{}, seed{};
    Vec3 prior_normal{};
};

struct DepthOptions {
    double min_m{}, max_m{}, jump_m{}, sigma_spatial_px{}, sigma_range_m{};
    int min_support{}, bilateral_radius{};
};

struct CloudOptions {
    Workspace workspace;
    double voxel_m{}, outlier_radius_m{}, normal_radius_m{};
    std::size_t min_neighbors{}, normal_k{};
    int erosion_radius{};
    DepthOptions depth;
    PlaneOptions plane;
};

CloudOptions load_options(const std::filesystem::path& yaml);
Cloud pass_through(const Cloud& points, const Workspace& box);
Cloud voxel_centroids(const Cloud& points, double leaf_m);
// Averages unit directions, omitting voxels whose normals cancel.
Cloud oriented_voxel_centroids(const Cloud& points, double leaf_m);
Plane fit_support_plane(const Cloud& points, const PlaneOptions& options);
Cloud without_plane(const Cloud& points, const Plane& plane, double threshold_m);
Cloud radius_filter(const Cloud& points, double radius_m, std::size_t other_neighbors);
Cloud oriented_normals(const Cloud& points, std::size_t k, double max_radius_m, Vec3 viewpoint = {});
void write_cloud(const std::filesystem::path& path, const Cloud& points);
} // namespace vision_engine
