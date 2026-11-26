#include "vision_engine/pointcloud/geometry.hpp"
#include "scatter.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

namespace vision_engine {
Vec3 operator+(Vec3 a, Vec3 b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 operator-(Vec3 a, Vec3 b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 operator*(Vec3 a, double s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}

double dot(Vec3 a, Vec3 b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

double length(Vec3 a) noexcept {
    return std::sqrt(dot(a, a));
}

bool Workspace::contains(Vec3 p) const noexcept {
    return p.x >= low.x && p.x <= high.x && p.y >= low.y && p.y <= high.y && p.z >= low.z && p.z <= high.z;
}

Cloud pass_through(const Cloud& points, const Workspace& box) {
    Cloud result;
    result.reserve(points.size());
    for (const auto& p : points)
        if (box.contains(p.position))
            result.push_back(p);
    return result;
}

namespace {
using Cell = std::array<std::int64_t, 3>;

struct CellHash {
    std::size_t operator()(const Cell& v) const noexcept {
        std::size_t h = 0;
        for (auto i : v)
            h ^= std::hash<std::int64_t>{}(i) + 0x9e3779b9U + (h << 6) + (h >> 2);
        return h;
    }
};

std::int64_t cell_index(double p, double leaf) {
    const double n = std::floor(p / leaf);
    if (!std::isfinite(n) || n < -0x1p63 || n >= 0x1p63)
        throw std::invalid_argument("Voxel coordinate out of range");
    return static_cast<std::int64_t>(n);
}

struct Bin {
    Vec3 sum{};
    std::array<double, 3> rgb{};
    std::size_t count{};
};
struct OrientedBin : Bin {
    Vec3 normal_sum{};
};

template <bool WithNormals> Cloud reduce_voxels(const Cloud& points, double leaf) {
    if (!std::isfinite(leaf) || leaf <= 0)
        throw std::invalid_argument("Invalid voxel size");
    std::unordered_map<Cell, std::size_t, CellHash> indices;
    std::vector<std::conditional_t<WithNormals, OrientedBin, Bin>> bins;
    indices.reserve(points.size());
    bins.reserve(points.size());
    for (const auto& p : points) {
        const auto v = p.position;
        const Cell key{cell_index(v.x, leaf), cell_index(v.y, leaf), cell_index(v.z, leaf)};
        const auto entry = indices.try_emplace(key, bins.size());
        if (entry.second)
            bins.emplace_back();
        auto& bin = bins[entry.first->second];
        if constexpr (WithNormals) {
            const double magnitude = length(p.normal);
            if (!(magnitude > 0 && std::isfinite(magnitude)))
                throw std::invalid_argument("Oriented cloud requires finite nonzero normals");
            bin.normal_sum = bin.normal_sum + p.normal * (1.0 / magnitude);
        }
        bin.sum = bin.sum + v;
        ++bin.count;
        for (int i = 0; i < 3; ++i)
            bin.rgb[i] += p.rgb[i];
    }
    Cloud result;
    result.reserve(bins.size());
    for (const auto& b : bins) {
        const double inv = 1.0 / static_cast<double>(b.count);
        Point p{b.sum * inv, {}, {}};
        if constexpr (WithNormals) {
            const double magnitude = length(b.normal_sum);
            if (magnitude * inv < 1e-6)
                continue;
            p.normal = b.normal_sum * (1.0 / magnitude);
        }
        for (int i = 0; i < 3; ++i)
            p.rgb[i] = static_cast<std::uint8_t>(std::lround(b.rgb[i] * inv));
        result.push_back(p);
    }
    return result;
}
} // namespace

Cloud voxel_centroids(const Cloud& points, double leaf) {
    return reduce_voxels<false>(points, leaf);
}

Cloud oriented_voxel_centroids(const Cloud& points, double leaf) {
    return reduce_voxels<true>(points, leaf);
}

Plane fit_support_plane(const Cloud& cloud, const PlaneOptions& o) {
    const double prior_length = length(o.prior_normal);
    if (!(prior_length > 0 && std::isfinite(prior_length) && o.threshold_m > 0 &&
          std::isfinite(o.threshold_m) && o.max_tilt_deg >= 0 && o.max_tilt_deg <= 90 &&
          o.min_fraction >= 0 && o.min_fraction <= 1 && o.iterations > 0 && o.min_inliers >= 3))
        throw std::invalid_argument("Invalid plane options");
    if (cloud.size() < o.min_inliers)
        return {};
    const Vec3 prior = o.prior_normal * (1 / prior_length);
    const double min_cos = std::cos(o.max_tilt_deg * std::acos(-1.0) / 180.0);
    const auto minimum =
        std::max(o.min_inliers,
                 static_cast<std::size_t>(std::ceil(o.min_fraction * static_cast<double>(cloud.size()))));
    auto score = [&](Vec3 normal, Vec3 anchor) {
        Plane p;
        if (dot(normal, prior) < 0)
            normal = normal * (-1);
        if (dot(normal, prior) + 1e-12 < min_cos)
            return p;
        p.normal = normal;
        p.offset_m = -dot(normal, anchor);
        double squares = 0;
        for (const auto& point : cloud) {
            const double r = dot(normal, point.position) + p.offset_m;
            if (std::abs(r) <= o.threshold_m) {
                ++p.inliers;
                squares += r * r;
            }
        }
        if (p.inliers)
            p.rms_m = std::sqrt(squares / static_cast<double>(p.inliers));
        return p;
    };
    std::mt19937 rng(o.seed);
    std::uniform_int_distribution<std::size_t> pick(0, cloud.size() - 1);
    Plane best;
    for (unsigned i = 0; i < o.iterations; ++i) {
        const Vec3 a = cloud[pick(rng)].position, b = cloud[pick(rng)].position,
                   c = cloud[pick(rng)].position;
        const auto n = cross(b - a, c - a);
        const double norm = length(n);
        if (norm < 1e-12)
            continue;
        const auto fit = score(n * (1 / norm), a);
        if (fit.inliers > best.inliers || (fit.inliers == best.inliers && fit.rms_m < best.rms_m))
            best = fit;
    }
    if (best.inliers < minimum)
        return {};
    detail::Scatter scatter;
    for (const auto& p : cloud)
        if (std::abs(dot(best.normal, p.position) + best.offset_m) <= o.threshold_m)
            scatter.add(p.position);
    if (const auto n = scatter.smallest_axis()) {
        const auto refined = score(*n, scatter.mean);
        if (refined.inliers >= minimum && (refined.inliers >= best.inliers || refined.rms_m < best.rms_m))
            return refined;
    }
    return best;
}

Cloud without_plane(const Cloud& cloud, const Plane& plane, double threshold) {
    if (!(threshold > 0 && std::isfinite(threshold)))
        throw std::invalid_argument("Invalid plane distance");
    Cloud result;
    result.reserve(cloud.size());
    for (const auto& p : cloud)
        if (!plane.inliers || std::abs(dot(plane.normal, p.position) + plane.offset_m) > threshold)
            result.push_back(p);
    return result;
}

void write_cloud(const std::filesystem::path& path, const Cloud& points) {
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("Little-endian output required");
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "ply\nformat binary_little_endian 1.0\ncomment camera_optical_frame, metres\nelement vertex "
        << points.size()
        << "\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float "
           "ny\nproperty float nz\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    for (const auto& p : points) {
        const float values[]{static_cast<float>(p.position.x), static_cast<float>(p.position.y),
                             static_cast<float>(p.position.z), static_cast<float>(p.normal.x),
                             static_cast<float>(p.normal.y),   static_cast<float>(p.normal.z)};
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
        out.write(reinterpret_cast<const char*>(p.rgb.data()), 3);
    }
    out.close();
}
} // namespace vision_engine
