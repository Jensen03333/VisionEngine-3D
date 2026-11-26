#include "detail.hpp"
#include <algorithm>
#include <stdexcept>

namespace vision_engine::pose {
namespace {
constexpr int bins = 11;
int bin(double value) { // Map [-1, 1] to eleven equal-width bins, including the upper endpoint.
    return std::clamp(static_cast<int>(std::floor((value + 1) * (.5 * bins))), 0, bins - 1);
}

bool accumulate_pair(const Point& a, const Point& b, double distance, Descriptor& histogram) {
    Vec3 u = a.normal, other = b.normal, d = (b.position - a.position) * (1 / distance);
    if (std::abs(dot(u, d)) < std::abs(dot(other, d))) {
        std::swap(u, other);
        d = d * -1;
    }
    const Vec3 axis = cross(d, u);
    const double magnitude = length(axis);
    if (magnitude < 1e-10)
        return false;
    const auto v = axis * (1 / magnitude), w = cross(u, v);
    const double theta = std::atan2(dot(w, other), dot(u, other));
    ++histogram[bin(dot(v, other))];
    ++histogram[bins + bin(dot(u, d))];
    ++histogram[2 * bins + bin(theta / std::acos(-1.0))];
    return true;
}
} // namespace

std::vector<Descriptor> fpfh_descriptors(const Cloud& oriented, double radius, unsigned max_neighbors) {
    if (!(detail::positive(radius) && max_neighbors >= 4 && max_neighbors <= 256))
        throw std::invalid_argument("Invalid FPFH neighborhood");
    for (const auto& p : oriented)
        if (!(std::abs(length(p.normal) - 1) < 1e-5))
            throw std::invalid_argument("FPFH requires unit normals");
    const KdTree tree(oriented);
    std::vector<KdTree::Hit> hits;
    std::vector<Descriptor> spfh(oriented.size()), result(oriented.size());
    std::vector<bool> valid(oriented.size());
    const auto neighbors = [&](std::size_t i) {
        tree.query(oriented[i].position, radius * radius, max_neighbors + 1, hits);
    };
    for (std::size_t i = 0; i < oriented.size(); ++i) {
        neighbors(i);
        unsigned count = 0;
        for (const auto& [squared, j] : hits)
            if (squared > 0 && accumulate_pair(oriented[i], oriented[j], std::sqrt(squared), spfh[i]))
                ++count;
        valid[i] = count >= 3;
        if (valid[i])
            for (auto& component : spfh[i])
                component /= static_cast<float>(count);
    }
    for (std::size_t i = 0; i < oriented.size(); ++i) {
        if (!valid[i])
            continue;
        neighbors(i);
        std::array<double, 33> weighted{};
        double total = 0;
        for (const auto& [squared, j] : hits) {
            if (squared == 0 || !valid[j])
                continue;
            const double w = 1 / std::sqrt(squared);
            total += w;
            for (std::size_t b = 0; b < weighted.size(); ++b)
                weighted[b] += w * spfh[j][b];
        }
        if (total > 0)
            for (std::size_t b = 0; b < weighted.size(); ++b)
                result[i][b] = static_cast<float>(.5 * (spfh[i][b] + weighted[b] / total));
    }
    return result;
}
} // namespace vision_engine::pose
