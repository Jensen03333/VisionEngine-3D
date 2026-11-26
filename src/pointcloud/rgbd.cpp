#include "vision_engine/pointcloud/rgbd.hpp"
#include "vision_engine/core/parallel.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vision_engine {
namespace {
void check_grid(std::size_t n, std::uint32_t w, std::uint32_t h) {
    if (!w || !h || w > static_cast<unsigned>(std::numeric_limits<int>::max() - 32) ||
        h > static_cast<unsigned>(std::numeric_limits<int>::max() - 32) || std::uint64_t{w} * h != n)
        throw std::invalid_argument("Depth or mask dimensions do not match the grid");
}

std::size_t at(int x, int y, int w) {
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x);
}
} // namespace

std::vector<float> metric_depth(const FrameContext& frame) {
    std::vector<float> result;
    result.reserve(frame.depth().size());
    for (auto raw : frame.depth())
        result.push_back(static_cast<float>(raw * frame.metadata().meters_per_depth_unit));
    return result;
}

DepthResult clean_depth(const std::vector<float>& input, std::uint32_t width, std::uint32_t height,
                        const DepthOptions& o) {
    check_grid(input.size(), width, height);
    if (!(o.min_m > 0 && o.max_m > o.min_m && std::isfinite(o.max_m) && o.jump_m > 0 &&
          std::isfinite(o.jump_m) && o.sigma_spatial_px > 0 && std::isfinite(o.sigma_spatial_px) &&
          o.sigma_range_m > 0 && std::isfinite(o.sigma_range_m) && o.min_support >= 1 && o.min_support <= 8 &&
          o.bilateral_radius >= 0 && o.bilateral_radius <= 16))
        throw std::invalid_argument("Invalid depth filter options");
    const int w = static_cast<int>(width), h = static_cast<int>(height);
    DepthResult result;
    result.rejected_flying.resize(input.size(), 0);
    std::vector<float> valid = input;
    for (auto& z : valid) {
        if (!(std::isfinite(z) && z >= o.min_m && z <= o.max_m)) {
            z = 0;
            ++result.invalid;
        }
    }
    auto retained = valid;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const auto i = at(x, y, w);
            const double z = valid[i];
            if (z == 0)
                continue;
            int similar = 0, nearer = 0, farther = 0, available = 0;
            for (int v = std::max(0, y - 1); v <= std::min(h - 1, y + 1); ++v)
                for (int u = std::max(0, x - 1); u <= std::min(w - 1, x + 1); ++u) {
                    if (u == x && v == y)
                        continue;
                    ++available;
                    const double nz = valid[at(u, v, w)];
                    if (nz == 0)
                        continue;
                    if (nz < z - o.jump_m)
                        ++nearer;
                    else if (nz > z + o.jump_m)
                        ++farther;
                    else
                        ++similar;
                }
            // Keep the same support fraction when the 3x3 stencil crosses an image edge.
            const int required = (o.min_support * available + 7) / 8;
            const bool between_layers = nearer > 0 && farther > 0;
            const bool isolated = similar == 0 && nearer + farther >= std::max(3, required);
            if (similar < required && (between_layers || isolated)) {
                retained[i] = 0;
                result.rejected_flying[i] = 255;
                ++result.flying;
            }
        }
    if (o.bilateral_radius == 0) {
        result.meters = std::move(retained);
        return result;
    }
    result.meters.resize(input.size(), 0);
    const int r = o.bilateral_radius, stride = 2 * r + 1;
    std::vector<double> spatial(static_cast<std::size_t>(stride * stride));
    for (int dy = -r; dy <= r; ++dy)
        for (int dx = -r; dx <= r; ++dx)
            spatial[at(dx + r, dy + r, stride)] =
                std::exp(-(dx * dx + dy * dy) / (2 * o.sigma_spatial_px * o.sigma_spatial_px));
    const double range_factor = -0.5 / (o.sigma_range_m * o.sigma_range_m);
    const auto blocks = geometry_blocks(height, 32);
    parallel_blocks(blocks, [&](unsigned block) {
        for (int y = static_cast<int>(block * height / blocks);
             y < static_cast<int>((block + 1) * height / blocks); ++y)
            for (int x = 0; x < w; ++x) {
                const auto i = at(x, y, w);
                const double z = retained[i];
                if (z == 0)
                    continue;
                double weighted = 0, weights = 0;
                for (int v = std::max(0, y - r); v <= std::min(h - 1, y + r); ++v)
                    for (int u = std::max(0, x - r); u <= std::min(w - 1, x + r); ++u) {
                        const double nz = retained[at(u, v, w)], dz = nz - z;
                        if (nz == 0 || std::abs(dz) > o.jump_m)
                            continue;
                        const double weight =
                            spatial[at(u - x + r, v - y + r, stride)] * std::exp(dz * dz * range_factor);
                        weighted += weight * nz;
                        weights += weight;
                    }
                result.meters[i] = static_cast<float>(weighted / weights);
            }
    });
    return result;
}

Mask erode_mask(const Mask& mask, std::uint32_t width, std::uint32_t height, int radius) {
    check_grid(mask.size(), width, height);
    if (radius < 0 || radius > 16)
        throw std::invalid_argument("Invalid erosion radius");
    const int w = static_cast<int>(width), h = static_cast<int>(height);
    Mask result(mask.size(), 0);
    for (int y = radius; y < h - radius; ++y)
        for (int x = radius; x < w - radius; ++x) {
            if (!mask[at(x, y, w)])
                continue;
            bool keep = true;
            for (int v = y - radius; keep && v <= y + radius; ++v)
                for (int u = x - radius; u <= x + radius; ++u)
                    if (!mask[at(u, v, w)]) {
                        keep = false;
                        break;
                    }
            if (keep)
                result[at(x, y, w)] = 255;
        }
    return result;
}

Cloud backproject(const FrameContext& frame, const std::vector<float>& depth, const Mask* mask) {
    const auto& meta = frame.metadata();
    const auto& k = meta.camera;
    check_grid(depth.size(), k.width, k.height);
    if (mask && mask->size() != depth.size())
        throw std::invalid_argument("Unaligned mask");
    Cloud cloud;
    cloud.reserve(mask ? static_cast<std::size_t>(
                             std::count_if(mask->begin(), mask->end(), [](auto v) { return v != 0; }))
                       : depth.size());
    for (std::uint32_t y = 0; y < k.height; ++y) {
        const double yn = (static_cast<double>(y) - k.cy) / k.fy;
        for (std::uint32_t x = 0; x < k.width; ++x) {
            const auto i = static_cast<std::size_t>(y) * k.width + x;
            const double z = depth[i];
            if (!(std::isfinite(z) && z > 0) || (mask && !(*mask)[i]))
                continue;
            Color color;
            if (meta.color_format == ColorFormat::gray8)
                color.fill(frame.color()[i]);
            else
                std::copy_n(frame.color().data() + 3 * i, 3, color.begin());
            const double xn = (static_cast<double>(x) - k.cx - k.skew * yn) / k.fx;
            cloud.push_back({{xn * z, yn * z, z}, color, {}});
        }
    }
    return cloud;
}
} // namespace vision_engine
