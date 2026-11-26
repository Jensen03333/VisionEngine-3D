#include "vision_engine/core/frame_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vision_engine {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::length_error("Frame size exceeds the addressable range");
    }
    return a * b;
}

std::size_t channel_count(ColorFormat format) {
    switch (format) {
    case ColorFormat::rgb8:  return 3;
    case ColorFormat::gray8: return 1;
    }
    throw std::invalid_argument("Unsupported color format");
}

} // namespace

CameraIntrinsics::Matrix CameraIntrinsics::matrix() const noexcept {
    const std::array<double, 9> rows{fx, skew, cx,
                                     0.0, fy, cy,
                                     0.0, 0.0, 1.0};
    Matrix k;
    std::copy(rows.begin(), rows.end(), k.data());
    return k;
}

FrameContext::FrameContext(FrameMetadata metadata, ColorBuffer&& color, DepthBuffer&& depth)
    : metadata_(metadata) {
    const auto& k = metadata.camera;
    if (k.width == 0 || k.height == 0) {
        throw std::invalid_argument("Frame width and height must be positive");
    }
    if (!std::isfinite(k.fx) || !std::isfinite(k.fy) || k.fx <= 0.0 || k.fy <= 0.0 ||
        !std::isfinite(k.cx) || !std::isfinite(k.cy) || !std::isfinite(k.skew)) {
        throw std::invalid_argument("Invalid pinhole intrinsics");
    }
    if (!std::isfinite(metadata.meters_per_depth_unit) || metadata.meters_per_depth_unit <= 0.0) {
        throw std::invalid_argument("Invalid metric depth scale");
    }
    const auto pixels = checked_product(k.width, k.height);
    const auto color_size = checked_product(pixels, channel_count(metadata.color_format));
    if (color.size() != color_size || depth.size() != pixels) {
        throw std::invalid_argument("Raster sizes do not match the registered camera grid");
    }
    // Validation precedes transfer: a rejected frame leaves the producer's buffers intact.
    color_ = std::move(color);
    depth_ = std::move(depth);
}

} // namespace vision_engine
