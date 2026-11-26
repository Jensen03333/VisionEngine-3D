#pragma once

#include <Eigen/Core>

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace vision_engine {

enum class ColorFormat { rgb8, gray8 };

// Registered pinhole grid in pixels; skew is the off-diagonal K(0,1).
struct CameraIntrinsics {
    using Matrix = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
    std::uint32_t width{};
    std::uint32_t height{};
    double fx{};
    double fy{};
    double cx{};
    double cy{};
    double skew = 0.0;

    [[nodiscard]] Matrix matrix() const noexcept;
};

struct FrameMetadata {
    std::uint64_t sequence{};
    std::chrono::nanoseconds capture_time{}; // Relative to the source's clock origin.
    CameraIntrinsics camera{};
    ColorFormat color_format = ColorFormat::rgb8;
    double meters_per_depth_unit{};
    bool has_capture_time = true;
};

// Each acquisition source transfers two tightly packed, already aligned rasters.
class FrameContext final {
public:
    using Ptr = std::shared_ptr<const FrameContext>;
    using ColorBuffer = std::vector<std::uint8_t>;
    using DepthBuffer = std::vector<std::uint16_t>;

    FrameContext(FrameMetadata metadata, ColorBuffer&& color, DepthBuffer&& depth);
    FrameContext(const FrameContext&) = delete;
    FrameContext& operator=(const FrameContext&) = delete;
    FrameContext(FrameContext&&) = delete;
    FrameContext& operator=(FrameContext&&) = delete;

    [[nodiscard]] const FrameMetadata& metadata() const noexcept { return metadata_; }
    [[nodiscard]] const ColorBuffer& color() const noexcept { return color_; }
    [[nodiscard]] const DepthBuffer& depth() const noexcept { return depth_; }

private:
    FrameMetadata metadata_;
    ColorBuffer color_;
    DepthBuffer depth_;
};

} // namespace vision_engine
