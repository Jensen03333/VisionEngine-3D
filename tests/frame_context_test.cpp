#include "vision_engine/core/frame_context.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ve = vision_engine;
using Frame = ve::FrameContext;
using namespace std::chrono_literals;

namespace {

ve::FrameMetadata metadata() {
    return {42, 123ns, {2, 2, 520.0, 510.0, 0.4, 0.6, 0.25}, ve::ColorFormat::rgb8, 0.001};
}

void construct_rgb(const ve::FrameMetadata& meta) {
    const Frame frame(meta, Frame::ColorBuffer(12), Frame::DepthBuffer(4));
}

static_assert(std::is_same_v<Frame::Ptr::element_type, const Frame>);
static_assert(!std::is_copy_constructible_v<Frame>);
static_assert(std::is_same_v<decltype(std::declval<const Frame&>().depth()), const Frame::DepthBuffer&>);

TEST(CameraIntrinsics, ReproducesPixelMatrixIncludingSkew) {
    static_assert(ve::CameraIntrinsics::Matrix::IsRowMajor);
    const std::array<double, 9> expected{520.0, 0.25, 0.4,
                                         0.0, 510.0, 0.6,
                                         0.0, 0.0, 1.0};
    const auto matrix = metadata().camera.matrix();
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), matrix.data()));
}

TEST(FrameContext, PreservesStorageAcrossOwnershipHandoff) {
    Frame::ColorBuffer rgb{10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42};
    Frame::DepthBuffer depth{10, 20, 30, 40};
    const auto* color_store = rgb.data();
    const auto* depth_store = depth.data();
    Frame::Ptr producer = std::make_shared<const Frame>(metadata(), std::move(rgb), std::move(depth));
    const Frame::Ptr consumer = producer;
    EXPECT_EQ(consumer.get(), producer.get());
    producer.reset();
    EXPECT_EQ(consumer->color().data(), color_store);
    EXPECT_EQ(consumer->depth().data(), depth_store);
    EXPECT_EQ(consumer->color().back(), 42);
    EXPECT_EQ(consumer->depth().back(), 40);
    EXPECT_EQ(consumer->metadata().sequence, 42u);
    EXPECT_EQ(consumer->metadata().capture_time.count(), 123);
}

TEST(FrameContext, PreservesGrayAndRawDepthUnits) {
    auto meta = metadata();
    meta.color_format = ve::ColorFormat::gray8;
    meta.meters_per_depth_unit = 0.0001;
    const Frame frame(meta, {2, 3, 5, 7}, {0, 1, 10000, 65535});
    EXPECT_EQ(frame.color().size(), 4u);
    EXPECT_EQ(frame.depth().front(), 0u);
    EXPECT_EQ(frame.depth().back(), 65535u);
    EXPECT_DOUBLE_EQ(frame.depth()[2] * frame.metadata().meters_per_depth_unit, 1.0);
}

TEST(FrameContext, AcceptsOffImagePrincipalPointForCroppedGrids) {
    auto meta = metadata();
    meta.camera.cx = -22.0;
    meta.camera.cy = 40.0;
    EXPECT_NO_THROW(construct_rgb(meta));
}

TEST(FrameContext, RejectsEmptyGridAndAddressOverflow) {
    EXPECT_THROW(construct_rgb(ve::FrameMetadata{}), std::invalid_argument);
    auto meta = metadata();
    meta.camera.width = 0;
    EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
    meta = metadata();
    meta.camera.height = 0;
    EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
    meta.camera.width = meta.camera.height = std::numeric_limits<std::uint32_t>::max();
    EXPECT_THROW(construct_rgb(meta), std::length_error);
}

TEST(FrameContext, RejectsNonPositiveOrNonFiniteFocalLengths) {
    for (const auto value : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        auto meta = metadata();
        meta.camera.fx = value;
        EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
        meta = metadata();
        meta.camera.fy = value;
        EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
    }
}

TEST(FrameContext, RejectsNonFinitePrincipalPointAndSkew) {
    const auto bad = std::numeric_limits<double>::quiet_NaN();
    for (auto field : {&ve::CameraIntrinsics::cx, &ve::CameraIntrinsics::cy, &ve::CameraIntrinsics::skew}) {
        auto meta = metadata();
        meta.camera.*field = bad;
        EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
    }
}

TEST(FrameContext, RejectsInvalidMetricScale) {
    for (const auto value : {0.0, -0.001, std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
        auto meta = metadata();
        meta.meters_per_depth_unit = value;
        EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
    }
}

TEST(FrameContext, ChecksBothRasterLengthsBeforeConsumingBuffers) {
    Frame::ColorBuffer rgb(12, 7);
    Frame::DepthBuffer depth(3, 1000);
    const auto* original = rgb.data();
    EXPECT_THROW((void)Frame(metadata(), std::move(rgb), std::move(depth)), std::invalid_argument);
    EXPECT_EQ(rgb.data(), original);
    EXPECT_EQ(rgb.size(), 12u);
    EXPECT_EQ(depth.size(), 3u);
    depth.resize(4);
    rgb.resize(11);
    EXPECT_THROW((void)Frame(metadata(), std::move(rgb), std::move(depth)), std::invalid_argument);
}

TEST(FrameContext, RejectsUnrecognizedColorEncoding) {
    auto meta = metadata();
    meta.color_format = static_cast<ve::ColorFormat>(37);
    EXPECT_THROW(construct_rgb(meta), std::invalid_argument);
}

} // namespace
