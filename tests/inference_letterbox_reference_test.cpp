#include "vision_engine/infer/ort_seg_engine.hpp"
#include "vision_engine/io/bop.hpp"
#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

namespace {
using namespace vision_engine;
using namespace vision_engine::infer;

TEST(LetterboxReferenceTest, RealSensorCropsAgreeWithOpenCvAtEveryRgbAndGrayPixel) {
    const auto root = std::filesystem::u8path(VE_PHASE4_FIXTURE_ROOT);
    auto sensor = read_color_png(root / "datasets/raw/tless_phase1/test_primesense/000014/rgb/000002.png");
    ASSERT_EQ(sensor.format, ColorFormat::rgb8);
    const cv::Mat rgb(sensor.height, sensor.width, CV_8UC3, sensor.pixels.data());
    constexpr int side = 512;
    for (cv::Size crop : {cv::Size{720, 540}, {719, 501}, {297, 499}, {511, 297}, {256, 230}, {513, 256}}) {
        for (bool gray : {false, true}) {
            SCOPED_TRACE(::testing::Message() << crop.width << "x" << crop.height << " gray=" << gray);
            cv::Mat pixels = rgb(cv::Rect({0, 0}, crop)).clone();
            if (gray)
                cv::cvtColor(pixels, pixels, cv::COLOR_RGB2GRAY);
            FrameContext::ColorBuffer bytes(pixels.datastart, pixels.dataend);
            std::vector<float> native;
            const auto l = prepare_rgb(bytes, crop.width, crop.height, gray ? ColorFormat::gray8 : ColorFormat::rgb8,
                                       side, native);
            const double scale = static_cast<double>(side) / std::max(crop.width, crop.height);
            const cv::Size size{cvRound(crop.width * scale), cvRound(crop.height * scale)};
            cv::Mat reference(side, side, pixels.type(), cv::Scalar::all(114));
            cv::Mat resized;
            cv::resize(pixels, resized, size, 0, 0, cv::INTER_LINEAR);
            resized.copyTo(reference(cv::Rect({(side - size.width) / 2, (side - size.height) / 2}, size)));
            ASSERT_EQ(size.width, l.resized_width);
            ASSERT_EQ(size.height, l.resized_height);
            std::size_t mismatches = 0;
            for (int y = 0; y < side; ++y) {
                const auto *row = reference.ptr<unsigned char>(y);
                for (int x = 0; x < side; ++x)
                    for (int c = 0; c < 3; ++c)
                        mismatches += native[(c * side + y) * side + x] != row[gray ? x : 3 * x + c] / 255.f;
            }
            EXPECT_EQ(mismatches, 0u);
        }
    }
}
} // namespace
