#include "vision_engine/infer/ort_seg_engine.hpp"
#include "vision_engine/io/bop.hpp"
#include <gtest/gtest.h>
#include <lodepng.h>
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <fstream>

namespace {
using namespace vision_engine;
using namespace vision_engine::infer;
namespace fs = std::filesystem;
const fs::path root = fs::u8path(VE_PHASE4_FIXTURE_ROOT);
const auto release = root / "models/phase3_model.json";
const auto scene = root / "datasets/raw/tless_phase1/test_primesense/000014";

void expect_archived_masks(const Segmentation &prediction) {
    // Phase 3 PyTorch, reports/phase3/test_predictions.json, image_id 14, score >= 0.60.
    // CRC32 is over pycocotools.mask.decode(segmentation).tobytes(order="C"), values 0 and 1.
    constexpr std::array<int, 4> ids{23, 23, 19, 23};
    constexpr std::array<unsigned, 4> crc{0xee3b8d6b, 0x23adaffe, 0xfb3ce831, 0xd56d84a9};
    constexpr std::array<float, 4> scores{.89794427f, .87963396f, .61323935f, .60580570f};
    ASSERT_EQ(prediction.instances.size(), ids.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        SCOPED_TRACE(i);
        const auto &d = prediction.instances[i];
        EXPECT_EQ(d.object_id, ids[i]);
        EXPECT_NEAR(d.score, scores[i], 5e-5f);
        ASSERT_EQ(d.mask.size(), 720u * 540u);
        EXPECT_EQ(lodepng_crc32(d.mask.data(), d.mask.size()), crc[i]);
    }
}

TEST(OrtReleaseTest, CpuPredictsArchivedMasksFromUnlabelledRgbdFrame) {
    const auto frame = BopGrabber(scene, false).read(2);
    OrtSegEngine engine(release, Backend::cpu);
    const auto prediction = engine.predict(*frame);
    EXPECT_FALSE(prediction.fp32_reviewed);
    expect_archived_masks(prediction);
}

TEST(OrtReleaseTest, CheckedCudaResolvesForegroundAndKeepsConfidentEmptyFrameInFp16) {
    OrtSegEngine engine(release, Backend::cuda_fp16_checked);
    const auto detected = engine.predict(*BopGrabber(scene, false).read(2));
    EXPECT_TRUE(detected.fp32_reviewed);
    expect_archived_masks(detected);
    const auto image = read_color_png(root / "datasets/generated/phase3/images/test/s12_f000034.png");
    const auto empty = engine.predict(image.pixels, image.width, image.height, image.format);
    EXPECT_FALSE(empty.fp32_reviewed);
    EXPECT_TRUE(empty.instances.empty());
}

class OrtReleaseIntegrityTest : public ::testing::Test {
  protected:
    fs::path temp;
    YAML::Node manifest;
    void SetUp() override {
        do {
            temp = fs::temp_directory_path() /
                   ("ve-ort-release-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        } while (!fs::create_directory(temp));
        manifest = YAML::LoadFile(release.string());
        auto graph = manifest["graphs"]["fp32"];
        graph["file"] = (release.parent_path() / graph["file"].as<std::string>()).u8string();
    }
    void TearDown() override {
        std::error_code ec;
        fs::remove_all(temp, ec);
    }
    void expect_rejection(const char *reason) {
        const auto path = temp / "release.yaml";
        std::ofstream(path) << manifest;
        try {
            OrtSegEngine engine(path, Backend::cpu);
            FAIL() << "Invalid release was accepted";
        } catch (const std::invalid_argument &e) {
            EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
        }
    }
};

TEST_F(OrtReleaseIntegrityTest, RejectsSingleByteChangeBeforeOpeningGraph) {
    auto graph = manifest["graphs"]["fp32"];
    const auto copy = temp / "changed.onnx";
    ASSERT_TRUE(fs::copy_file(fs::u8path(graph["file"].as<std::string>()), copy));
    graph["file"] = copy.filename().u8string();
    {
        std::fstream file(copy, std::ios::binary | std::ios::in | std::ios::out);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.seekg(-1, std::ios::end);
        const auto last = file.get();
        file.seekp(-1, std::ios::end);
        file.put(static_cast<char>(last ^ 1));
    }
    expect_rejection("SHA-256 mismatch");
}

TEST_F(OrtReleaseIntegrityTest, DetectsSwappedObjectIdsWithUnchangedGraphShape) {
    const auto first = manifest["objects"][0].as<int>();
    manifest["objects"][0] = manifest["objects"][1].as<int>();
    manifest["objects"][1] = first;
    expect_rejection("class order or T-LESS object ID");
}
} // namespace
