#include "vision_engine/core/buffered_grabber.hpp"
#include "vision_engine/io/bop.hpp"
#include <gtest/gtest.h>
#include <lodepng.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>

namespace {
using namespace vision_engine;
namespace fs = std::filesystem;

class BopTest : public ::testing::Test {
  protected:
    fs::path root;

    void SetUp() override {
        auto base = fs::temp_directory_path();
        do {
            root = base / ("ve-bop-test-" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        } while (!fs::create_directory(root));
        for (const auto* name : {"rgb", "gray", "depth", "mask_visib"})
            fs::create_directory(root / name);
        std::ofstream(root / "scene_camera.json")
            << R"({"12":{"cam_K":[4,0,1,0,5,1,0,0,1],"depth_scale":0.1},"2":{"cam_K":[2,0.2,0,0,3,0,0,0,1],"depth_scale":1}})";
        image("gray/000002.png", {21, 82}, LCT_GREY, 8);
        image("rgb/000012.png", {10, 20, 30, 40, 50, 60}, LCT_RGB, 8);
        image("depth/000002.png", {0, 0, 0x12, 0x34}, LCT_GREY, 16);
        image("depth/000012.png", {0x01, 0x00, 0xff, 0xff}, LCT_GREY, 16);
    }

    void TearDown() override {
        std::error_code ec;
        fs::remove_all(root, ec);
    }

    void image(const std::string& name, const std::vector<unsigned char>& pixels, LodePNGColorType type,
               unsigned bits) {
        // Disable automatic PNG format reduction: an 8-bit depth fixture must stay 8-bit.
        lodepng::State state;
        state.encoder.auto_convert = 0;
        state.info_raw.colortype = type;
        state.info_raw.bitdepth = bits;
        state.info_png.color.colortype = type;
        state.info_png.color.bitdepth = bits;
        std::vector<unsigned char> data;
        ASSERT_EQ(lodepng::encode(data, pixels.data(), 2, 1, state), 0u);
        ASSERT_EQ(lodepng::save_file(data, (root / name).string()), 0u);
    }
};

TEST_F(BopTest, StreamsNumericallySortedSparseFramesWithPerFrameKScaleAndGray) {
    BopGrabber g(root);
    ASSERT_EQ(g.frame_ids(), (std::vector<int>{2, 12}));
    auto a = g.next(), b = g.next();
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_FALSE(g.next());
    EXPECT_FALSE(g.next());
    EXPECT_FALSE(a->metadata().has_capture_time);
    EXPECT_EQ(a->metadata().color_format, ColorFormat::gray8);
    EXPECT_EQ(a->color()[1], 82);
    EXPECT_EQ(a->depth()[1], 0x1234);
    EXPECT_NEAR(a->metadata().camera.skew, .2, 1e-14);
    EXPECT_EQ(b->depth()[0], 256);
    EXPECT_EQ(b->depth()[1], 65535);
    EXPECT_EQ(b->color()[2], 30);
    EXPECT_DOUBLE_EQ(b->metadata().meters_per_depth_unit, .0001);
    EXPECT_DOUBLE_EQ(b->metadata().camera.fx, 4);
    EXPECT_TRUE(g.annotations(2).empty());
}

TEST_F(BopTest, RejectsWrongDepthTypeWithoutAdvancingAndDetectsMissingFiles) {
    image("depth/000002.png", {2, 5}, LCT_GREY, 8);
    BopGrabber g(root);
    EXPECT_THROW((void)g.next(), std::runtime_error);
    image("depth/000002.png", {1, 2, 3, 4}, LCT_GREY, 16);
    EXPECT_EQ(g.next()->metadata().sequence, 2u);
    fs::remove(root / "rgb/000012.png");
    EXPECT_THROW((void)g.next(), std::runtime_error);
}

TEST_F(BopTest, LabelsRepeatedObjectByInstanceIndexAndConvertsPoseMillimetres) {
    std::ofstream(root / "scene_gt.json")
        << R"({"2":[{"obj_id":22,"cam_R_m2c":[1,0,0,0,1,0,0,0,1],"cam_t_m2c":[100,0,700]},{"obj_id":22,"cam_R_m2c":[0,-1,0,1,0,0,0,0,1],"cam_t_m2c":[-100,0,680]}]})";
    std::ofstream(root / "scene_gt_info.json") << R"({"2":[{"visib_fract":1},{"visib_fract":0.5}]})";
    image("mask_visib/000002_000001.png", {0, 255}, LCT_GREY, 8);
    BopGrabber g(root);
    auto f = g.read(2);
    auto annotations = g.annotations(2);
    ASSERT_EQ(annotations.size(), 2u);
    EXPECT_EQ(annotations[1].object_id, 22);
    EXPECT_DOUBLE_EQ(annotations[1].camera_from_object.translation_m.x, -.1);
    EXPECT_DOUBLE_EQ(annotations[1].visible_fraction.value(), .5);
    EXPECT_EQ(g.visible_mask(*f, 1), (Mask{0, 255}));
    EXPECT_THROW((void)g.visible_mask(*f, 0), std::runtime_error);
}

TEST_F(BopTest, RejectsImproperRotation) {
    std::ofstream(root / "scene_gt.json")
        << R"({"2":[{"obj_id":3,"cam_R_m2c":[1,0,0,0,1,0,0,0,-1],"cam_t_m2c":[0,0,2]}]})";
    BopGrabber g(root);
    EXPECT_THROW((void)g.annotations(2), std::invalid_argument);
}

TEST_F(BopTest, BufferedReplayDrainsValidFrameBeforeReportingDecodeError) {
    fs::remove(root / "depth/000012.png");
    BufferedGrabber b(std::make_unique<BopGrabber>(root));
    auto first = b.next();
    ASSERT_TRUE(first);
    EXPECT_EQ(first->metadata().sequence, 2u);
    EXPECT_THROW((void)b.next(), std::runtime_error);
}

TEST_F(BopTest, ValidatesContinuousSymmetryAxisAndPhysicalScale) {
    const auto path = root / "catalog.yaml";
    const auto save = [&](const std::string& axis, double scale) {
        std::ofstream file(path);
        file << "length_unit: m\nobjects:\n  1:\n    cad: models/a.ply\n    model_scale_to_m: " << scale
             << "\n    diameter_m: 0.04\n    bounds_min_m: [0, 0, 0]\n    bounds_size_m: [0.02, 0.02, 0.03]\n"
             << "    symmetry: continuous_symmetric\n    axis: " << axis << "\n    offset_m: [0, 0, 0]\n";
    };
    save("[0, 0, 1]", 0.001);
    ASSERT_EQ(load_objects(path).front().symmetry, Symmetry::continuous);
    save("[0, 0, 2]", 0.001);
    EXPECT_THROW((void)load_objects(path), std::invalid_argument);
    save("[0, 0, 1]", 0.0);
    EXPECT_THROW((void)load_objects(path), std::invalid_argument);
}

TEST_F(BopTest, CameraAdaptersForwardTheSameImmutableFrame) {
    BopGrabber g(root);
    const auto frame = g.read(2);
    RealSenseGrabber a([&] { return frame; });
    OrbbecGrabber b([&] { return frame; });
    EXPECT_EQ(a.next().get(), frame.get());
    EXPECT_EQ(b.next().get(), frame.get());
}

TEST_F(BopTest, ReadsAsciiPlyPolygonAndRejectsInvalidIndex) {
    const auto file = root / "model.ply";
    std::ofstream(file)
        << "ply\nformat ascii 1.0\nelement vertex 4\nproperty float z\nproperty float x\nproperty float y\n"
           "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n0 100 0\n0 100 100\n0 "
           "0 100\n4 0 1 2 3\n";
    const auto m = read_mesh(file, .001);
    ASSERT_EQ(m.triangles.size(), 2u);
    EXPECT_DOUBLE_EQ(m.vertices_m[2].x, .1);
    const auto broken = root / "bad.ply";
    std::ofstream(broken)
        << "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\n"
           "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n3 0 1 2\n";
    EXPECT_THROW((void)read_mesh(broken, .001), std::runtime_error);
}

TEST_F(BopTest, LoadsBinaryPlyAndBothStlEncodings) {
    auto ply = root / "triangle.ply";
    std::ofstream p(ply, std::ios::binary);
    p << "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float "
         "y\nproperty float z\n"
         "element face 1\nproperty list uchar int vertex_indices\nend_header\n";
    const float xyz[]{0, 0, 0, 100, 0, 0, 0, 100, 0};
    p.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
    p.put(3);
    const std::int32_t indices[]{0, 1, 2};
    p.write(reinterpret_cast<const char*>(indices), sizeof(indices));
    p.close();
    EXPECT_DOUBLE_EQ(read_mesh(ply, .001).vertices_m[1].x, .1);
    auto ascii = root / "ascii.stl";
    std::ofstream(ascii) << "solid t\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\n"
                            "vertex 100 0 0\nvertex 0 100 0\nendloop\nendfacet\nendsolid\n";
    EXPECT_DOUBLE_EQ(read_mesh(ascii, .001).vertices_m[2].y, .1);
    auto stl = root / "binary.stl";
    std::ofstream b(stl, std::ios::binary);
    std::string head(80, ' ');
    head.replace(0, 5, "solid");
    b.write(head.data(), 80);
    const std::uint32_t count = 1;
    b.write(reinterpret_cast<const char*>(&count), 4);
    const float normal[]{0, 0, 1};
    b.write(reinterpret_cast<const char*>(normal), 12);
    b.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
    b.put(0);
    b.put(0);
    b.close();
    EXPECT_DOUBLE_EQ(read_mesh(stl, .001).vertices_m[1].x, .1);
}
} // namespace
