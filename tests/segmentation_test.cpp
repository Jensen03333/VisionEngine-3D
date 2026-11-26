#include "vision_engine/infer/ort_seg_engine.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <limits>

namespace {
using namespace vision_engine;
using namespace vision_engine::infer;

TEST(LetterboxTest, RgbChannelOrderAndOddPaddingInBothOrientations) {
    for (bool portrait : {false, true}) {
        std::vector<float> x;
        auto l =
            prepare_rgb({255, 20, 0, 0, 60, 255}, portrait ? 1 : 2, portrait ? 2 : 1, ColorFormat::rgb8, 3, x);
        EXPECT_EQ(l.resized_width, portrait ? 2 : 3);
        EXPECT_EQ(l.resized_height, portrait ? 3 : 2);
        EXPECT_EQ(l.left, 0);
        EXPECT_EQ(l.top, 0);
        EXPECT_FLOAT_EQ(x[0], 1.f);
        EXPECT_FLOAT_EQ(x[9], 20.f / 255);
        EXPECT_FLOAT_EQ(x[18], 0.f);
        EXPECT_FLOAT_EQ(x[8], 114.f / 255);
        EXPECT_FLOAT_EQ(x[9 + 8], 114.f / 255);
    }
}

TEST(LetterboxTest, BilinearMixesFourGraySamplesBeforeNormalization) {
    std::vector<float> x;
    prepare_rgb({0, 40, 80, 120}, 2, 2, ColorFormat::gray8, 3, x);
    for (int c = 0; c < 3; ++c) {
        EXPECT_FLOAT_EQ(x[c * 9 + 4], 60.f / 255);
        EXPECT_FLOAT_EQ(x[c * 9 + 8], 120.f / 255);
    }
}

TEST(LetterboxTest, RejectsWrongBufferAndOversizedGrid) {
    std::vector<float> x;
    EXPECT_THROW(prepare_rgb({1, 2}, 1, 1, ColorFormat::rgb8, 2, x), std::invalid_argument);
    EXPECT_THROW(prepare_rgb({}, 65536, 65536, ColorFormat::gray8, 2, x), std::invalid_argument);
}

struct Heads {
    Letterbox image{4, 4, 4, 4, 4, 0, 0, 1};
    SegmentationConfig cfg{{19, 23}, .6f, .7f, 100};
    int n;
    std::vector<float> head;
    std::vector<float> proto{1, 1, 1, 1, -1, -1, -1, -1};
    explicit Heads(int count) : n(count), head(8 * count) {}
    void anchor(int i, float p, int cls, std::array<float, 4> xywh = {2, 2, 4, 4}) {
        for (int k = 0; k < 4; ++k)
            head[k * n + i] = xywh[k];
        head[(4 + cls) * n + i] = p;
        head[6 * n + i] = 1;
    }
    auto run(bool *boundary = nullptr) { return decode_masks(head, n, proto, 2, 2, 2, image, cfg, boundary); }
};

TEST(SegDecodeTest, SameClassNmsRetainsCoincidentOtherClass) {
    Heads h(4);
    h.anchor(0, .8f, 0);
    h.anchor(1, .9f, 0);
    h.anchor(2, .75f, 1);
    h.anchor(3, .6f, 1, {0, 0, 1, 1});
    const auto result = h.run();
    ASSERT_EQ(result.size(), 2u);
    EXPECT_EQ(result[0].object_id, 19);
    EXPECT_FLOAT_EQ(result[0].score, .9f);
    EXPECT_EQ(result[1].object_id, 23);
    EXPECT_EQ(std::count(result[0].mask.begin(), result[0].mask.end(), 1), 16);
    h.cfg.max_detections = 1;
    EXPECT_EQ(h.run().size(), 1u);
}

TEST(SegDecodeTest, TieKeepsFirstAnchorAndFirstClass) {
    Heads h(2);
    h.anchor(0, .8f, 0);
    h.head[5 * h.n] = .8f;
    h.anchor(1, .8f, 0, {2, 2, 3.9f, 3.9f});
    auto result = h.run();
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(result[0].object_id, 19);
    EXPECT_FLOAT_EQ(result[0].box[0], 0.f);
}

TEST(SegDecodeTest, RemovesPrototypePaddingBeforeBilinearInterpolation) {
    Heads h(1);
    h.anchor(0, .8f, 0);
    h.image = {8, 4, 4, 4, 2, 0, 1, .5f};
    // Top and bottom prototype padding would turn every boundary pixel on.
    const std::vector<float> proto{100, 100, 100, 100, -1, -1, 1, 1, -1, -1, 1, 1, 100, 100, 100, 100};
    h.head.resize(7);
    auto r = decode_masks(h.head, 1, proto, 1, 4, 4, h.image, h.cfg);
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].box, (std::array<float, 4>{0, 0, 8, 4}));
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 8; ++x)
            EXPECT_EQ(r[0].mask[y * 8 + x], x >= 4);
}

TEST(SegDecodeTest, CombinesSignedCoefficientsAndDropsZeroLogits) {
    Heads h(1);
    h.anchor(0, .8f, 0);
    h.head[7] = 1;
    EXPECT_TRUE(h.run().empty());
    h.head[7] = -1;
    ASSERT_EQ(h.run().size(), 1u);
}

TEST(SegDecodeTest, ClipsBeforeCroppingAndRoundsHalfToEven) {
    Heads h(1);
    h.anchor(0, .8f, 0, {.75f, 2.f, 3.5f, 3.f}); // xyxy = [-1, .5, 2.5, 3.5]
    auto r = h.run();
    ASSERT_EQ(r.size(), 1u);
    EXPECT_EQ(r[0].mask, (Mask{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0}));
    h.anchor(0, .8f, 0, {-5, -5, 1, 1});
    EXPECT_TRUE(h.run().empty());
}

TEST(SegDecodeTest, EmptySceneAndInvalidContracts) {
    Heads h(1);
    EXPECT_TRUE(h.run().empty());
    h.head[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(h.run(), std::domain_error);
    h.head.pop_back();
    EXPECT_THROW(h.run(), std::invalid_argument);
}

TEST(SegDecodeTest, CrowdedImageUsesHalfOpenFloatingBoxEdges) {
    Heads h(50);
    h.cfg.nms_iou = 1.f;
    for (int i = 0; i < h.n; ++i)
        h.anchor(i, .8f, 0, {2.f, 2.f, 3.f, 3.f});
    const auto crowded = h.run();
    ASSERT_EQ(crowded.size(), 50u);
    EXPECT_EQ(std::count(crowded[0].mask.begin(), crowded[0].mask.end(), 1), 9);
    h.cfg.max_detections = 49;
    const auto smaller = h.run();
    ASSERT_EQ(smaller.size(), 49u);
    EXPECT_EQ(std::count(smaller[0].mask.begin(), smaller[0].mask.end(), 1), 16);
}

TEST(SegDecodeTest, ProposalPopulationControlsCropAtInclusiveWorkingPoint) {
    Heads h(50);
    h.cfg.nms_iou = 1.f;
    for (int i = 0; i < h.n; ++i)
        h.anchor(i, i == 0 ? .6f : .01f, 0, {2.f, 2.f, 3.f, 3.f});
    const auto result = h.run();
    ASSERT_EQ(result.size(), 1u);
    EXPECT_EQ(std::count(result[0].mask.begin(), result[0].mask.end(), 1), 9);
}

TEST(OrtSegEngineTest, InvalidBackendAndMissingReleaseSurfaceErrors) {
    EXPECT_EQ(parse_backend("cuda-fp16"), Backend::cuda_fp16);
    EXPECT_THROW(parse_backend("cuda"), std::invalid_argument);
    EXPECT_THROW(OrtSegEngine("nonexistent-vision-release.json", Backend::cpu), std::exception);
}

TEST(SegDecodeTest, ProposalFloorStaysStrictWhenWorkingPointIsLower) {
    Heads h(1);
    h.cfg.proposal_confidence = .75f;
    h.anchor(0, .7f, 0);
    EXPECT_TRUE(h.run().empty());
    h.anchor(0, .75f, 0);
    EXPECT_TRUE(h.run().empty());
    h.anchor(0, .8f, 0);
    EXPECT_EQ(h.run().size(), 1u);
}

TEST(SegDecodeTest, RejectsInvalidProbabilitiesMarginsAndOverflowingFiniteProducts) {
    Heads h(1);
    h.anchor(0, .8f, 0);
    h.head[5] = -.01f; // The losing class also belongs to the probability contract.
    EXPECT_THROW(h.run(), std::domain_error);
    h.head[5] = 0;
    h.cfg.score_radius = std::numeric_limits<float>::quiet_NaN();
    bool boundary = false;
    EXPECT_THROW(h.run(&boundary), std::invalid_argument);
    h.head[6] = std::numeric_limits<float>::max();
    h.proto[0] = 2.f;
    EXPECT_THROW(h.run(), std::domain_error);
    h.head[0] = h.head[2] = std::numeric_limits<float>::max();
    EXPECT_THROW(h.run(), std::domain_error);
}

TEST(SegDecodeTest, ReviewTriggersOnlyForObservableDecisionBoundaries) {
    Heads h(2);
    h.anchor(0, .9f, 0, {50, 50, 100, 80});
    h.anchor(1, .8f, 0, {67.5f, 50, 100, 80}); // IoU is near 0.70.
    bool review = false;
    h.run(&review);
    EXPECT_TRUE(review);
    h.anchor(1, .8f, 0, {50, 50, 100, 80});
    h.run(&review);
    EXPECT_FALSE(review);
    h.anchor(1, .6001f, 0, {250, 50, 100, 80});
    h.run(&review);
    EXPECT_TRUE(review);
    h.anchor(1, .8f, 0, {250, 50, 100, 80});
    h.run(&review);
    EXPECT_FALSE(review);
}
} // namespace
