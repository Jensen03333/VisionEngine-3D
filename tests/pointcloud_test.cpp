#include "vision_engine/pointcloud/pipeline.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace {
using namespace vision_engine;

DepthOptions depth_config(int bilateral = 0) {
    return {0.1, 2.0, 0.035, 1.25, 0.01, 3, bilateral};
}

Point point(double x, double y, double z, Color rgb = {}) {
    return {{x, y, z}, rgb, {}};
}

TEST(DepthCleaning, RejectsInvalidSamplesAndNeverFillsHoles) {
    const std::vector<float> z{0,     -1,   std::numeric_limits<float>::quiet_NaN(),
                               0.05f, 2.1f, std::numeric_limits<float>::infinity(),
                               1,     1,    1};
    auto r = clean_depth(z, 3, 3, depth_config(1));
    EXPECT_EQ(r.invalid, 6u);
    for (int i = 0; i < 6; ++i)
        EXPECT_EQ(r.meters[i], 0);
    EXPECT_FLOAT_EQ(r.meters.back(), 1);
}

TEST(DepthCleaning, RemovesMixedFlyingReturnButPreservesGenuineStep) {
    std::vector<float> z(35, 0.8f);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 3; ++x)
            z[y * 7 + x] = 0.5f;
    z[2 * 7 + 3] = 0.65f;
    const auto r = clean_depth(z, 7, 5, depth_config(1));
    EXPECT_EQ(r.flying, 1u);
    EXPECT_EQ(r.meters[17], 0);
    EXPECT_EQ(r.rejected_flying[17], 255);
    EXPECT_FLOAT_EQ(r.meters[16], 0.5f);
    EXPECT_FLOAT_EQ(r.meters[18], 0.8f);
}

TEST(DepthCleaning, RetainsThinRidgeAndRejectsIsolatedOneSidedSpike) {
    std::vector<float> z(49, 0.8f);
    for (int x = 2; x <= 4; ++x)
        z[3 * 7 + x] = 0.5f;
    z[1 * 7 + 1] = 0.5f;
    const auto result = clean_depth(z, 7, 7, depth_config());
    EXPECT_FLOAT_EQ(result.meters[3 * 7 + 2], 0.5f);
    EXPECT_FLOAT_EQ(result.meters[3 * 7 + 3], 0.5f);
    EXPECT_FLOAT_EQ(result.meters[3 * 7 + 4], 0.5f);
    EXPECT_EQ(result.flying, 1u);
    EXPECT_EQ(result.rejected_flying[1 * 7 + 1], 255);
}

TEST(DepthCleaning, BilateralAttenuatesSmallNoiseAndRetainsDepthDiscontinuity) {
    std::vector<float> z(25, 0.5f);
    z[12] = 0.505f;
    for (int y = 0; y < 5; ++y)
        z[y * 5 + 4] = 1.0f;
    auto r = clean_depth(z, 5, 5, depth_config(2));
    EXPECT_GT(r.meters[12], 0.5f);
    EXPECT_LT(r.meters[12], 0.505f);
    EXPECT_FLOAT_EQ(r.meters[14], 1.0f);
}

TEST(Projection, InvertsSkewAndPreservesOpticalAxesRgbAndMask) {
    FrameMetadata m{9, {}, {3, 2, 2, 4, 0.5, 0.0, 0.4}, ColorFormat::rgb8, 0.001};
    FrameContext::ColorBuffer rgb(18, 0);
    rgb[15] = 23;
    rgb[16] = 45;
    rgb[17] = 67;
    FrameContext frame(m, std::move(rgb), {0, 0, 0, 0, 0, 2000});
    Mask mask{0, 0, 0, 0, 0, 255};
    auto c = backproject(frame, metric_depth(frame), &mask);
    ASSERT_EQ(c.size(), 1u);
    EXPECT_NEAR(c[0].position.x, 1.4, 1e-12);
    EXPECT_DOUBLE_EQ(c[0].position.y, 0.5);
    EXPECT_DOUBLE_EQ(c[0].position.z, 2);
    EXPECT_EQ(c[0].rgb, (Color{23, 45, 67}));
    EXPECT_THROW((void)backproject(frame, {1}, &mask), std::invalid_argument);
}

TEST(Projection, ErodesMaskWithZeroExteriorAndKeepsGrayIntensity) {
    Mask m(25, 255);
    m[6] = 0;
    auto e = erode_mask(m, 5, 5, 1);
    EXPECT_EQ(e[0], 0);
    EXPECT_EQ(e[12], 0);
    EXPECT_EQ(e[18], 255);
    FrameMetadata meta{0, {}, {1, 1, 1, 1, 0, 0}, ColorFormat::gray8, 0.0001};
    FrameContext frame(meta, {87}, {10000});
    auto cloud = backproject(frame, metric_depth(frame));
    ASSERT_EQ(cloud.size(), 1u);
    EXPECT_EQ(cloud[0].rgb, (Color{87, 87, 87}));
}

TEST(Voxel, UsesSignedFloorCentroidColorAndStableOrder) {
    Cloud c{point(-0.01, 0, 1, {10, 80, 1}), point(0.01, 0, 1, {2, 3, 4}), point(-0.03, 0, 1, {30, 40, 3})};
    const auto v = voxel_centroids(c, 0.1);
    ASSERT_EQ(v.size(), 2u);
    EXPECT_NEAR(v[0].position.x, -0.02, 1e-12);
    EXPECT_EQ(v[0].rgb, (Color{20, 60, 2}));
    EXPECT_EQ(pass_through(c, {{0.01, 0, 0}, {0.01, 0, 1}}).size(), 1u);
    EXPECT_THROW((void)voxel_centroids(c, 0), std::invalid_argument);
}

TEST(Plane, SeparatesSupportFromObjectsAndRejectsWrongOrientation) {
    Cloud c;
    for (int i = -6; i <= 6; ++i)
        for (int j = -6; j <= 6; ++j)
            c.push_back(point(i * .01, j * .01, 0.6));
    for (int i = 0; i < 14; ++i)
        c.push_back(point(.03, .02, i * .003 + .3));
    PlaneOptions o{0.0005, .5, 10, 70, 120, 11, {0, 0, -1}};
    const auto p = fit_support_plane(c, o);
    EXPECT_EQ(p.inliers, 169u);
    EXPECT_LT(p.rms_m, 1e-12);
    EXPECT_NEAR(p.normal.z, -1, 1e-10);
    EXPECT_EQ(without_plane(c, p, o.threshold_m).size(), 14u);
    o.prior_normal = {1, 0, 0};
    const auto absent = fit_support_plane(c, o);
    EXPECT_EQ(absent.inliers, 0u);
    EXPECT_EQ(without_plane(c, absent, o.threshold_m).size(), c.size());
}

TEST(Plane, RetainsBothSurfacesWhenNeitherMeetsMinimumFraction) {
    Cloud surfaces;
    for (double z : {0.5, 0.7}) {
        for (int i = 0; i < 9; ++i)
            for (int j = 0; j < 9; ++j)
                surfaces.push_back(point(i * 0.01, j * 0.01, z));
    }
    const PlaneOptions options{0.001, 0.60, 0.5, 30, 220, 1729, {0, 0, -1}};
    const auto plane = fit_support_plane(surfaces, options);
    EXPECT_EQ(plane.inliers, 0u);
    EXPECT_EQ(without_plane(surfaces, plane, options.threshold_m).size(), surfaces.size());
}

TEST(Neighborhood, MatchesBruteForceAcrossDuplicatesAndExactRadius) {
    Cloud c{point(0, 0, 0), point(1, 0, 0), point(0, 0, 0), point(4, 0, 0)};
    EXPECT_EQ(radius_filter(c, 1, 2).size(), 3u);
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> u(-1, 1);
    for (int i = 0; i < 125; ++i)
        c.push_back(point(u(rng), u(rng), u(rng)));
    Cloud reference;
    for (std::size_t i = 0; i < c.size(); ++i) {
        std::size_t n = 0;
        for (std::size_t j = 0; j < c.size(); ++j)
            if (i != j && length(c[i].position - c[j].position) <= .4)
                ++n;
        if (n >= 4)
            reference.push_back(c[i]);
    }
    const auto result = radius_filter(c, .4, 4);
    ASSERT_EQ(result.size(), reference.size());
    for (std::size_t i = 0; i < result.size(); ++i)
        EXPECT_DOUBLE_EQ(result[i].position.x, reference[i].position.x);
}

TEST(Normals, RecoversTiltedSurfaceAndOrientsToViewpoint) {
    Cloud c;
    for (int i = -5; i <= 5; ++i)
        for (int j = -5; j <= 5; ++j)
            c.push_back(point(i * .01, j * .01, .6 + i * .002 - j * .003));
    const auto n = oriented_normals(c, 16, .05);
    ASSERT_EQ(n.size(), c.size());
    const Vec3 expect = Vec3{.2, -.3, -1} * (1 / std::sqrt(1.13));
    for (const auto& p : n) {
        EXPECT_NEAR(dot(p.normal, expect), 1, 1e-8);
        EXPECT_LE(dot(p.normal, p.position), 1e-12);
    }
    Cloud line{point(0, 0, 1), point(.01, 0, 1), point(.02, 0, 1)};
    EXPECT_TRUE(oriented_normals(line, 3, .03).empty());
}

TEST(Pipeline, PreservesAnInstanceWithPlanarGeometry) {
    FrameMetadata m{0, {}, {11, 11, 100, 100, 5, 5}, ColorFormat::gray8, .001};
    FrameContext f(m, FrameContext::ColorBuffer(121, 80), FrameContext::DepthBuffer(121, 500));
    CloudOptions o{{{-1, -1, .1}, {1, 1, 1}},
                   .001,
                   .011,
                   .02,
                   2,
                   8,
                   1,
                   depth_config(),
                   {.001, .3, 20, 30, 70, 719, {0, 0, -1}}};
    auto scene = process_scene(f, o);
    EXPECT_EQ(scene.support.inliers, 121u);
    EXPECT_TRUE(scene.clean.empty());
    auto instance = process_instance(f, scene.depth, Mask(121, 255), o);
    EXPECT_EQ(instance.eroded_pixels, 81u);
    EXPECT_EQ(instance.cloud.size(), 81u);
}
} // namespace
