#include "vision_engine/grasp/guidance.hpp"
#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

namespace {
namespace ve = vision_engine;
namespace g = ve::grasp;
using V = g::V;
using P = g::Pose;
ve::Point pt(const V& v) { return {{v.x(), v.y(), v.z()}, {}, {}}; }
P transform(V t, V axis, double angle) {
    P p = P::Identity();
    p.linear() = Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
    p.translation() = t;
    return p;
}
TEST(GripperObb, IncludesClosedFacesFingerTipsAndPalmWithoutFillingOpening) {
    g::Tool tool;
    tool.guard_m = 0;
    const auto p = transform({.2, -.1, .6}, {1, 2, -3}, .83);
    ve::Cloud cloud{pt(p * V{-.025, 0, .005}), pt(p * V{.025, 0, .005}), pt(p * V{0, 0, -.055}),
                    pt(p * V{.024999, 0, 0}),  pt(p * V{0, 0, 0}),       pt(p * V{.033, 0, 0})};
    const auto check = g::CollisionScene(cloud).check(p, .050, tool);
    EXPECT_EQ(check.hits, 3u);
    EXPECT_NEAR(check.clearance_m, 0., 1e-12);
}
TEST(GripperObb, ExactSweepIncludesMidpathAndCountsTouchingBodiesOnce) {
    g::Tool t;
    t.guard_m = 0;
    const ve::Cloud obstacles{pt({0, 0, -.100}), pt({.027, 0, -.056})};
    const g::CollisionScene scene(obstacles);
    EXPECT_EQ(scene.check(P::Identity(), .05, t).hits, 2u);
    t.approach_m = 0;
    EXPECT_EQ(scene.check(P::Identity(), .05, t).hits, 1u);
}
TEST(GripperObb, EuclideanCornerDistanceAndInclusiveGuard) {
    g::Tool t;
    const ve::Cloud obstacles{pt({.0316, .0068, .002})};
    const g::CollisionScene scene(obstacles);
    const auto c = scene.check(P::Identity(), .05, t);
    EXPECT_EQ(c.hits, 1u);
    EXPECT_NEAR(c.clearance_m, .001, 1e-12);
    t.guard_m = .00099;
    EXPECT_EQ(scene.check(P::Identity(), .05, t).hits, 0u);
}
TEST(GraspSampling, IntersectsTwoOpposedCadFacesAndRespectsStroke) {
    ve::Mesh mesh;
    for (double x : {-.025, .025})
        for (const auto& yz :
             std::array<std::array<double, 2>, 4>{{{-.02, -.02}, {.02, -.02}, {.02, .02}, {-.02, .02}}})
            mesh.vertices_m.push_back({x, yz[0], yz[1]});
    mesh.triangles = {{0, 2, 1}, {0, 3, 2}, {4, 5, 6}, {4, 6, 7}};
    ve::ObjectModel obj{};
    obj.bounds_min_m = {-.025, -.02, -.02};
    obj.bounds_size_m = {.05, .04, .04};
    g::Tool t;
    const auto seeds = g::antipodal_seeds(obj, mesh, t);
    ASSERT_EQ(seeds.size(), 4u);
    for (const auto& seed : seeds) {
        EXPECT_DOUBLE_EQ(seed.opening_m, .05 + t.opening_extra_m);
        EXPECT_NO_THROW(ve::validate_rigid_transform(seed.object_from_tcp));
    }
    t.max_opening_m = .049;
    EXPECT_TRUE(g::antipodal_seeds(obj, mesh, t).empty());
}
TEST(GraspSymmetry, ComposesOnObjectSideAndRotatesAroundOffsetAxis) {
    ve::ObjectModel obj{};
    const g::Seed seed{transform({.09, 0, 0}, V::UnitY(), .3), .06};
    EXPECT_EQ(g::expand_symmetry(obj, {seed}, 4).size(), 1u);
    obj.symmetry = ve::Symmetry::continuous;
    obj.axis = {0, 0, 1};
    obj.offset_m = {.02, 0, 0};
    const auto expanded = g::expand_symmetry(obj, {seed}, 4);
    ASSERT_EQ(expanded.size(), 4u);
    EXPECT_LT((expanded[1].object_from_tcp.translation() - V{.02, .07, 0}).norm(), 1e-12);
    obj.symmetry = ve::Symmetry::discrete;
    obj.discrete_transforms = {{-1, 0, 0, .04, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}};
    obj.discrete_transforms.push_back(obj.discrete_transforms[0]);
    const auto discrete = g::expand_symmetry(obj, {seed}, 4);
    ASSERT_EQ(discrete.size(), 2u);
    EXPECT_LT((expanded[2].object_from_tcp.matrix() - discrete[1].object_from_tcp.matrix()).norm(), 1e-12);
}
TEST(GraspDecision, MapsBaseAndUsesAllFactorsWithCollisionAsAHardGate) {
    g::Tool t;
    const auto base = transform({.12, -.25, .3}, V::UnitY(), 1.1);
    const g::Seed seed{transform({.03, .01, 0}, V::UnitX(), -.25), .05};
    const auto object = transform({.05, .02, .55}, V::UnitZ(), .45);
    const auto blocked = transform({-.12, -.1, .48}, V::UnitX(), 2.1);
    ve::Cloud cloud{pt(blocked * seed.object_from_tcp * V{.027, 0, 0})};
    const auto decision = g::rank({{20, 0, blocked, 1., {seed}}, {19, 1, object, .4, {seed}}},
                                  g::CollisionScene(cloud), base, t);
    ASSERT_NE(decision.best(), nullptr);
    const auto& best = *decision.best();
    EXPECT_EQ(best.object_id, 19);
    EXPECT_LT((best.base_from_tcp.matrix() - (base * object * seed.object_from_tcp).matrix()).norm(), 1e-12);
    EXPECT_DOUBLE_EQ(best.factors[0], .4);
    EXPECT_DOUBLE_EQ(best.factors[2], 1.);
    EXPECT_NEAR(best.score, .35 * .4 + .15 * best.factors[1] + .30 + .20 * best.factors[3], 1e-12);
    EXPECT_EQ(decision.ranked.back().interference.hits, 1u);
}
TEST(GraspProtocol, BothFormatsReconstructSE3AtEitherGimbalPoleAndGeneralRotation) {
    for (double pitch : {-std::acos(-1.) / 2, .321, std::acos(-1.) / 2}) {
        P p = P::Identity();
        p.linear() = (Eigen::AngleAxisd(.81, V::UnitZ()) * Eigen::AngleAxisd(pitch, V::UnitY()) *
                      Eigen::AngleAxisd(-.62, V::UnitX()))
                         .toRotationMatrix();
        p.translation() = V{.123, -.234, .345};
        g::Decision d{{{22, 1, 0, p, .064, {0, .008}, {}, .72}}};
        const auto wire = g::packet(d, g::Format::ascii);
        EXPECT_EQ(wire.substr(wire.size() - 2), "\r\n");
        const auto a = YAML::Load(wire), j = YAML::Load(g::packet(d, g::Format::json));
        ASSERT_EQ(a.size(), 10u);
        EXPECT_EQ(j["ObjectID"].as<int>(), 22);
        EXPECT_DOUBLE_EQ(a[2].as<double>(), 123.);
        EXPECT_DOUBLE_EQ(j["GripperWidth_mm"].as<double>(), 64.);
        const double k = std::acos(-1.) / 180.;
        const Eigen::Matrix3d r = (Eigen::AngleAxisd(k * a[7].as<double>(), V::UnitZ()) *
                                   Eigen::AngleAxisd(k * a[6].as<double>(), V::UnitY()) *
                                   Eigen::AngleAxisd(k * a[5].as<double>(), V::UnitX()))
                                      .toRotationMatrix();
        EXPECT_LT((p.linear() - r).norm(), 3e-8);
    }
}
TEST(GraspProtocol, EmptyAllBlockedAndInvalidGeometryCannotIssuePositivePacket) {
    const ve::Cloud empty, occupied{pt({.027, 0, 0})};
    const g::Target target{22, 0, P::Identity(), .8, {{P::Identity(), .05}}};
    for (const auto* points : {&empty, &occupied}) {
        const auto d = g::rank({target}, g::CollisionScene(*points), P::Identity(), {});
        EXPECT_EQ(d.best(), nullptr);
        EXPECT_EQ(YAML::Load(g::packet(d, g::Format::json))["Status"].as<int>(), 0);
        EXPECT_EQ(YAML::Load(g::packet(d, g::Format::ascii))[1].as<int>(), 0);
    }
    EXPECT_THROW(g::tool_boxes({}, .5, true), std::invalid_argument);
    EXPECT_THROW(g::send_tcp("127.0.0.1", 0, "{}\r\n"), std::invalid_argument);
    auto invalid = target;
    invalid.registration_confidence = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(g::rank({invalid}, g::CollisionScene(occupied), P::Identity(), {}), std::invalid_argument);
}
} // namespace
