#include "vision_engine/viz/diagnostics.hpp"
#include <gtest/gtest.h>

namespace {
namespace ve = vision_engine;
TEST(ResidualHeatmap, UsesEuclideanMillimetresAcrossANonidentityPose) {
    ve::Mesh mesh;
    ve::Cloud cad{{{0, 0, 0}, {}, {}}, {{.01, 0, 0}, {}, {}}};
    Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
    transform.linear() = Eigen::AngleAxisd(std::acos(-1.) / 2, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    transform.translation() = Eigen::Vector3d(.1, .2, .3);
    ve::Cloud scene{{{.1, .21, .3}, {}, {}}, {{.103, .21, .304}, {}, {}}};
    const auto distances = ve::viz::residuals_mm({0, mesh, cad, scene, transform});
    ASSERT_EQ(distances.size(), 2u);
    EXPECT_NEAR(distances[0], 0., 1e-12);
    EXPECT_NEAR(distances[1], 5., 1e-10);
    EXPECT_THROW(ve::viz::residuals_mm({0, mesh, {}, scene, transform}), std::invalid_argument);
}
TEST(ResidualHeatmap, BlueGreenRedScaleSaturatesAtThreeMillimetres) {
    EXPECT_EQ(ve::viz::heat_color(0), (ve::Color{35, 76, 210}));
    EXPECT_EQ(ve::viz::heat_color(1), (ve::Color{28, 196, 124}));
    EXPECT_EQ(ve::viz::heat_color(3), ve::viz::heat_color(90));
    EXPECT_EQ(ve::viz::heat_color(2), (ve::Color{138, 126, 87}));
    EXPECT_THROW(ve::viz::heat_color(-1), std::invalid_argument);
}
} // namespace
