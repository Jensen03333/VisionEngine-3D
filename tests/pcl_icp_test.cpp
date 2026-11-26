#include "pcl_icp.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
namespace ve = vision_engine;
namespace vp = ve::pose;
TEST(OfficialPclIcp, RecoversRigidMotionFromNonidentitySeedAndMeasuresFinalSupport) {
    ve::Cloud model, scene;
    auto truth = vp::Pose::Identity();
    truth.linear() = Eigen::AngleAxisd(.77, Eigen::Vector3d(.3,.6,-.7).normalized()).toRotationMatrix();
    truth.translation() = Eigen::Vector3d(.018,-.03,.73);
    for (int i=0; i<40; ++i) {
        const Eigen::Vector3d p(.019*std::cos(.27*i), .026*std::sin(.31*i), .0014*i);
        const Eigen::Vector3d q = truth*p, n = truth.linear()*Eigen::Vector3d::UnitX();
        model.push_back({{p.x(),p.y(),p.z()},{},{1,0,0}});
        scene.push_back({{q.x(),q.y(),q.z()},{},{n.x(),n.y(),n.z()}});
    }
    vp::IcpOptions options;
    options.scales = {{.0001,.006,.001,40}};
    auto initial = truth;
    initial.translate(Eigen::Vector3d(.0007,-.0008,.0014));
    const auto result = benchmark_pcl::refine(model,scene,initial,options);
    ASSERT_EQ(result.status,vp::Status::converged);
    ASSERT_TRUE(result.camera_from_object);
    EXPECT_GT(result.iterations,0u);
    EXPECT_EQ(result.inliers,model.size());
    EXPECT_LT(*result.rmse_mm,.001);
    EXPECT_LT((truth.inverse()* *result.camera_from_object).translation().norm(), 1e-6);
    EXPECT_LT(Eigen::AngleAxisd(truth.linear().transpose()*result.camera_from_object->linear()).angle(), 1e-5);
    const auto absent = benchmark_pcl::refine(model,scene,vp::Pose::Identity(),options);
    EXPECT_EQ(absent.status,vp::Status::insufficient_overlap);
    EXPECT_FALSE(absent.camera_from_object);
    options.scales.front().max_iterations = 1;
    std::optional<vp::Pose> native;
    const auto capped = benchmark_pcl::refine(model,scene,initial,options,&native);
    EXPECT_EQ(capped.status,vp::Status::iteration_limit);
    EXPECT_FALSE(capped.camera_from_object);
    ASSERT_TRUE(native);
    EXPECT_EQ(capped.iterations,1u);
    EXPECT_LT((truth.inverse()* *native).translation().norm(), (truth.inverse()*initial).translation().norm());
    double squared = 0;
    for (const auto& p : model) {
        const Eigen::Vector3d x = *native * Eigen::Vector3d(p.position.x,p.position.y,p.position.z);
        double nearest = std::numeric_limits<double>::infinity();
        for (const auto& q : scene)
            nearest = std::min(nearest,(x-Eigen::Vector3d(q.position.x,q.position.y,q.position.z)).squaredNorm());
        squared += nearest;
    }
    ASSERT_EQ(capped.inliers,model.size());
    EXPECT_NEAR(*capped.rmse_mm,1000*std::sqrt(squared/static_cast<double>(model.size())),1e-8);
}
} // namespace

