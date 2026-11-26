#include "vision_engine/pose/registration.hpp"
#include "vision_engine/pointcloud/kd_tree.hpp"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace {
using namespace vision_engine;
using namespace vision_engine::pose;
using V = Eigen::Vector3d;
constexpr double pi = 3.14159265358979323846;
Vec3 vec(const V& v) { return {v.x(), v.y(), v.z()}; }
V eigen(Vec3 v) { return {v.x, v.y, v.z}; }
Pose rigid(V axis, double angle, V t) {
    Pose p = Pose::Identity();
    p.linear() = Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
    p.translation() = t;
    return p;
}

Cloud part() {
    Cloud cloud;
    // Three differently curved patches with analytic surface normals and asymmetric offsets.
    auto ellipsoid = [&](V center, V radii, int count) {
        for (int i = 0; i < count; ++i) {
            const double z = 1 - 2 * (i + .5) / count, r = std::sqrt(1 - z * z), angle = 2.39996323 * i;
            const V u(r * std::cos(angle), r * std::sin(angle), z);
            cloud.push_back({vec(center + radii.cwiseProduct(u)), {}, vec(u.cwiseQuotient(radii).normalized())});
        }
    };
    ellipsoid({0, 0, 0}, {.028, .016, .012}, 701);
    ellipsoid({.031, .016, .006}, {.013, .008, .018}, 337);
    ellipsoid({-.015, -.024, .019}, {.010, .018, .008}, 263);
    return cloud;
}

Cloud transform(const Cloud& model, const Pose& pose) {
    Cloud scene;
    for (const auto& p : model)
        scene.push_back({vec(pose * eigen(p.position)), {}, vec(pose.linear() * eigen(p.normal))});
    return scene;
}

TEST(Se3Exponential, QuarterTurnCouplesTranslationAndInvertsAtNegativeTwist) {
    Twist xi = Twist::Zero();
    xi[2] = pi / 2;
    xi[3] = 1;
    const auto p = se3_exp(xi);
    EXPECT_LT((p.linear() * V::UnitX() - V::UnitY()).norm(), 1e-13);
    EXPECT_LT((p.translation() - V(2 / pi, 2 / pi, 0)).norm(), 1e-13);
    EXPECT_LT(((p * se3_exp(-xi)).matrix() - Eigen::Matrix4d::Identity()).norm(), 1e-13);
    xi[2] = 1e-9;
    EXPECT_NEAR(se3_exp(xi).translation().y(), .5e-9, 1e-20);
    xi[2] = 0;
    EXPECT_DOUBLE_EQ(se3_exp(xi).translation().x(), 1);
    xi[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(se3_exp(xi), std::invalid_argument);
}

TEST(PoseGeometry, AreaWeightedSamplingUsesMetricTrianglesAndRejectsEmptyArea) {
    Mesh m{{{0,0,0}, {1,0,0}, {0,1,0}, {0,0,2}, {2,0,2}, {0,2,2}}, {{0,0,0},{0,1,2},{3,4,5}}};
    const auto samples = sample_surface(m, 500, 12);
    std::size_t large = 0;
    for (const auto& p : samples) {
        large += p.position.z > 1;
        EXPECT_NEAR(p.normal.z, 1, 1e-12);
        EXPECT_LE(p.position.x + p.position.y, p.position.z > 1 ? 2 : 1);
    }
    EXPECT_EQ(large, 400u);
    m.triangles = {{0,0,0}};
    EXPECT_THROW(sample_surface(m, 20, 0), std::invalid_argument);
}

TEST(PoseGeometry, OrientedVoxelsDropOppositeNormalsAndTreeBreaksTiesByInputIndex) {
    Cloud c{{{0,0,0}, {}, {0,0,2}}, {{.1,0,0}, {}, {0,0,-1}}, {{1,0,0}, {}, {1,1,0}}};
    auto down = oriented_voxel_centroids(c, 1.);
    ASSERT_EQ(down.size(), 1u);
    EXPECT_NEAR(length(down[0].normal), 1, 1e-14);
    KdTree tree(c);
    std::vector<KdTree::Hit> hits;
    tree.query({.05,0,0}, 1., 1, hits);
    ASSERT_EQ(hits.size(), 1u);
    EXPECT_EQ(hits[0].second, 0u);
    tree.query({0,0,0}, 0, 4, hits);
    ASSERT_EQ(hits.size(), 1u);
}

TEST(Fpfh, RigidMotionPreservesAllThreeMarginalsAndSparsePointsStayUnsupported) {
    auto m = part();
    m.push_back({{1,1,1}, {}, {0,0,1}});
    auto scene = transform(m, rigid({-.7,.4,.2}, 1.1, {.1,-.07,.5}));
    std::reverse(scene.begin(), scene.end());
    const auto a = fpfh_descriptors(m, .012, 36), b = fpfh_descriptors(scene, .012, 36);
    for (std::size_t i = 0; i < m.size(); ++i) {
        for (int group = 0; group < 3; ++group) {
            double sum = 0;
            for (int j = group * 11; j < (group + 1) * 11; ++j) {
                EXPECT_NEAR(a[i][j], b[m.size() - 1 - i][j], 1e-5);
                sum += a[i][j];
            }
            EXPECT_NEAR(sum, i + 1 == m.size() ? 0 : 1, 1e-6);
        }
    }
}

TEST(FpfhRansac, FindsFullPoseWithoutAnInitialTransformUnderPartialOcclusion) {
    const auto m = part();
    const auto truth = rigid({.4,-.7,.2}, 1.21, {.08,-.06,.65});
    auto target = transform(m, truth);
    target.erase(std::remove_if(target.begin(), target.end(), [](const Point& p) {
        return p.position.y > -.046;
    }), target.end());
    std::mt19937 rng(71);
    std::shuffle(target.begin(), target.end(), rng);
    FpfhOptions o;
    o.voxel_m = .0028;
    o.correspondence_m = .005;
    const FpfhRansacEstimator estimator(m, o);
    const IPoseEstimator& strategy = estimator;
    const auto coarse = strategy.estimate(target);
    ASSERT_EQ(coarse.status, Status::consensus);
    ASSERT_TRUE(coarse.camera_from_object);
    const auto delta = truth.inverse() * *coarse.camera_from_object;
    EXPECT_LT(delta.translation().norm(), .004);
    EXPECT_LT(Eigen::AngleAxisd(delta.linear()).angle(), .18);
    EXPECT_GT(coarse.fitness, .45);
    const auto fine = RobustIcp{}.refine(m, target, *coarse.camera_from_object);
    ASSERT_EQ(fine.status, Status::converged);
    ASSERT_TRUE(fine.camera_from_object);
    EXPECT_LT((fine.camera_from_object->translation() - truth.translation()).norm(), .0005);
    EXPECT_LT(Eigen::AngleAxisd(truth.linear().transpose() * fine.camera_from_object->linear()).angle(), .018);
}

TEST(FpfhRansac, RejectsSparseDescriptorsAndInvalidRatio) {
    Cloud m = part();
    FpfhOptions o;
    o.trials = 500;
    FpfhRansacEstimator estimator(m, o);
    EXPECT_FALSE(estimator.estimate({}).camera_from_object);
    for (auto& p : m) p.position = p.position * 100;
    EXPECT_EQ(estimator.estimate(m).status, Status::no_consensus);
    o.edge_ratio = 1.1;
    EXPECT_THROW((FpfhRansacEstimator{m,o}), std::invalid_argument);
}

TEST(FpfhRansac, EdgeCheckRejectsUniformScaleEvenWithMatchingDescriptors) {
    Cloud model;
    for (int i = 0; i < 18; ++i) {
        V p(.01 * std::cos(.73 * i), .02 * std::sin(.91 * i), .002 * i);
        V n(std::cos(1.17 * i), std::sin(.43 * i), .4);
        model.push_back({vec(p), {}, vec(n.normalized())});
    }
    Cloud target = model;
    for (auto& p : target) p.position = p.position * 2;
    FpfhOptions o;
    o.voxel_m = .0001;
    o.feature_radius_m = .3;
    o.correspondence_m = .0004;
    const auto a = fpfh_descriptors(model, .3, 32), b = fpfh_descriptors(target, .3, 32);
    ASSERT_EQ(a, b);
    EXPECT_EQ(FpfhRansacEstimator(model, o).estimate(target).status, Status::no_consensus);
}

TEST(RobustIcp, BothKernelsRecoverPerturbationWithOcclusionDepthNoiseAndClutter) {
    const auto model = part();
    const auto truth = rigid({.5,-.3,.7}, .91, {-.06,.033,.78});
    const auto initial = truth * rigid({-.3,.8,.2}, .115, {.003,-.002,.002});
    auto target = transform(model, truth);
    target.erase(std::remove_if(target.begin(), target.end(), [](const Point& p) {
        return p.position.x < -.067;
    }), target.end());
    std::mt19937 rng(433);
    std::normal_distribution<double> noise(0, .00022);
    const auto visible = target.size();
    ASSERT_LT(visible, model.size() * 4 / 5);
    for (std::size_t i = 0; i < visible; ++i) {
        target[i].position.z += noise(rng);
        if (i % 4 == 0) {
            auto outlier = target[i];
            outlier.position = outlier.position + outlier.normal * .008;
            target.push_back(outlier);
        }
    }
    for (auto kernel : {Kernel::huber, Kernel::tukey}) {
        IcpOptions o;
        o.kernel = kernel;
        const auto result = RobustIcp(o).refine(model, target, initial);
        ASSERT_EQ(result.status, Status::converged);
        ASSERT_TRUE(result.camera_from_object);
        const auto delta = truth.inverse() * *result.camera_from_object;
        EXPECT_LT(delta.translation().norm(), .0005);
        EXPECT_LT(Eigen::AngleAxisd(delta.linear()).angle(), .016);
        EXPECT_NEAR(delta.linear().determinant(), 1., 1e-12);
        EXPECT_GT(result.iterations, 0u);
        EXPECT_GT(result.fitness, .5);
        EXPECT_LT(*result.plane_rmse_mm, .55);
    }
}

TEST(RobustIcp, TukeyRejectsBiasedReturnsWhileHuberRetainsBoundedInfluence) {
    Cloud m, s;
    for (int axis = 0; axis < 3; ++axis)
        for (int i = 0; i < 7; ++i)
            for (int j = 0; j < 7; ++j) {
                V p = .04 * V::Unit(axis), n = V::Unit(axis);
                p[(axis + 1) % 3] = .005 * (i - 3);
                p[(axis + 2) % 3] = .005 * (j - 3);
                m.push_back({vec(p), {}, vec(n)});
                if ((i + j) % 5 == 0) p += .002 * n;
                s.push_back({vec(p), {}, vec(n)});
            }
    IcpOptions o;
    o.scales = {{.0001, .003, .0004, 35}};
    o.rotation_tolerance_rad = 1e-7;
    o.translation_tolerance_m = 1e-8;
    const auto huber = RobustIcp(o).refine(m,s,Pose::Identity());
    o.kernel = Kernel::tukey;
    const auto tukey = RobustIcp(o).refine(m,s,Pose::Identity());
    ASSERT_TRUE(huber.camera_from_object && tukey.camera_from_object);
    EXPECT_GT(huber.camera_from_object->translation().norm(), .00005);
    EXPECT_LT(tukey.camera_from_object->translation().norm(), 1e-12);
    EXPECT_EQ(huber.inliers, m.size());
    EXPECT_LT(tukey.inliers, huber.inliers);
    EXPECT_LT(*tukey.rmse_mm, 1e-9);
}

TEST(RobustIcp, ReportsUnobservablePlaneDisjointCloudAndUnconvergedBudget) {
    Cloud plane;
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
            plane.push_back({{.005 * i, .005 * j, .6}, {}, {0,0,-1}});
    const auto failed = RobustIcp{}.refine(plane,plane,Pose::Identity());
    EXPECT_EQ(failed.status, Status::degenerate);
    EXPECT_FALSE(failed.camera_from_object);
    const auto far = rigid({1,0,0}, 0, {1,2,3});
    const auto absent = RobustIcp{}.refine(plane,plane,far);
    EXPECT_EQ(absent.status, Status::insufficient_overlap);
    EXPECT_FALSE(absent.rmse_mm);
    EXPECT_FALSE(absent.camera_from_object);
    IcpOptions o;
    o.scales = {{.002, .012, .003, 1}};
    const auto m = part();
    const auto short_run = RobustIcp(o).refine(m, m, rigid({.2,.5,1},.12,{.002,-.002,.001}));
    EXPECT_EQ(short_run.status, Status::iteration_limit);
    EXPECT_FALSE(short_run.camera_from_object);
}

TEST(RobustIcp, FinalFitnessAndBothResidualsAgreeWithExhaustiveCorrespondences) {
    const auto model = part();
    const auto truth = rigid({.2,.7,-.4}, .78, {.12,.03,.65});
    auto target = transform(model, truth);
    for (std::size_t i = 0; i < target.size(); ++i)
        target[i].position.z += .0005 * std::sin(static_cast<double>(i));
    IcpOptions o;
    o.kernel = Kernel::tukey;
    o.scales = {{.002, .005, .001, 35}};
    const auto result = RobustIcp(o).refine(model, target, truth * rigid({.2,.3,1},.026,{.0006,0,0}));
    ASSERT_TRUE(result.camera_from_object);
    const auto& level = o.scales.front();
    const auto m = oriented_voxel_centroids(model, level.voxel_m), s = oriented_voxel_centroids(target, level.voxel_m);
    const auto placed = transform(m, *result.camera_from_object);
    std::size_t count = 0;
    double squared = 0, plane_squared = 0;
    for (const auto& p : placed) {
        auto distance = [&](const Point& q) { const auto d = p.position - q.position; return dot(d,d); };
        auto it = std::min_element(s.begin(), s.end(), [&](const Point& a, const Point& b) {
            return distance(a) < distance(b);
        });
        const double r = dot(it->normal, p.position - it->position), d2 = distance(*it);
        if (d2 <= level.correspondence_m * level.correspondence_m && dot(it->normal, p.normal) >= o.normal_cosine &&
            std::abs(r) < level.kernel_m) {
            ++count;
            squared += d2;
            plane_squared += r * r;
        }
    }
    EXPECT_EQ(result.inliers, count);
    EXPECT_EQ(result.model_points, m.size());
    EXPECT_NEAR(result.fitness, static_cast<double>(count) / static_cast<double>(m.size()), 1e-12);
    EXPECT_NEAR(*result.rmse_mm, 1000 * std::sqrt(squared / static_cast<double>(count)), 1e-10);
    EXPECT_NEAR(*result.plane_rmse_mm, 1000 * std::sqrt(plane_squared / static_cast<double>(count)), 1e-10);
}

TEST(RobustIcp, RejectsReflectionsInvalidSchedulesAndNonfiniteSamples) {
    auto p = Pose::Identity();
    p.linear()(0,0) = -1;
    EXPECT_THROW(RobustIcp{}.refine({}, {}, p), std::invalid_argument);
    IcpOptions o;
    std::reverse(o.scales.begin(), o.scales.end());
    EXPECT_THROW((RobustIcp{o}), std::invalid_argument);
    Cloud bad{{{0,0,1},{},{0,0,0}}};
    EXPECT_THROW(RobustIcp{}.refine(bad,bad,Pose::Identity()), std::invalid_argument);
    bad[0].position.z = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((KdTree{bad}), std::invalid_argument);
}

TEST(PoseMetrics, UsesCatalogSymmetryForOffsetAxisHalfTurnAndStrictDiameterThreshold) {
    Mesh ring{{{.03,.01,0},{.01,.03,0},{-.01,.01,0},{.01,-.01,0}}, {}};
    const Pose rotated = rigid({0,0,1}, pi, {.02,.02,0});
    ObjectModel o;
    o.diameter_m = .04;
    auto e = evaluate_pose(o, ring, rotated, Pose::Identity());
    EXPECT_EQ(e.metric, DistanceMetric::add);
    EXPECT_NEAR(e.distance_mm, 40, 1e-11);
    EXPECT_FALSE(e.below_tenth_diameter);
    for (auto symmetry : {Symmetry::discrete, Symmetry::continuous}) {
        o.symmetry = symmetry;
        e = evaluate_pose(o, ring, rotated, Pose::Identity());
        EXPECT_EQ(e.metric, DistanceMetric::adds);
        EXPECT_LT(e.distance_mm, 1e-10);
        EXPECT_NEAR(e.rotation_deg, 180, 1e-10);
        EXPECT_TRUE(e.below_tenth_diameter);
    }
    o.symmetry = Symmetry::asymmetric;
    o.diameter_m = 1.25;
    Mesh origin{{{0,0,0}}, {}};
    e = evaluate_pose(o, origin, rigid({1,0,0}, 0, {.125,0,0}), Pose::Identity());
    EXPECT_DOUBLE_EQ(e.distance_mm, 125);
    EXPECT_FALSE(e.below_tenth_diameter);
    EXPECT_THROW(evaluate_pose(o, {}, rotated, Pose::Identity()), std::invalid_argument);
}

TEST(PoseMetrics, AddSQueriesTruthAgainstEstimateWithEuclideanUnsquaredDistances) {
    Mesh m{{{0,0,0},{.02,0,0},{.021,.005,0},{.04,.008,.05}}, {}};
    ObjectModel o;
    o.symmetry = Symmetry::discrete;
    o.diameter_m = .08;
    const auto pose = rigid({.2,.7,.1}, .8, {.015,-.004,.008});
    double forward = 0, reverse = 0;
    for (const auto p : m.vertices_m) {
        double a = 1, b = 1;
        for (const auto q : m.vertices_m) {
            a = std::min(a, (eigen(p) - pose * eigen(q)).norm());
            b = std::min(b, (pose * eigen(p) - eigen(q)).norm());
        }
        forward += a;
        reverse += b;
    }
    ASSERT_GT(std::abs(forward - reverse), .001);
    EXPECT_NEAR(evaluate_pose(o,m,pose,Pose::Identity()).distance_mm, 250 * forward, 1e-11);
}

TEST(PoseMetrics, AngularErrorRemovesTextRoundoffAndADDUsesOriginalCoordinates) {
    const auto truth = rigid({-.35,.6,.8}, 2.87, {.03,-.04,.6});
    auto rounded = truth;
    Eigen::Matrix3d stretch = Eigen::Matrix3d::Identity();
    stretch(0,1) = stretch(1,0) = 4e-7;
    stretch(2,2) += 1.5e-7;
    rounded.linear() = truth.linear() * stretch;
    ObjectModel o;
    o.diameter_m = .2;
    Mesh m{{{.035,.018,.02}}, {}};
    const auto e = evaluate_pose(o, m, truth, rounded);
    EXPECT_LT(e.rotation_deg, 1e-9);
    EXPECT_NEAR(e.distance_mm, 1000 * ((stretch - Eigen::Matrix3d::Identity()) * eigen(m.vertices_m[0])).norm(), 1e-11);
    EXPECT_GT(e.distance_mm, 1e-6);
}

TEST(PointPairFeature, OrderedAnglesAreRigidInvariantAndMeasuredInRadians) {
    const Cloud pair{{{.1,.2,-.3},{},{0,0,3}}, {{.13,.24,-.3},{},{0,2,0}}};
    const auto moved = transform(pair, rigid({.5,-.9,.3}, 2.8, {-.4,.25,.7}));
    const auto f = point_pair_feature(pair[0], pair[1]);
    const auto g = point_pair_feature(moved[0], moved[1]);
    ASSERT_TRUE(f && g);
    const std::array<double,4> exact{.05, pi/2, std::acos(.8), pi/2};
    for (unsigned i = 0; i < 4; ++i) {
        EXPECT_NEAR((*f)[i], exact[i], 1e-12);
        EXPECT_NEAR((*g)[i], exact[i], 1e-12);
    }
    const auto reversed = point_pair_feature(pair[1], pair[0]);
    EXPECT_NEAR((*reversed)[1], pi - (*f)[2], 1e-12);
    EXPECT_FALSE(point_pair_feature(pair[0], pair[0]));
    EXPECT_THROW(point_pair_feature(Point{}, pair[0]), std::invalid_argument);
}

TEST(PpfVoting, WrapsRollAndRecoversPartialSE3WithDeterministicWorkers) {
    const auto m = part();
    const auto truth = rigid({.95,-.05,.18}, pi-.042, {-.053,.021,.683});
    auto s = transform(m, truth);
    s.erase(std::remove_if(s.begin(), s.end(), [](const Point& p){return p.position.y < .012;}), s.end());
    std::shuffle(s.begin(), s.end(), std::mt19937(37));
    PpfOptions o;
    o.workers = 1;
    const PpfEstimator serial(m,o);
    EXPECT_GT(serial.indexed_pairs(), 1000u);
    EXPECT_LE(serial.indexed_pairs(), o.model_budget * (o.model_budget-1));
    const auto ranked = serial.candidates(s);
    ASSERT_FALSE(ranked.empty());
    EXPECT_GE(ranked[0].references, 2u);
    EXPECT_GT(ranked[0].scene_coverage, .75);
    for (std::size_t i=1; i<ranked.size(); ++i) EXPECT_GE(ranked[i-1].score, ranked[i].score);
    o.workers = 2;
    const PpfEstimator parallel(m,o);
    const IPoseEstimator& strategy = parallel;
    const auto estimate = strategy.estimate(s);
    ASSERT_TRUE(estimate.camera_from_object);
    EXPECT_TRUE((estimate.camera_from_object->matrix().array() ==
                 ranked[0].registration.camera_from_object->matrix().array()).all());
    const auto diff = truth.inverse() * *estimate.camera_from_object;
    EXPECT_LT(diff.translation().norm(), .004);
    EXPECT_LT(Eigen::AngleAxisd(diff.linear()).angle(), .15);
    const auto fine = RobustIcp{}.refine(m,s,*estimate.camera_from_object);
    ASSERT_TRUE(fine.camera_from_object);
    EXPECT_LT((fine.camera_from_object->translation()-truth.translation()).norm(), .0005);
}

TEST(PpfClustering, RetainsDistinctPlacementsOfTheSameAsymmetricObject) {
    const auto model = part();
    const auto a = rigid({.2,.6,-.4}, .71, {.012,.018,.71});
    const auto b = rigid({-.6,.31,.54}, 2.4, {.14,.023,.71});
    auto scene = transform(model,a), other = transform(model,b);
    scene.insert(scene.end(), other.begin(), other.end());
    PpfOptions o;
    o.scene_budget = 1000;
    const auto ranked = PpfEstimator(model,o).candidates(scene);
    for (const auto& truth : {a,b}) {
        EXPECT_TRUE(std::any_of(ranked.begin(), ranked.end(), [&](const auto& c){
            const auto d = truth.inverse() * *c.registration.camera_from_object;
            return d.translation().norm()<.005 && Eigen::AngleAxisd(d.linear()).angle()<.2;
        }));
    }
}

TEST(PpfVoting, RejectsDegeneratePairsInvalidNormalsAndExcessiveWork) {
    Cloud line;
    for (int i=0; i<50; ++i) line.push_back({{.005*i,0,0},{},{1,0,0}});
    const PpfEstimator degenerate(line);
    EXPECT_EQ(degenerate.indexed_pairs(), 0u);
    EXPECT_EQ(degenerate.estimate(line).status, Status::degenerate);
    EXPECT_EQ(degenerate.estimate({}).status, Status::insufficient_overlap);
    auto o = PpfOptions{};
    o.model_budget = 50000;
    EXPECT_THROW((PpfEstimator{line,o}), std::invalid_argument);
    line[0].normal.z = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(degenerate.estimate(line), std::invalid_argument);
}

TEST(PpfClustering, SeparatesHalfTurnModesAtTheSameTranslation) {
    auto model = part();
    for (auto& p : model) p.position.x += .06;
    const auto symmetry = rigid({0,0,1},pi,{0,0,0});
    const auto twin = transform(model,symmetry);
    model.insert(model.end(),twin.begin(),twin.end());
    const auto truth = rigid({-.6,.1,.7},1.14,{.02,-.03,.74});
    PpfOptions o;
    o.model_budget = 800;
    o.scene_budget = 800;
    const PpfEstimator estimator(model,o);
    const auto ranked = estimator.candidates(transform(model,truth));
    for (const auto& target : {truth, truth*symmetry}) {
        EXPECT_TRUE(std::any_of(ranked.begin(),ranked.end(),[&](const auto& c) {
            const auto d = target.inverse()* *c.registration.camera_from_object;
            return d.translation().norm()<.005 && Eigen::AngleAxisd(d.linear()).angle()<.2;
        }));
    }
    for (auto& p : model) p.position = p.position*1000;
    const auto rejected = estimator.estimate(model);
    EXPECT_EQ(rejected.status,Status::no_consensus);
    EXPECT_EQ(rejected.iterations,o.references);
}

TEST(PointToPointIcp, RecoversKnownPerturbationAndRejectsUnobservableLine) {
    const auto m = part();
    const auto truth = rigid({.3,.4,-.8}, .84, {-.03,.008,.68});
    const auto result = PointToPointIcp{}.refine(m,transform(m,truth),truth*rigid({1,.3,-.4},.10,{.002,-.001,.003}));
    ASSERT_TRUE(result.camera_from_object);
    EXPECT_LT((truth.translation()-result.camera_from_object->translation()).norm(), .00015);
    EXPECT_LT(Eigen::AngleAxisd(truth.linear().transpose()*result.camera_from_object->linear()).angle(), .005);
    Cloud line;
    for (int i=0; i<50; ++i) line.push_back({{.005*i,0,0},{},{0,1,0}});
    EXPECT_EQ(PointToPointIcp{}.refine(line,line,Pose::Identity()).status, Status::degenerate);
    EXPECT_EQ(PointToPointIcp{}.refine(m,{},truth).status, Status::insufficient_overlap);
}
} // namespace
