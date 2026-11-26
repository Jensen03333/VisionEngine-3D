#include "vision_engine/calib/calibration.hpp"
#include <gtest/gtest.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <random>
#include <limits>

namespace {
using namespace vision_engine::calib;
using V = Eigen::Vector3d;
constexpr double pi = 3.14159265358979323846;

Pose make_pose(V axis, double radians, V translation) {
    Pose p = Pose::Identity();
    p.linear() = Eigen::AngleAxisd(radians, axis.normalized()).toRotationMatrix();
    p.translation() = translation;
    return p;
}

std::vector<Observation> samples(Mount m, const Pose& x, bool narrow_axis = false) {
    std::vector<Observation> obs;
    const Pose anchor = make_pose({-1, 2, 1}, 0.41, {0.26, -0.22, 0.64});
    for (int i = 0; i < 18; ++i) {
        const V axis = narrow_axis ? V::UnitX()
                                   : V(std::cos(1.27 * i), std::sin(.91 * i), std::cos(.67 * i)).normalized();
        const Pose g = make_pose(
            axis, 0.12 + 0.061 * i,
            {.31 + .12 * std::sin(.31 * i), -.07 + .11 * std::cos(.5 * i), .48 + .09 * std::sin(.7 * i)});
        const Pose cam =
            m == Mount::eye_in_hand ? x.inverse() * g.inverse() * anchor : x.inverse() * g * anchor;
        obs.push_back({g, cam});
    }
    return obs;
}

TEST(HandEye, RecoversBothPhysicalMountsAndFullSE3WithTwoSolvers) {
    const Pose x = make_pose({.4, -.5, .7}, 1.13, {.071, -.038, .102});
    for (auto mount : {Mount::eye_in_hand, Mount::eye_to_hand}) {
        const auto obs = samples(mount, x);
        for (auto method : {Method::tsai_lenz, Method::daniilidis}) {
            const auto r = calibrate_hand_eye(obs, mount, method);
            EXPECT_GT(r.motions, 20u);
            EXPECT_GT(r.excitation_ratio, 0.1);
            EXPECT_LT((r.extrinsic.translation() - x.translation()).norm(), 1e-9);
            EXPECT_LT(rotation_error_deg(r.extrinsic, x), 1e-7);
            EXPECT_NEAR(r.extrinsic.linear().determinant(), 1, 1e-12);
            const auto first = closure(obs.front(), mount, r.extrinsic),
                       last = closure(obs.back(), mount, r.extrinsic);
            EXPECT_LT((first.translation() - last.translation()).norm(), 1e-9);
        }
    }
}

TEST(HandEye, HandlesAHalfTurnExtrinsic) {
    const auto x = make_pose({.3, -.9, .15}, pi, {.05, -.04, .12});
    for (auto m : {Method::tsai_lenz, Method::daniilidis}) {
        const auto p = calibrate_hand_eye(samples(Mount::eye_in_hand, x), Mount::eye_in_hand, m).extrinsic;
        EXPECT_LT((p.translation() - x.translation()).norm(), 1e-9);
        EXPECT_LT(rotation_error_deg(p, x), 1e-7);
    }
}

TEST(HandEye, RejectsSingleAxisPureTranslationAndMissingPairs) {
    const auto x = make_pose({1, 2, 3}, .8, {.08, .05, .04});
    for (auto m : {Method::tsai_lenz, Method::daniilidis}) {
        EXPECT_THROW(calibrate_hand_eye(samples(Mount::eye_in_hand, x, true), Mount::eye_in_hand, m),
                     std::invalid_argument);
        auto obs = samples(Mount::eye_in_hand, x);
        for (auto& c : obs) {
            c.base_from_tcp.linear().setIdentity();
            c.camera_from_target.linear().setIdentity();
        }
        EXPECT_THROW(calibrate_hand_eye(obs, Mount::eye_in_hand, m), std::invalid_argument);
        obs.resize(2);
        EXPECT_THROW(calibrate_hand_eye(obs, Mount::eye_in_hand, m), std::invalid_argument);
    }
}

TEST(HandEye, AgreesWithIndependentOpenCVDualQuaternionSolution) {
    const auto x = make_pose({.5, .6, -.2}, .75, {.065, .04, -.03});
    const auto obs = samples(Mount::eye_in_hand, x);
    std::vector<cv::Mat> rg, tg, rc, tc;
    auto add = [](const Pose& p, auto& rs, auto& ts) {
        cv::Mat r(3, 3, CV_64F), t(3, 1, CV_64F);
        for (int i = 0; i < 3; ++i) {
            t.at<double>(i) = p.translation()[i];
            for (int j = 0; j < 3; ++j)
                r.at<double>(i, j) = p.linear()(i, j);
        }
        rs.push_back(r);
        ts.push_back(t);
    };
    for (const auto& c : obs) {
        add(c.base_from_tcp, rg, tg);
        add(c.camera_from_target, rc, tc);
    }
    cv::Mat r, t;
    cv::calibrateHandEye(rg, tg, rc, tc, r, t, cv::CALIB_HAND_EYE_DANIILIDIS);
    const auto ours = calibrate_hand_eye(obs, Mount::eye_in_hand, Method::daniilidis).extrinsic;
    for (int i = 0; i < 3; ++i) {
        EXPECT_NEAR(ours.translation()[i], t.at<double>(i), 1e-9);
        for (int j = 0; j < 3; ++j)
            EXPECT_NEAR(ours.linear()(i, j), r.at<double>(i, j), 1e-9);
    }
}

TEST(CalibrationFrames, OpticalAxesMapToForwardLeftUpAndToolMotionIsComposedOnce) {
    const auto optical = pose_from_row_major({0, 0, 1, .3, -1, 0, 0, -.2, 0, -1, 0, .4, 0, 0, 0, 1});
    const auto object = make_pose({1, 2, 3}, .37, {.1, .2, .6});
    const auto tcp = make_pose({1, -.3, .2}, .64, {.4, .2, .6});
    const auto fixed = base_from_object(Mount::eye_to_hand, optical, tcp, object);
    EXPECT_NEAR(fixed.translation().x(), .9, 1e-12);
    EXPECT_NEAR(fixed.translation().y(), -.3, 1e-12);
    EXPECT_NEAR(fixed.translation().z(), .2, 1e-12);
    EXPECT_LT((fixed.linear() - optical.linear() * object.linear()).norm(), 1e-12);
    const auto moving = base_from_object(Mount::eye_in_hand, optical, tcp, object);
    EXPECT_LT((moving.matrix() - (tcp * fixed).matrix()).norm(), 1e-12);
}

TEST(CalibrationFrames, RejectsReflectionsBadLastRowAndNaN) {
    auto p = Pose::Identity();
    p.linear()(1, 1) = -1;
    EXPECT_THROW(check_pose(p), std::invalid_argument);
    p = Pose::Identity();
    p.matrix()(3, 0) = 1;
    EXPECT_THROW(check_pose(p), std::invalid_argument);
    p = Pose::Identity();
    p.translation()[2] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(check_pose(p), std::invalid_argument);
}

const Lens model{{640, 480, 735, 721, 315, 242, 0}, {-.16, .04, .001, -.0008, .007}};

cv::Point2d distort(const Lens& lens, double x, double y) {
    const auto& d = lens.distortion;
    const auto& k = lens.intrinsics;
    const double r = x * x + y * y, radial = 1 + d[0] * r + d[1] * r * r + d[4] * r * r * r;
    return {k.fx * (x * radial + 2 * d[2] * x * y + d[3] * (r + 2 * x * x)) + k.cx,
            k.fy * (y * radial + d[2] * (r + 2 * y * y) + 2 * d[3] * x * y) + k.cy};
}

CornerView corners(const Board& board, int i) {
    CornerView view{std::to_string(i), {}};
    auto target =
        make_pose({std::cos(i * .8), std::sin(i * .9), .18}, .25 + .03 * (i % 7),
                  {-.11 + .07 * std::sin(i), -.086 + .06 * std::cos(i * .73), .55 + .05 * std::sin(i * .55)});
    for (auto p : board.points()) {
        const auto v = target * V(p.x, p.y, 0);
        const auto q = distort(model, v.x() / v.z(), v.y() / v.z());
        view.pixels.emplace_back(static_cast<float>(q.x), static_cast<float>(q.y));
    }
    return view;
}

TEST(CameraCalibration, ZhangAndDistortionRecoverKnownLensOnUnseenPose) {
    const Board board{9, 6, .026};
    std::vector<CornerView> v;
    for (int i = 0; i < 16; ++i)
        v.push_back(corners(board, i));
    const auto result = calibrate_camera({640, 480}, board, v);
    EXPECT_NEAR(result.lens.intrinsics.fx, model.intrinsics.fx, .03);
    EXPECT_NEAR(result.lens.intrinsics.fy, model.intrinsics.fy, .03);
    EXPECT_NEAR(result.lens.intrinsics.cx, model.intrinsics.cx, .03);
    EXPECT_NEAR(result.lens.intrinsics.cy, model.intrinsics.cy, .03);
    for (int i = 0; i < 5; ++i)
        EXPECT_NEAR(result.lens.distortion[i], model.distortion[i], .002);
    const auto unseen = evaluate_view(result.lens, board, corners(board, 19));
    EXPECT_LT(result.rms_px, .001);
    EXPECT_LT(unseen.max_px, .002);
}

TEST(CameraCalibration, FailsOnRepeatedOrientationAndMalformedView) {
    Board b{8, 6, .025};
    std::vector<CornerView> views(6, corners(b, 0));
    for (std::size_t i = 0; i < views.size(); ++i)
        views[i].id = std::to_string(i);
    EXPECT_THROW(calibrate_camera({640, 480}, b, views), std::invalid_argument);
    views[2].pixels.pop_back();
    EXPECT_THROW(calibrate_camera({640, 480}, b, views), std::invalid_argument);
}

TEST(CameraCalibration, SubpixelImageCornersAndBlankImage) {
    const Board b{8, 6, .023};
    cv::Mat im(360, 450, CV_8UC1, cv::Scalar(220));
    for (int r = 0; r <= b.rows; ++r)
        for (int c = 0; c <= b.columns; ++c)
            cv::rectangle(im, cv::Rect(38 + 39 * c, 37 + 39 * r, 39, 39), cv::Scalar((r + c) % 2 ? 246 : 12),
                          cv::FILLED);
    cv::Mat warped;
    cv::Matx23d transform(1, 0, .34, 0, 1, .21);
    cv::warpAffine(im, warped, transform, im.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    auto found = detect_checkerboard(warped, b);
    ASSERT_EQ(found.size(), 48u);
    for (auto q : found) {
        const double x = (q.x - 37.5 - .34) / 39, y = (q.y - 36.5 - .21) / 39;
        EXPECT_NEAR(x, std::round(x), .012);
        EXPECT_NEAR(y, std::round(y), .012);
    }
    im.setTo(100);
    EXPECT_TRUE(detect_checkerboard(im, b).empty());
}

TEST(HandEye, TsaiRemainsStableWithAnisotropicSmallRotationsAndNoise) {
    const auto x = make_pose({.3, 1, -.7}, .052, {.04, -.03, .08});
    const auto fixed = make_pose({0, 1, .1}, .12, {.3, -.1, 1.1});
    std::vector<Observation> rows;
    for (int i = 0; i < 32; ++i) {
        const auto g =
            make_pose({.24 * std::sin(.7 * i), .34 * std::cos(1.3 * i), 1}, .21 * std::sin(.54 * i),
                      {.4 + .1 * std::sin(i * .79), -.07 + .1 * std::cos(i * .61), .45});
        auto c = x.inverse() * g.inverse() * fixed;
        c.linear() =
            c.linear() *
            Eigen::AngleAxisd(.0015 * std::cos(.61 * i), V(1, .3, .1).normalized()).toRotationMatrix();
        rows.push_back({g, c});
    }
    const auto p = calibrate_hand_eye(rows, Mount::eye_in_hand, Method::tsai_lenz).extrinsic;
    EXPECT_LT(rotation_error_deg(p, x), .45);
    EXPECT_LT((p.translation() - x.translation()).norm(), .015);
}

TEST(HandEye, PixelRefinementRecoversTwoPosesFromBothRobotMounts) {
    const Board b{8, 6, .023};
    const auto x = make_pose({.5, 1, -.2}, .23, {.05, .02, .08});
    const auto y = make_pose({-.2, .4, 1}, .17, {-.04, -.06, .87});
    const auto drift = make_pose({.4, -1, .3}, .011, {.003, -.002, .001});
    for (auto mount : {Mount::eye_in_hand, Mount::eye_to_hand}) {
        std::vector<RobotImage> fit, held;
        for (int i = 0; i < 14; ++i) {
            const auto g = make_pose({std::cos(i * .7), std::sin(i * .81), .25}, .28 * std::cos(i * .45),
                                     {.05 * std::cos(.66 * i), .04 * std::sin(.94 * i), .04});
            const Pose h = mount == Mount::eye_in_hand ? g : g.inverse();
            const auto c = x.inverse() * h.inverse() * y;
            CornerView view{std::to_string(i), {}};
            for (auto obj : b.points()) {
                const auto p = c * V(obj.x, obj.y, 0);
                auto q = distort(model, p.x() / p.z(), p.y() / p.z());
                view.pixels.emplace_back(static_cast<float>(q.x), static_cast<float>(q.y));
            }
            (i % 4 ? fit : held).push_back({g, view});
        }
        const auto r = refine_hand_eye_pixels(model, b, mount, fit, x * drift, y * drift.inverse());
        EXPECT_GT(r.accepted_steps, 0);
        EXPECT_GT(r.initial_rms_px, 1);
        EXPECT_LT(r.final_rms_px, .001);
        EXPECT_LT((r.extrinsic.translation() - x.translation()).norm(), 1e-5);
        EXPECT_LT(rotation_error_deg(r.extrinsic, x), .001);
        EXPECT_LT(robot_reprojection_rms(model, b, mount, held, r.extrinsic, r.anchor), .001);
        std::vector<RobotImage> repeated(6, fit.front());
        EXPECT_THROW(refine_hand_eye_pixels(model, b, mount, repeated, x, y), std::domain_error);
    }
}

TEST(CameraCalibration, RemapUsesInverseSamplingAndRetainsOriginalImageSize) {
    UndistortionMap map(model);
    for (auto p : {cv::Point(25, 50), cv::Point(602, 432), cv::Point(320, 240)}) {
        const auto& k = model.intrinsics;
        auto ideal = distort(model, (p.x - k.cx) / k.fx, (p.y - k.cy) / k.fy);
        const auto src = map.source_pixel(p.x, p.y);
        EXPECT_NEAR(src.x, ideal.x, .0001);
        EXPECT_NEAR(src.y, ideal.y, .0001);
    }
    cv::Mat im(480, 640, CV_8UC3, cv::Scalar(37, 42, 49));
    auto corrected = map.apply(im);
    EXPECT_EQ(corrected.size(), im.size());
    EXPECT_EQ(corrected.at<cv::Vec3b>(240, 320), cv::Vec3b(37, 42, 49));
    EXPECT_THROW(map.apply(im.row(0)), std::invalid_argument);
    EXPECT_THROW(map.source_pixel(-1, 6), std::out_of_range);
}
} // namespace
