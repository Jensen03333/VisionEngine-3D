#include "vision_engine/calib/calibration.hpp"
#include "vision_engine/core/rigid_transform.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vision_engine::calib {
namespace {
cv::Matx33d cross_matrix(cv::Vec3d p) { return {0, -p[2], p[1], p[2], 0, -p[0], -p[1], p[0], 0}; }

Pose increment(const cv::Mat& step, int offset) {
    Twist twist;
    for (int k = 0; k < 6; ++k)
        twist[k] = step.at<double>(offset + k);
    return se3_exp(twist);
}

class ImageObjective {
  public:
    ImageObjective(const Lens& lens, const Board& board, Mount mount, const std::vector<RobotImage>& images)
        : lens_(lens), images_(images) {
        lens.validate();
        for (auto p : board.points())
            points_.emplace_back(p.x, p.y, p.z);
        if (images.empty())
            throw std::invalid_argument("No robot image observations");
        for (const auto& im : images) {
            check_pose(im.base_from_tcp);
            if (im.observation.pixels.size() != points_.size())
                throw std::invalid_argument("Incomplete robot-image corners");
            for (auto p : im.observation.pixels)
                if (!std::isfinite(p.x) || !std::isfinite(p.y))
                    throw std::invalid_argument("Nonfinite robot image corner");
            inverse_h_.push_back(mount == Mount::eye_in_hand ? im.base_from_tcp.inverse() : im.base_from_tcp);
        }
    }

    int count() const { return static_cast<int>(images_.size() * points_.size()); }

    double evaluate(const Pose& x, const Pose& y, cv::Mat* residual = nullptr, cv::Mat* jac = nullptr) const {
        if (residual)
            residual->create(2 * count(), 1, CV_64F);
        if (jac)
            jac->create(2 * count(), 12, CV_64F);
        const auto& k = lens_.intrinsics;
        const auto& d = lens_.distortion;
        const auto inv_x = x.inverse();
        double squares = 0;
        int row = 0;
        for (std::size_t i = 0; i < images_.size(); ++i) {
            const Pose c = inv_x * inverse_h_[i] * y;
            cv::Matx33d r;
            cv::Vec3d t;
            for (int u = 0; u < 3; ++u) {
                t[u] = c.translation()[u];
                for (int v = 0; v < 3; ++v)
                    r(u, v) = c.linear()(u, v);
            }
            for (std::size_t j = 0; j < points_.size(); ++j, row += 2) {
                const auto pc = r * points_[j] + t;
                if (!(pc[2] > 1e-7))
                    return std::numeric_limits<double>::infinity();
                const double a = pc[0] / pc[2], b = pc[1] / pc[2], s = a * a + b * b;
                const double radial = 1 + s * (d[0] + s * (d[1] + s * d[4]));
                const auto obs = images_[i].observation.pixels[j];
                const double du =
                    k.fx * (a * radial + 2 * d[2] * a * b + d[3] * (s + 2 * a * a)) + k.cx - obs.x;
                const double dv =
                    k.fy * (b * radial + d[2] * (s + 2 * b * b) + 2 * d[3] * a * b) + k.cy - obs.y;
                squares += du * du + dv * dv;
                if (residual) {
                    residual->at<double>(row) = du;
                    residual->at<double>(row + 1) = dv;
                }
                if (!jac)
                    continue;
                const double slope = 2 * (d[0] + 2 * s * d[1] + 3 * s * s * d[4]),
                             mixed = a * b * slope + 2 * d[2] * a + 2 * d[3] * b;
                const cv::Matx22d distortion(k.fx * (radial + a * a * slope + 2 * d[2] * b + 6 * d[3] * a),
                                             k.fx * mixed, k.fy * mixed,
                                             k.fy * (radial + b * b * slope + 6 * d[2] * b + 2 * d[3] * a));
                const auto jp = (distortion * cv::Matx<double, 2, 3>(1, 0, -a, 0, 1, -b)) * (1 / pc[2]);
                const auto xr = jp * cross_matrix(pc), yt = jp * r, yr = -(yt * cross_matrix(points_[j]));
                for (int u = 0; u < 2; ++u)
                    for (int v = 0; v < 3; ++v) {
                        auto* line = jac->ptr<double>(row + u);
                        line[v] = xr(u, v);
                        line[3 + v] = -jp(u, v);
                        line[6 + v] = yr(u, v);
                        line[9 + v] = yt(u, v);
                    }
            }
        }
        return squares;
    }

  private:
    Lens lens_;
    const std::vector<RobotImage>& images_;
    std::vector<cv::Vec3d> points_;
    std::vector<Pose> inverse_h_;
};
} // namespace

PixelRefinement refine_hand_eye_pixels(const Lens& lens, const Board& board, Mount mount,
                                       const std::vector<RobotImage>& training, const Pose& initial_extrinsic,
                                       const Pose& initial_anchor) {
    if (training.size() < 3)
        throw std::invalid_argument("Pixel refinement needs at least three robot stops");
    check_pose(initial_extrinsic);
    check_pose(initial_anchor);
    ImageObjective objective(lens, board, mount, training);
    auto x = initial_extrinsic, y = initial_anchor;
    cv::Mat residual, jac;
    const double initial = objective.evaluate(x, y, &residual, &jac);
    if (!std::isfinite(initial))
        throw std::domain_error("Target is not visible at the initial robot calibration");
    cv::Mat values;
    cv::SVD::compute(jac, values, cv::SVD::NO_UV);
    if (values.at<double>(11) < 1e-8 * values.at<double>(0))
        throw std::domain_error("Pixel refinement has unobservable directions");
    double cost = initial, lambda = 1e-3;
    int accepted = 0;
    for (int iteration = 0; iteration < 70; ++iteration) {
        cv::Mat h = jac.t() * jac, gradient = jac.t() * residual;
        for (int i = 0; i < 12; ++i)
            h.at<double>(i, i) += lambda * std::max(1.0, h.at<double>(i, i));
        cv::Mat step;
        if (!cv::solve(h, -gradient, step, cv::DECOMP_CHOLESKY))
            throw std::runtime_error("Damped normal equation failed");
        if (cv::norm(step) < 1e-12)
            break;
        const Pose candidate_x = x * increment(step, 0), candidate_y = y * increment(step, 6);
        const double next = objective.evaluate(candidate_x, candidate_y);
        if (std::isfinite(next) && next < cost) {
            const double improvement = cost - next;
            x = candidate_x;
            y = candidate_y;
            cost = next;
            ++accepted;
            if (improvement <= 1e-12 * std::max(1.0, cost))
                break;
            objective.evaluate(x, y, &residual, &jac);
            lambda = std::max(1e-12, lambda * .3);
        } else {
            lambda *= 10;
            if (lambda > 1e12)
                break;
        }
    }
    check_pose(x);
    check_pose(y);
    return {x, y, std::sqrt(initial / objective.count()), std::sqrt(cost / objective.count()), accepted};
}

double robot_reprojection_rms(const Lens& lens, const Board& board, Mount mount,
                              const std::vector<RobotImage>& captures, const Pose& extrinsic,
                              const Pose& anchor) {
    check_pose(extrinsic);
    check_pose(anchor);
    const ImageObjective objective(lens, board, mount, captures);
    const double squares = objective.evaluate(extrinsic, anchor);
    if (!std::isfinite(squares))
        throw std::domain_error("Robot projection is behind camera or nonfinite");
    return std::sqrt(squares / objective.count());
}
} // namespace vision_engine::calib
