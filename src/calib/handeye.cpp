#include "vision_engine/calib/calibration.hpp"
#include "vision_engine/core/rigid_transform.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vision_engine::calib {
namespace {
using Quaternion = Eigen::Quaterniond;
using Vector = Eigen::Vector3d;
using Matrix = Eigen::Matrix3d;

struct Motion {
    Pose a, b;
};

constexpr double pi = 3.14159265358979323846;

Matrix skew(const Vector& v) {
    Matrix m;
    m(0, 0) = 0;
    m(0, 1) = -v.z();
    m(0, 2) = v.y();
    m(1, 0) = v.z();
    m(1, 1) = 0;
    m(1, 2) = -v.x();
    m(2, 0) = -v.y();
    m(2, 1) = v.x();
    m(2, 2) = 0;
    return m;
}

Quaternion canonical(const Matrix& r) {
    Quaternion q(r);
    q.normalize();
    if (q.w() < 0)
        q.coeffs() *= -1;
    return q;
}

std::vector<Motion> relative_motions(const std::vector<Observation>& obs, Mount mount) {
    if (obs.size() < 3)
        throw std::invalid_argument("Hand-eye needs at least three paired captures");
    std::vector<Pose> h;
    h.reserve(obs.size());
    for (const auto& p : obs) {
        check_pose(p.base_from_tcp);
        check_pose(p.camera_from_target);
        h.push_back(mount == Mount::eye_in_hand ? p.base_from_tcp : p.base_from_tcp.inverse());
    }
    std::vector<Motion> motions;
    // Use every pair on calibration-sized captures. Bound longer recordings to dyadic gaps.
    const bool all_pairs = obs.size() <= 128;
    for (std::size_t gap = 1; gap < obs.size(); gap = all_pairs ? gap + 1 : gap * 2) {
        for (std::size_t i = 0; i + gap < obs.size(); ++i) {
            const auto j = i + gap;
            Motion m{h[j].inverse() * h[i], obs[j].camera_from_target * obs[i].camera_from_target.inverse()};
            const auto a = canonical(m.a.linear()), b = canonical(m.b.linear());
            // On the sign cut at pi, noise can choose inconsistent quaternion representatives.
            if (std::min(a.w(), b.w()) < 0.015 || std::min(a.vec().norm(), b.vec().norm()) < 0.001)
                continue;
            motions.push_back(m);
        }
        if (!all_pairs && gap > obs.size() / 2)
            break;
    }
    if (motions.size() < 2)
        throw std::invalid_argument("Insufficient rotational motion");
    return motions;
}

void put(cv::Mat& dst, int row, int col, const Matrix& m) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            dst.at<double>(row + i, col + j) = m(i, j);
}

void put(cv::Mat& dst, int row, int col, const Vector& v) {
    for (int i = 0; i < 3; ++i)
        dst.at<double>(row + i, col) = v(i);
}

double condition_ratio(const cv::Mat& matrix) {
    cv::Mat s;
    cv::SVD::compute(matrix, s, cv::SVD::NO_UV);
    return s.at<double>(0) > 0 ? s.at<double>(s.rows - 1) / s.at<double>(0) : 0;
}

Vector solve_three(const cv::Mat& matrix, const cv::Mat& rhs) {
    cv::Mat x;
    if (!cv::solve(matrix, rhs, x, cv::DECOMP_SVD))
        throw std::runtime_error("Least-squares solve failed");
    return {x.at<double>(0), x.at<double>(1), x.at<double>(2)};
}

Pose tsai(const std::vector<Motion>& motions, const cv::Mat& trans_design) {
    const int rows = trans_design.rows;
    cv::Mat system(rows, 3, CV_64F), rhs(rows, 1, CV_64F);
    // The Tsai vector v/w has a pole at w=0. Four reference frames cover SO(3).
    const std::array<Quaternion, 4> frames{Quaternion(1, 0, 0, 0), Quaternion(0, 1, 0, 0),
                                           Quaternion(0, 0, 1, 0), Quaternion(0, 0, 0, 1)};
    double best = -1;
    Quaternion rotation;
    for (const auto& frame : frames) {
        for (std::size_t k = 0; k < motions.size(); ++k) {
            const Quaternion a = frame.conjugate() * canonical(motions[k].a.linear()) * frame;
            const auto b = canonical(motions[k].b.linear());
            const int row = static_cast<int>(3 * k);
            put(system, row, 0, skew(a.vec() + b.vec()));
            put(rhs, row, 0, Vector(b.vec() - a.vec()));
        }
        cv::Mat singular;
        cv::SVD::compute(system, singular, cv::SVD::NO_UV);
        const double weakest = singular.at<double>(2);
        // Noise amplification depends on 1/sigma_min. A small matrix may still have a good ratio.
        if (weakest <= best || weakest <= 1e-7 * singular.at<double>(0))
            continue;
        const Vector u = solve_three(system, rhs);
        rotation = frame * Quaternion(1, u.x(), u.y(), u.z()).normalized();
        best = weakest;
    }
    if (best < 0)
        throw std::invalid_argument("Tsai rotation is unobservable");
    Pose x = Pose::Identity();
    x.linear() = rotation.normalized().toRotationMatrix();
    for (std::size_t k = 0; k < motions.size(); ++k)
        put(rhs, static_cast<int>(3 * k), 0,
            Vector(x.linear() * motions[k].b.translation() - motions[k].a.translation()));
    x.translation() = solve_three(trans_design, rhs);
    return x;
}

Quaternion dual(const Pose& motion, const Quaternion& r) {
    const auto t = motion.translation();
    Quaternion d = Quaternion(0, t.x(), t.y(), t.z()) * r;
    d.coeffs() *= 0.5;
    return d;
}

void vector_equation(cv::Mat& m, int row, int col, const Quaternion& a, const Quaternion& b) {
    put(m, row, col, Vector(a.vec() - b.vec()));
    put(m, row, col + 1, Matrix(skew(a.vec() + b.vec()) + (a.w() - b.w()) * Matrix::Identity()));
}

Pose daniilidis(const std::vector<Motion>& motions) {
    cv::Mat system = cv::Mat::zeros(static_cast<int>(6 * motions.size()), 8, CV_64F);
    for (std::size_t k = 0; k < motions.size(); ++k) {
        const auto& m = motions[k];
        const auto a = canonical(m.a.linear()), b = canonical(m.b.linear());
        const int row = static_cast<int>(6 * k);
        vector_equation(system, row, 0, a, b);
        vector_equation(system, row + 3, 0, dual(m.a, a), dual(m.b, b));
        vector_equation(system, row + 3, 4, a, b);
    }
    cv::Mat singular, vt;
    cv::SVD::compute(system, singular, cv::noArray(), vt);
    if (singular.at<double>(5) < 1e-7 * singular.at<double>(0))
        throw std::invalid_argument("Dual-quaternion nullspace is ambiguous");
    using Four = Eigen::Vector4d;
    auto part = [&](int row, int col) -> Four {
        return {vt.at<double>(row, col), vt.at<double>(row, col + 1), vt.at<double>(row, col + 2),
                vt.at<double>(row, col + 3)};
    };
    const Four u1 = part(6, 0), v1 = part(6, 4), u2 = part(7, 0), v2 = part(7, 4);
    const double a = u1.dot(v1), c = u2.dot(v2), b = u1.dot(v2) + u2.dot(v1);
    const double h = (a - c) / 2, k = b / 2, amplitude = std::hypot(h, k);
    if (amplitude < 1e-12)
        throw std::invalid_argument("Dual-quaternion normalization is indeterminate");
    const double base = std::atan2(k, h), target = -(a + c) / (2 * amplitude);
    if (std::abs(target) > 1 + 1e-8)
        throw std::domain_error("No real unit dual quaternion for these measurements");
    const double delta = std::acos(std::clamp(target, -1.0, 1.0));
    Four best_r, best_d;
    double best_length = 0;
    for (double theta : {(base + delta) / 2, (base - delta) / 2}) {
        const Four r = std::cos(theta) * u1 + std::sin(theta) * u2;
        if (r.norm() > best_length) {
            best_length = r.norm();
            best_r = r;
            best_d = std::cos(theta) * v1 + std::sin(theta) * v2;
        }
    }
    if (best_length < 1e-8)
        throw std::domain_error("Vanishing primal quaternion");
    best_r /= best_length;
    best_d /= best_length;
    best_d -= best_r.dot(best_d) * best_r;
    const Quaternion qr(best_r[0], best_r[1], best_r[2], best_r[3]),
        qd(best_d[0], best_d[1], best_d[2], best_d[3]);
    Pose result = Pose::Identity();
    result.linear() = qr.toRotationMatrix();
    result.translation() = 2.0 * (qd * qr.conjugate()).vec();
    return result;
}
} // namespace

void check_pose(const Pose& p) {
    validate_rigid_transform(p);
}

Pose pose_from_row_major(const std::array<double, 16>& data) {
    Pose p = Pose::Identity();
    for (int row = 0; row < 4; ++row)
        for (int col = 0; col < 4; ++col)
            p.matrix()(row, col) = data[4 * row + col];
    check_pose(p);
    // Re-normalize the last few decimal places lost in text robot logs.
    p.linear() = canonical(p.linear()).toRotationMatrix();
    return p;
}

HandEyeResult calibrate_hand_eye(const std::vector<Observation>& captures, Mount mount, Method method) {
    const auto motions = relative_motions(captures, mount);
    cv::Mat design(static_cast<int>(3 * motions.size()), 3, CV_64F);
    for (std::size_t k = 0; k < motions.size(); ++k)
        put(design, static_cast<int>(3 * k), 0, Matrix(motions[k].a.linear() - Matrix::Identity()));
    const double ratio = condition_ratio(design);
    if (ratio < 1e-4)
        throw std::invalid_argument(
            "Hand-eye translation is unobservable: need rotations about two independent axes");
    Pose x = method == Method::tsai_lenz ? tsai(motions, design) : daniilidis(motions);
    check_pose(x);
    return {x, motions.size(), ratio};
}

Pose base_from_camera(Mount mount, const Pose& extrinsic, const Pose& base_from_tcp) {
    check_pose(extrinsic);
    check_pose(base_from_tcp);
    return mount == Mount::eye_in_hand ? base_from_tcp * extrinsic : extrinsic;
}

Pose base_from_object(Mount mount, const Pose& extrinsic, const Pose& base_from_tcp,
                      const Pose& camera_from_object) {
    check_pose(camera_from_object);
    return base_from_camera(mount, extrinsic, base_from_tcp) * camera_from_object;
}

Pose closure(const Observation& capture, Mount mount, const Pose& x) {
    const auto base_target = base_from_object(mount, x, capture.base_from_tcp, capture.camera_from_target);
    return mount == Mount::eye_in_hand ? base_target : capture.base_from_tcp.inverse() * base_target;
}

Pose mean_pose(const std::vector<Pose>& poses) {
    if (poses.empty())
        throw std::invalid_argument("Cannot average zero poses");
    cv::Mat scatter = cv::Mat::zeros(4, 4, CV_64F);
    Vector t = Vector::Zero();
    for (const auto& pose : poses) {
        check_pose(pose);
        const Quaternion q = canonical(pose.linear());
        const std::array<double, 4> v{q.w(), q.x(), q.y(), q.z()};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                scatter.at<double>(i, j) += v[i] * v[j];
        t += pose.translation();
    }
    cv::Mat s, v;
    cv::eigen(scatter, s, v);
    Pose mean = Pose::Identity();
    mean.linear() = Quaternion(v.at<double>(0, 0), v.at<double>(0, 1), v.at<double>(0, 2), v.at<double>(0, 3))
                        .normalized()
                        .toRotationMatrix();
    mean.translation() = t / static_cast<double>(poses.size());
    return mean;
}

double rotation_error_deg(const Pose& a, const Pose& b) {
    check_pose(a);
    check_pose(b);
    const auto q = canonical(a.linear().transpose() * b.linear());
    return 2 * std::atan2(q.vec().norm(), q.w()) * (180.0 / pi);
}
} // namespace vision_engine::calib
