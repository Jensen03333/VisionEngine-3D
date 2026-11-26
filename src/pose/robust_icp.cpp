#include "detail.hpp"
#include "vision_engine/core/parallel.hpp"
#include <Eigen/Cholesky>
#include <algorithm>

namespace vision_engine::pose {
namespace {
using Vector = Eigen::Vector3d;
using Hessian = Eigen::Matrix<double, 6, 6>;
struct Pair {
    Vector arm, normal; // camera-frame lever arm about the current model center
    double residual, weight;
};

struct Partial {
    std::vector<Pair> pairs;
    std::vector<KdTree::Hit> hit;
    Hessian h;
    Twist g;
    detail::Support support;
};

double weight(double residual, double cutoff, Kernel kernel) {
    const double a = std::abs(residual) / cutoff;
    if (kernel == Kernel::huber)
        return a <= 1 ? 1 : 1 / a;
    if (a >= 1)
        return 0;
    const double b = 1 - a * a;
    return b * b;
}

void correspondences(const Cloud& model, const Cloud& scene, const KdTree& tree, const Pose& pose,
                     const Vector& center, const IcpScale& level, const IcpOptions& options,
                     std::size_t begin, std::size_t end, Partial& partial) {
    partial.pairs.clear();
    partial.support = {};
    auto& hit = partial.hit;
    for (auto i = begin; i < end; ++i) {
        const auto& p = model[i];
        const Vector x = pose * detail::eigen(p.position);
        tree.query(detail::vec(x), level.correspondence_m * level.correspondence_m, 1, hit);
        if (hit.empty())
            continue;
        const auto& q = scene[hit.front().second];
        const Vector n = detail::eigen(q.normal);
        if (n.dot(pose.linear() * detail::eigen(p.normal)) < options.normal_cosine)
            continue;
        const double residual = n.dot(x - detail::eigen(q.position));
        const double w = weight(residual, level.kernel_m, options.kernel);
        if (w > 0) {
            partial.support.record(hit.front().first, residual);
            partial.pairs.push_back({x - center, n, residual, w});
        }
    }
}

void normal_equations(Partial& block, double radius) {
    block.h.setZero();
    block.g.setZero();
    for (const auto& pair : block.pairs) {
        Twist j;
        j.head<3>() = pair.arm.cross(pair.normal) / radius;
        j.tail<3>() = pair.normal;
        for (int row = 0; row < 6; ++row) {
            const double wj = pair.weight * j[row];
            block.g[row] += wj * pair.residual;
            for (int col = 0; col <= row; ++col)
                block.h(row, col) += wj * j[col];
        }
    }
}

bool solve_increment(const std::vector<Partial>& partials, double radius, Twist& step) {
    Hessian h = Hessian::Zero();
    Twist g = Twist::Zero();
    for (const auto& block : partials) {
        h += block.h;
        g += block.g;
    }
    const Eigen::LDLT<Hessian, Eigen::Lower> ldlt(h);
    if (ldlt.info() != Eigen::Success || ldlt.vectorD().minCoeff() <= 1e-8 * ldlt.vectorD().maxCoeff())
        return false;
    step = ldlt.solve(-g);
    step.head<3>() /= radius;
    return step.allFinite();
}

bool take_step(Pose& pose, const Vector& center, const std::vector<Partial>& partials, const Twist& step) {
    double original = 0;
    for (const auto& block : partials)
        for (const auto& p : block.pairs)
            original += p.weight * p.residual * p.residual;
    for (double fraction = 1; fraction >= 1.0 / 128; fraction *= .5) {
        const auto delta = se3_exp(step * fraction);
        double cost = 0;
        for (const auto& block : partials)
            for (const auto& p : block.pairs) {
                const double r = p.residual + p.normal.dot(delta * p.arm - p.arm);
                cost += p.weight * r * r;
            }
        if (cost <= original * (1 + 1e-13) + 1e-28) {
            pose.translation() = center + delta * (pose.translation() - center);
            pose.linear() = (delta.linear() * pose.linear()).eval();
            return true;
        }
    }
    return false;
}
} // namespace

RobustIcp::RobustIcp(IcpOptions options) : options_(std::move(options)) { detail::validate(options_); }

Registration RobustIcp::refine(const Cloud& model, const Cloud& scene, const Pose& initial) const {
    validate_rigid_transform(initial);
    Registration result;
    Pose pose = initial;
    pose.linear() = detail::orthogonal_rotation(initial.linear());
    for (const auto& level : options_.scales) {
        const Cloud source = oriented_voxel_centroids(model, level.voxel_m);
        const Cloud target = oriented_voxel_centroids(scene, level.voxel_m);
        detail::Support{}.report(result, source.size());
        result.status = Status::insufficient_overlap;
        if (source.size() < options_.min_inliers || target.size() < options_.min_inliers)
            return result;
        Vector centroid = Vector::Zero();
        for (const auto& p : source)
            centroid += detail::eigen(p.position);
        centroid /= static_cast<double>(source.size());
        double moment = 0;
        for (const auto& p : source)
            moment += (detail::eigen(p.position) - centroid).squaredNorm();
        const double radius = std::sqrt(moment / static_cast<double>(source.size()));
        if (!detail::positive(radius)) {
            result.status = Status::degenerate;
            return result;
        }
        KdTree tree(target);
        const auto blocks = geometry_blocks(source.size(), 300);
        std::vector<Partial> partials(blocks);
        for (auto& block : partials)
            block.pairs.reserve(source.size() / blocks + 1);
        unsigned updates = 0;
        for (;;) {
            const Vector center = pose * centroid;
            parallel_blocks(blocks, [&](unsigned b) {
                correspondences(source, target, tree, pose, center, level, options_,
                                b * source.size() / blocks, (b + 1) * source.size() / blocks, partials[b]);
                normal_equations(partials[b], radius);
            });
            detail::Support support;
            for (const auto& block : partials) {
                support.count += block.support.count;
                support.squared += block.support.squared;
                support.plane_squared += block.support.plane_squared;
            }
            support.report(result, source.size());
            if (result.inliers < options_.min_inliers || result.fitness < options_.min_fitness) {
                result.status = Status::insufficient_overlap;
                return result;
            }
            Twist step;
            if (!solve_increment(partials, radius, step)) {
                result.status = Status::degenerate;
                return result;
            }
            // All diagnostics refer to this pose, including on exit at the iteration limit.
            if (step.head<3>().norm() <= options_.rotation_tolerance_rad &&
                step.tail<3>().norm() <= options_.translation_tolerance_m) {
                result.status = Status::converged;
                break;
            }
            if (updates == level.max_iterations) {
                result.status = Status::iteration_limit;
                break; // A finer grid recomputes support and may still converge.
            }
            if (!take_step(pose, center, partials, step)) {
                result.status = Status::stalled;
                return result;
            }
            ++updates;
            ++result.iterations;
        }
    }
    if (result.status == Status::converged) {
        validate_rigid_transform(pose);
        result.camera_from_object = pose;
    }
    return result;
}
} // namespace vision_engine::pose
