#include "detail.hpp"
#include <algorithm>
#include <limits>
#include <random>

namespace vision_engine::pose {
namespace {
struct Match { std::size_t model, scene; };
struct Matches { std::vector<Match> all, mutual, reverse; };
bool supported(const Descriptor& d) {
    return std::any_of(d.begin(), d.begin() + 11, [](float v) { return v > 0; });
}

Matches match_features(const std::vector<Descriptor>& model, const std::vector<Descriptor>& scene) {
    const float inf = std::numeric_limits<float>::infinity();
    std::vector<float> closest(model.size(), inf);
    std::vector<std::size_t> reverse(model.size()), valid_model;
    for (std::size_t m = 0; m < model.size(); ++m)
        if (supported(model[m]))
            valid_model.push_back(m);
    Matches matches;
    matches.all.reserve(scene.size());
    for (std::size_t s = 0; s < scene.size(); ++s) {
        if (!supported(scene[s]))
            continue;
        std::size_t best = 0;
        float minimum = inf;
        for (auto m : valid_model) {
            float squared = 0;
            for (std::size_t b = 0; b < model[m].size(); ++b) {
                const float diff = model[m][b] - scene[s][b];
                squared += diff * diff;
            }
            if (squared < closest[m]) {
                closest[m] = squared;
                reverse[m] = s;
            }
            if (squared < minimum) {
                minimum = squared;
                best = m;
            }
        }
        if (minimum < inf)
            matches.all.push_back({best, s});
    }
    for (auto match : matches.all)
        if (reverse[match.model] == match.scene)
            matches.mutual.push_back(match);
    for (auto m : valid_model)
        if (closest[m] < inf)
            matches.reverse.push_back({m, reverse[m]});
    return matches;
}

using Triangle = std::array<Eigen::Vector3d, 3>;
bool frame(const Triangle& p, Eigen::Matrix3d& axes) {
    const Eigen::Vector3d a = p[1] - p[0], b = p[2] - p[0], n = a.cross(b);
    if (n.squaredNorm() <= .0025 * a.squaredNorm() * b.squaredNorm())
        return false;
    axes.col(0) = a.normalized();
    axes.col(2) = n.normalized();
    axes.col(1) = axes.col(2).cross(axes.col(0));
    return true;
}

std::optional<Pose> hypothesis(const Triangle& object, const Triangle& camera, const FpfhOptions& options) {
    for (std::size_t i = 0; i < 3; ++i) {
        const auto j = (i + 1) % 3;
        const double a = (object[i] - object[j]).norm(), b = (camera[i] - camera[j]).norm();
        if (std::min(a, b) < std::max(1.5 * options.voxel_m, options.edge_ratio * std::max(a, b)))
            return {};
    }
    Eigen::Matrix3d from, to;
    if (!frame(object, from) || !frame(camera, to))
        return {};
    Pose pose = Pose::Identity();
    pose.linear() = to * from.transpose();
    pose.translation() = ((camera[0] + camera[1] + camera[2]) -
                          pose.linear() * (object[0] + object[1] + object[2])) / 3.;
    return pose;
}

detail::Support score(const Cloud& model, const Cloud& scene, const KdTree& tree, const Pose& pose,
                      const FpfhOptions& options, std::size_t stride, std::vector<KdTree::Hit>& hit) {
    detail::Support support;
    for (std::size_t i = 0; i < model.size(); i += stride) {
        const auto& p = model[i];
        const Vec3 x = detail::vec(pose * detail::eigen(p.position));
        tree.query(x, options.correspondence_m * options.correspondence_m, 1, hit);
        if (hit.empty())
            continue;
        const auto& q = scene[hit.front().second];
        if (dot(detail::vec(pose.linear() * detail::eigen(p.normal)), q.normal) >= options.normal_cosine)
            support.record(hit.front().first, dot(q.normal, x - q.position));
    }
    return support;
}

double merit(const detail::Support& s, double distance) {
    return static_cast<double>(s.count) - s.squared / (distance * distance);
}

// Normalize each direction separately. A small visible patch can have high coverage
// of the measured instance while covering only a fraction of the complete CAD.
double coverage(const detail::Support& from_model, std::size_t model_count,
                const detail::Support& from_scene, std::size_t scene_count, double distance) {
    const double a = merit(from_model, distance) / static_cast<double>(model_count);
    const double b = merit(from_scene, distance) / static_cast<double>(scene_count);
    return a + b > 0 ? 2 * a * b / (a + b) : 0;
}
} // namespace

FpfhRansacEstimator::FpfhRansacEstimator(const Cloud& model, FpfhOptions options) : options_(options) {
    detail::validate(options_);
    model_ = oriented_voxel_centroids(model, options.voxel_m);
    descriptors_ = fpfh_descriptors(model_, options.feature_radius_m, options.max_neighbors);
}

Registration FpfhRansacEstimator::estimate(const Cloud& scene) const {
    Registration result;
    result.model_points = model_.size();
    const auto target = oriented_voxel_centroids(scene, options_.voxel_m);
    if (model_.size() < 6 || target.size() < 6)
        return result;
    result.status = Status::no_consensus;
    const auto features = fpfh_descriptors(target, options_.feature_radius_m, options_.max_neighbors);
    const auto matches = match_features(descriptors_, features);
    if (matches.all.size() < 3)
        return result;
    const KdTree tree(target), model_tree(model_);
    const auto stride = std::max<std::size_t>(1, model_.size() / 128);
    const auto target_stride = std::max<std::size_t>(1, target.size() / 128);
    const auto probes = (model_.size() + stride - 1) / stride;
    const auto target_probes = (target.size() + target_stride - 1) / target_stride;
    std::mt19937 rng(options_.seed);
    struct Candidate { double merit; Pose pose; };
    constexpr std::size_t keep = 8;
    std::vector<Candidate> candidates;
    candidates.reserve(keep + 1);
    std::vector<KdTree::Hit> hit;
    for (; result.iterations < options_.trials; ++result.iterations) {
        const auto mode = result.iterations % 4;
        const auto& pool = mode >= 2 && matches.mutual.size() >= 3 ? matches.mutual :
                           mode == 1 && matches.reverse.size() >= 3 ? matches.reverse : matches.all;
        std::uniform_int_distribution<std::size_t> pick(0, pool.size() - 1);
        Triangle object, camera;
        for (std::size_t i = 0; i < 3; ++i) {
            const auto pair = pool[pick(rng)];
            object[i] = detail::eigen(model_[pair.model].position);
            camera[i] = detail::eigen(target[pair.scene].position);
        }
        const auto pose = hypothesis(object, camera, options_);
        if (!pose)
            continue;
        const auto sample = score(model_, target, tree, *pose, options_, stride, hit);
        if (sample.count < 3)
            continue;
        const auto observed = score(target, model_, model_tree, pose->inverse(), options_, target_stride, hit);
        const double rank = coverage(sample, probes, observed, target_probes, options_.correspondence_m);
        if (observed.count < 3 || (candidates.size() == keep && rank <= candidates.back().merit))
            continue;
        auto it = std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& c) { return rank > c.merit; });
        candidates.insert(it, {rank, *pose});
        if (candidates.size() > keep)
            candidates.pop_back();
    }
    double best = -1;
    for (const auto& candidate : candidates) {
        const auto full = score(model_, target, tree, candidate.pose, options_, 1, hit);
        const auto observed = score(target, model_, model_tree, candidate.pose.inverse(), options_, 1, hit);
        const double rank = coverage(full, model_.size(), observed, target.size(), options_.correspondence_m);
        if (rank > best && full.count >= 6 && observed.count >= 6 &&
            static_cast<double>(full.count) >= options_.min_fitness * static_cast<double>(model_.size())) {
            best = rank;
            result.status = Status::consensus;
            result.camera_from_object = candidate.pose;
            full.report(result, model_.size());
        }
    }
    return result;
}
} // namespace vision_engine::pose
