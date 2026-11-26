#include "detail.hpp"
#include "vision_engine/core/parallel.hpp"
#include <algorithm>
#include <future>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace vision_engine::pose {
namespace {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
constexpr double pi = 3.14159265358979323846;
constexpr unsigned peaks_per_reference = 4;

double angle(double cosine) { return std::acos(std::clamp(cosine, -1., 1.)); }

std::array<double, 4> feature(Vec3 n1, Vec3 n2, Vec3 unit, double distance) {
    return {distance, angle(dot(n1, unit)), angle(dot(n2, unit)), angle(dot(n1, n2))};
}

// Local +X follows the normal. Choosing the least aligned world axis avoids a pole.
M basis(Vec3 n) {
    const V x = detail::eigen(n);
    Eigen::Index axis;
    x.cwiseAbs().minCoeff(&axis);
    const V y = (V::Unit(axis) - x[axis] * x).normalized();
    M b;
    b.col(0) = x;
    b.col(1) = y;
    b.col(2) = x.cross(y);
    return b;
}

// Lexicographic voxel order and midpoint-stratified thinning keep the whole object in view.
Cloud sampled(const Cloud& input, double voxel, std::size_t budget) {
    auto cloud = oriented_voxel_centroids(input, voxel);
    std::sort(cloud.begin(), cloud.end(), [](const Point& a, const Point& b) {
        const auto& p = a.position;
        const auto& q = b.position;
        return std::tie(p.x,p.y,p.z) < std::tie(q.x,q.y,q.z);
    });
    if (cloud.size() <= budget) return cloud;
    Cloud reduced;
    reduced.reserve(budget);
    for (std::size_t i = 0; i < budget; ++i)
        reduced.push_back(cloud[(2 * i + 1) * cloud.size() / (2 * budget)]);
    return reduced;
}

struct Quantized {
    std::uint64_t key;
    double azimuth; // in units of one circular Hough bin
};

struct AngleBins {
    double step;
    std::vector<double> thresholds;
    explicit AngleBins(unsigned bins) : step(2 * pi / bins) {
        for (unsigned j = 0; 2 * j + 1 <= bins; ++j)
            thresholds.push_back(std::cos((j + .5) * step));
    }
    unsigned index(double cosine) const {
#ifdef VE_PARALLEL_KERNELS
        const auto it =
            std::lower_bound(thresholds.begin(), thresholds.end(), cosine, std::greater<double>());
        // Close to a rounded threshold use the original angular rule, including the +/-1 endpoints.
        if ((it == thresholds.end() || std::abs(*it - cosine) > 1e-13) &&
            (it == thresholds.begin() || std::abs(*(it - 1) - cosine) > 1e-13))
            return static_cast<unsigned>(it - thresholds.begin());
#endif
        return static_cast<unsigned>(std::floor(angle(cosine) / step + .5));
    }
};

std::optional<Quantized> quantize(const Point& a, const Point& b, const M& frame, const PpfOptions& o,
                                  const AngleBins& angles) {
    const auto delta = b.position - a.position;
    const double distance = length(delta);
    const double bin = std::floor(distance / o.distance_step_m + .5);
    if (bin < 2 || !(bin <= std::numeric_limits<std::uint32_t>::max()))
        return {};
    const V local = frame.transpose() * detail::eigen(delta);
    if (std::hypot(local.y(), local.z()) <= 1e-6 * distance)
        return {};
    const auto unit = delta * (1 / distance);
    auto key = static_cast<std::uint64_t>(bin);
    for (const double c : {dot(a.normal, unit), dot(b.normal, unit), dot(a.normal, b.normal)})
        key = (key << 7) | angles.index(std::clamp(c, -1., 1.));
    return Quantized{key, std::atan2(local.z(), local.y()) / angles.step};
}

struct Peak {
    V translation;
    Eigen::Quaterniond rotation;
    unsigned votes, reference;
};

double separation(const Peak& a, const Peak& b, const PpfOptions& o) {
    return std::max((a.translation - b.translation).norm() / o.cluster_translation_m,
                    2 * angle(std::abs(a.rotation.dot(b.rotation))) / (o.cluster_rotation_deg * pi / 180.));
}

// Exact agglomerative complete linkage. A merge cannot bridge incompatible endpoint poses.
std::vector<std::vector<unsigned>> cluster(const std::vector<Peak>& peaks, const PpfOptions& o) {
    const auto n = static_cast<unsigned>(peaks.size());
    std::vector<std::vector<unsigned>> groups(n);
    std::vector<double> distances(static_cast<std::size_t>(n) * n);
    using Link = std::tuple<double, unsigned, unsigned>;
    std::priority_queue<Link, std::vector<Link>, std::greater<Link>> links;
    auto cell = [&](unsigned i, unsigned j) -> double& { return distances[i * n + j]; };
    for (unsigned i = 0; i < n; ++i) {
        groups[i].push_back(i);
        for (unsigned j = 0; j < i; ++j) {
            const double d = separation(peaks[i], peaks[j], o);
            cell(i,j) = cell(j,i) = d;
            if (d <= 1) links.emplace(d, j, i);
        }
    }
    while (!links.empty()) {
        const auto [distance, i, j] = links.top();
        links.pop();
        if (groups[i].empty() || groups[j].empty() || distance != cell(i,j)) continue;
        groups[i].insert(groups[i].end(), groups[j].begin(), groups[j].end());
        groups[j].clear();
        for (unsigned k = 0; k < n; ++k) {
            if (k == i || groups[k].empty()) continue;
            const double d = std::max(cell(i,k), cell(j,k));
            if (d == cell(i,k)) continue;
            cell(i,k) = cell(k,i) = d;
            if (d <= 1) links.emplace(d, std::min(i,k), std::max(i,k));
        }
    }
    return groups;
}

struct Verification {
    detail::Support support;
    double quality{};
};

Verification verify(const Cloud& source, const Cloud& target, const KdTree& tree,
                    const Pose& pose, const PpfOptions& o) {
    Verification result;
    std::vector<KdTree::Hit> hit;
    const double radius2 = o.correspondence_m * o.correspondence_m;
    for (const auto& p : source) {
        const V x = pose * detail::eigen(p.position);
        tree.query(detail::vec(x), radius2, 1, hit);
        if (hit.empty()) continue;
        const auto& q = target[hit.front().second];
        const V normal = detail::eigen(q.normal);
        const double cosine = normal.dot(pose.linear() * detail::eigen(p.normal));
        if (cosine < o.normal_cosine) continue;
        result.support.record(hit.front().first, normal.dot(x - detail::eigen(q.position)));
        result.quality += (1 - hit.front().first / radius2) * (.5 + .5 * std::clamp(cosine, -1., 1.));
    }
    result.quality /= static_cast<double>(source.size());
    return result;
}
} // namespace

void detail::validate(const PpfOptions& o) {
    if (!(positive(o.voxel_m) && positive(o.distance_step_m) && positive(o.correspondence_m) &&
          positive(o.cluster_translation_m) && o.cluster_rotation_deg > 0 && o.cluster_rotation_deg <= 180 &&
          o.normal_cosine >= -1 && o.normal_cosine <= 1 && o.min_fitness > 0 && o.min_fitness <= 1 &&
          o.min_scene_coverage > 0 && o.min_scene_coverage <= 1 && o.angle_bins >= 8 && o.angle_bins <= 120 &&
          o.model_budget >= 6 && o.model_budget <= 1024 && o.scene_budget >= 6 && o.scene_budget <= 2048 &&
          o.references >= 2 && o.references <= 96 && o.workers >= 1 && o.workers <= 4))
        throw std::invalid_argument("Invalid PPF geometry or resource budget");
}

std::optional<std::array<double, 4>> point_pair_feature(const Point& first, const Point& second) {
    const auto d = second.position - first.position;
    const double size = length(d), a = length(first.normal), b = length(second.normal);
    if (!(detail::positive(a) && detail::positive(b) && std::isfinite(size)))
        throw std::invalid_argument("PPF requires finite points and nonzero normals");
    if (size == 0) return {};
    return feature(first.normal * (1/a), second.normal * (1/b), d * (1/size), size);
}

struct PpfEstimator::Index {
    struct Entry { unsigned reference; float azimuth; };
    PpfOptions options;
    AngleBins angles;
    Cloud model;
    KdTree model_tree;
    std::vector<M> frames;
    std::unordered_map<std::uint64_t, std::vector<Entry>> buckets;
    std::size_t pair_count{};

    Index(const Cloud& surface, PpfOptions o)
        : options(o), angles(o.angle_bins), model(sampled(surface, o.voxel_m, o.model_budget)), model_tree(model) {
        frames.reserve(model.size());
        for (unsigned i = 0; i < model.size(); ++i) {
            frames.push_back(basis(model[i].normal));
            for (const auto& other : model) {
                const auto p = quantize(model[i], other, frames.back(), o, angles);
                if (p) {
                    buckets[p->key].push_back({i, static_cast<float>(p->azimuth)});
                    ++pair_count;
                }
            }
        }
    }

    void vote(const Cloud& scene, unsigned count, unsigned begin, unsigned end,
              std::vector<std::vector<Peak>>& peaks) const {
        const unsigned bins = options.angle_bins;
#ifdef VE_PARALLEL_KERNELS
        thread_local std::vector<unsigned> votes, last_partner;
        votes.resize(model.size() * bins);
        last_partner.resize(votes.size());
#else
        std::vector<unsigned> votes(model.size() * bins), last_partner(votes.size());
#endif
        for (unsigned r = begin; r < end; ++r) {
            std::fill(votes.begin(), votes.end(), 0);
            std::fill(last_partner.begin(), last_partner.end(), 0);
            const Point& ref = scene[(2 * r + 1) * scene.size() / (2 * count)];
            const M scene_frame = basis(ref.normal);
            for (unsigned j = 0; j < scene.size(); ++j) {
                const auto p = quantize(ref, scene[j], scene_frame, options, angles);
                if (!p)
                    continue;
                const auto bucket = buckets.find(p->key);
                if (bucket == buckets.end())
                    continue;
                for (const auto& e : bucket->second) {
#ifdef VE_PARALLEL_KERNELS
                    const double delta = p->azimuth - e.azimuth;
                    const int rounded = static_cast<int>(delta + (delta >= 0 ? .5 : -.5));
                    const int period = static_cast<int>(bins);
                    const auto roll = static_cast<unsigned>(rounded < 0         ? rounded + period
                                                            : rounded >= period ? rounded - period
                                                                                : rounded);
#else
                    const auto roll =
                        static_cast<unsigned>(std::lround(p->azimuth - e.azimuth) + bins) % bins;
#endif
                    const auto id = e.reference * bins + roll;
                    if (last_partner[id] != j + 1) {
                        ++votes[id];
                        last_partner[id] = j + 1;
                    }
                }
            }
            auto& local = peaks[r];
            local.reserve(peaks_per_reference);
            for (unsigned top = 0; top < peaks_per_reference; ++top) {
                const auto best = std::max_element(votes.begin(), votes.end());
                if (best == votes.end() || *best < 3) break;
                const unsigned id = static_cast<unsigned>(best - votes.begin()), m = id / bins, roll = id % bins;
                const M rotation = scene_frame * Eigen::AngleAxisd(2*pi*roll/bins, V::UnitX())
                                   * frames[m].transpose();
                local.push_back({detail::eigen(ref.position) - rotation * detail::eigen(model[m].position),
                                 Eigen::Quaterniond(rotation).normalized(), *best, r});
                for (unsigned shift = 0; shift <= 2; ++shift) {
                    votes[m*bins + (roll + shift) % bins] = 0;
                    votes[m*bins + (roll + bins - shift) % bins] = 0;
                }
            }
        }
    }
};

PpfEstimator::PpfEstimator(const Cloud& model, PpfOptions options) {
    detail::validate(options);
    index_ = std::make_shared<Index>(model, options);
}

std::size_t PpfEstimator::indexed_pairs() const { return index_->pair_count; }

std::vector<PpfCandidate> PpfEstimator::candidates(const Cloud& input) const {
    unsigned tested{};
    return search(input, tested);
}

std::vector<PpfCandidate> PpfEstimator::search(const Cloud& input, unsigned& tested) const {
    const auto& idx = *index_;
    const auto& o = idx.options;
    const auto scene = sampled(input, o.voxel_m, o.scene_budget);
    if (scene.size() < 6 || idx.model.size() < 6 || !idx.pair_count) return {};
    const auto count = std::min(static_cast<unsigned>(scene.size()), o.references);
    tested = count;
    const auto workers = std::min(o.workers, count);
    std::vector<std::vector<Peak>> per_reference(count);
    const auto run = [&](unsigned worker) {
        idx.vote(scene, count, worker * count / workers, (worker + 1) * count / workers, per_reference);
    };
#ifdef VE_PARALLEL_KERNELS
    parallel_blocks(workers, run);
#else
    std::vector<std::future<void>> jobs;
    for (unsigned worker = 1; worker < workers; ++worker)
        jobs.emplace_back(std::async(std::launch::async, run, worker));
    run(0);
    for (auto& job : jobs)
        job.get();
#endif
    std::vector<Peak> peaks;
    peaks.reserve(count * peaks_per_reference);
    for (const auto& local : per_reference) peaks.insert(peaks.end(), local.begin(), local.end());
    const KdTree tree(scene);
    std::vector<PpfCandidate> candidates;
    for (auto& group : cluster(peaks, o)) {
        if (group.size() < 2) continue;
        std::sort(group.begin(), group.end(), [&](unsigned i, unsigned j) {
            return peaks[i].votes != peaks[j].votes ? peaks[i].votes > peaks[j].votes : i < j;
        });
        const auto anchor = peaks[group.front()].rotation;
        std::vector<bool> used(count);
        V t = V::Zero();
        Eigen::Vector4d q = Eigen::Vector4d::Zero();
        PpfCandidate c;
        for (auto id : group) {
            const auto& p = peaks[id];
            if (used[p.reference]) continue;
            used[p.reference] = true;
            ++c.references;
            c.votes += p.votes;
            t += p.votes * p.translation;
            q += (p.rotation.dot(anchor) < 0 ? -1. : 1.) * p.votes * p.rotation.coeffs();
        }
        if (c.references < 2) continue;
        Pose pose = Pose::Identity();
        pose.translation() = t / c.votes;
        pose.linear() = Eigen::Quaterniond(q.normalized()).toRotationMatrix();
        const auto forward = verify(idx.model, scene, tree, pose, o);
        forward.support.report(c.registration, idx.model.size());
        if (c.registration.inliers < 6 || c.registration.fitness < o.min_fitness) continue;
        const auto reverse = verify(scene, idx.model, idx.model_tree, pose.inverse(), o);
        c.scene_coverage = static_cast<double>(reverse.support.count) / static_cast<double>(scene.size());
        if (reverse.support.count < 6 || c.scene_coverage < o.min_scene_coverage) continue;
        c.score = std::sqrt(forward.quality * reverse.quality) * (1. + static_cast<double>(c.references)/count);
        c.registration.status = Status::consensus;
        c.registration.camera_from_object = pose;
        c.registration.iterations = count;
        candidates.push_back(c);
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return std::tie(a.score, a.votes) > std::tie(b.score, b.votes);
    });
    return candidates;
}

Registration PpfEstimator::estimate(const Cloud& scene) const {
    unsigned tested{};
    const auto ranked = search(scene, tested);
    if (!ranked.empty()) return ranked.front().registration;
    Registration result;
    result.model_points = index_->model.size();
    result.iterations = tested;
    if (tested) result.status = Status::no_consensus;
    else if (scene.size() >= 6 && result.model_points >= 6 && !index_->pair_count) result.status = Status::degenerate;
    return result;
}
} // namespace vision_engine::pose
