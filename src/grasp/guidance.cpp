#include "vision_engine/grasp/guidance.hpp"
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <tuple>

namespace vision_engine::grasp {
namespace {
using RowMatrix = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;
V eigen(Vec3 p) { return {p.x, p.y, p.z}; }
Vec3 vec(const V& p) { return {p.x(), p.y(), p.z()}; }
double unit(double v) { return std::clamp(v, 0., 1.); }
bool positive(double x) { return std::isfinite(x) && x > 0; }

// Intersect a CAD-axis line with the outside faces. Interior cavity walls cannot serve as outer contacts.
struct Contact {
    double position, cosine;
};
std::optional<std::pair<Contact, Contact>> contacts(const Mesh& mesh, const V& line, int axis) {
    const int u = (axis + 1) % 3, v = (axis + 2) % 3;
    std::optional<Contact> lo, hi;
    for (const auto& tri : mesh.triangles) {
        const V a = eigen(mesh.vertices_m.at(tri[0])), b = eigen(mesh.vertices_m.at(tri[1])) - a,
                c = eigen(mesh.vertices_m.at(tri[2])) - a, q = line - a;
        const V n = b.cross(c);
        if (std::abs(n[axis]) < 1e-14)
            continue;
        const double s = (q[u] * c[v] - q[v] * c[u]) / n[axis], t = (b[u] * q[v] - b[v] * q[u]) / n[axis];
        if (s < -1e-9 || t < -1e-9 || s + t > 1 + 1e-9)
            continue;
        const Contact point{a[axis] + s * b[axis] + t * c[axis], n[axis] / n.norm()};
        if (!lo || point.position < lo->position)
            lo = point;
        if (!hi || point.position > hi->position)
            hi = point;
    }
    // Outward-facing normals must lie in opposed 30-degree friction cones.
    if (!lo || lo->cosine > -.866025403784 || hi->cosine < .866025403784)
        return {};
    return std::make_pair(*lo, *hi);
}
} // namespace

void Tool::validate() const {
    for (double x : {finger_m, pad_depth_m, finger_length_m, palm_m, max_opening_m, opening_extra_m,
                     clearance_cap_m, height_range_m})
        if (!positive(x))
            throw std::invalid_argument("Invalid gripper length");
    if (!(tip_beyond_tcp_m >= 0 && tip_beyond_tcp_m < finger_length_m && guard_m >= 0 &&
          guard_m < clearance_cap_m && std::isfinite(approach_m) && approach_m >= 0 &&
          std::isfinite(height_origin_m) && symmetry_steps >= 2 && symmetry_steps <= 360))
        throw std::invalid_argument("Invalid approach or scoring configuration");
    for (double w : weights)
        if (!(std::isfinite(w) && w >= 0))
            throw std::invalid_argument("Invalid score weight");
    if (std::abs(std::accumulate(weights.begin(), weights.end(), 0.) - 1.) > 1e-9)
        throw std::invalid_argument("Score weights must sum to one");
}

Tool load_tool(const std::filesystem::path& file) {
    auto n = YAML::LoadFile(file.string())["grasp"];
    Tool t;
    t.finger_m = n["finger_m"].as<double>();
    t.pad_depth_m = n["pad_depth_m"].as<double>();
    t.finger_length_m = n["finger_length_m"].as<double>();
    t.tip_beyond_tcp_m = n["tip_beyond_tcp_m"].as<double>();
    t.palm_m = n["palm_m"].as<double>();
    t.opening_extra_m = n["opening_extra_m"].as<double>();
    t.max_opening_m = n["max_opening_m"].as<double>();
    t.approach_m = n["approach_m"].as<double>();
    t.guard_m = n["guard_m"].as<double>();
    t.clearance_cap_m = n["clearance_cap_m"].as<double>();
    t.height_origin_m = n["height_origin_m"].as<double>();
    t.height_range_m = n["height_range_m"].as<double>();
    t.symmetry_steps = n["symmetry_steps"].as<unsigned>();
    t.weights = n["weights"].as<std::array<double, 4>>();
    t.validate();
    return t;
}

std::vector<Seed> antipodal_seeds(const ObjectModel& object, const Mesh& mesh, const Tool& tool) {
    tool.validate();
    const V size = eigen(object.bounds_size_m), center = eigen(object.bounds_min_m) + .5 * size;
    std::vector<Seed> seeds;
    for (int x = 0; x < 3; ++x) {
        // Try the centre line first; offset lines admit parts with a bore through the centre.
        for (double shift : {0., -.22, .22}) {
            V origin = center;
            origin[(x + 1) % 3] += shift * size[(x + 1) % 3];
            const auto pair = contacts(mesh, origin, x);
            if (!pair)
                continue;
            const double span = pair->second.position - pair->first.position;
            const double opening = span + tool.opening_extra_m;
            if (span <= 1e-6 || opening > tool.max_opening_m)
                continue;
            origin[x] = .5 * (pair->second.position + pair->first.position);
            for (int z = 0; z < 3; ++z) {
                if (z == x)
                    continue;
                for (double side : {-1., 1.}) {
                    Pose p = Pose::Identity();
                    p.linear().col(0) = V::Unit(x);
                    p.linear().col(2) = side * V::Unit(z);
                    p.linear().col(1) = p.linear().col(2).cross(p.linear().col(0));
                    p.translation() = origin;
                    seeds.push_back({p, opening});
                }
            }
            break;
        }
    }
    return seeds;
}

std::vector<Seed> expand_symmetry(const ObjectModel& object, const std::vector<Seed>& seeds, unsigned steps) {
    std::vector<Pose> sym{Pose::Identity()};
    if (object.symmetry == Symmetry::discrete)
        for (const auto& m : object.discrete_transforms) {
            Pose p(Eigen::Map<const RowMatrix>(m.data()));
            validate_rigid_transform(p);
            sym.push_back(p);
        }
    if (object.symmetry == Symmetry::continuous) {
        const V axis = eigen(object.axis), offset = eigen(object.offset_m);
        if (!(steps >= 2 && steps <= 360 && std::abs(axis.norm() - 1.) < 1e-6 && offset.allFinite()))
            throw std::invalid_argument("Invalid continuous symmetry");
        for (unsigned i = 1; i < steps; ++i) {
            Pose p = Pose::Identity();
            p.linear() =
                Eigen::AngleAxisd(2. * std::acos(-1.) * i / steps, axis.normalized()).toRotationMatrix();
            p.translation() = offset - p.linear() * offset;
            sym.push_back(p);
        }
    }
    std::vector<Seed> out;
    out.reserve(seeds.size() * sym.size());
    for (const auto& seed : seeds) {
        validate_rigid_transform(seed.object_from_tcp);
        if (!positive(seed.opening_m))
            throw std::invalid_argument("Invalid seed opening");
        for (const auto& s : sym) {
            const Pose p = s * seed.object_from_tcp;
            if (std::none_of(out.begin(), out.end(), [&](const Seed& prior) {
                    return std::abs(prior.opening_m - seed.opening_m) < 1e-8 &&
                           (prior.object_from_tcp.matrix() - p.matrix()).cwiseAbs().maxCoeff() < 1e-7;
                }))
                out.push_back({p, seed.opening_m});
        }
    }
    return out;
}

std::array<Box, 3> tool_boxes(const Tool& t, double width, bool swept) {
    t.validate();
    if (!(width > 0 && width <= t.max_opening_m))
        throw std::invalid_argument("Opening exceeds tool stroke");
    const double dz = swept ? .5 * t.approach_m : 0., root = t.tip_beyond_tcp_m - t.finger_length_m;
    const double finger_z = root + .5 * t.finger_length_m - dz, dx = .5 * (width + t.finger_m);
    const V half{.5 * t.finger_m, .5 * t.pad_depth_m, .5 * t.finger_length_m + dz};
    return {Box{{-dx, 0, finger_z}, half}, Box{{dx, 0, finger_z}, half},
            Box{{0, 0, root - .5 * t.palm_m - dz},
                {dx + .5 * t.finger_m, .5 * t.pad_depth_m, .5 * t.palm_m + dz}}};
}

CollisionScene::CollisionScene(const Cloud& points) : points_(points), index_(points) {}

Interference CollisionScene::check(const Pose& cam_tcp, double width, const Tool& t) const {
    validate_rigid_transform(cam_tcp);
    if (empty())
        throw std::invalid_argument("No observed obstacle geometry");
    const auto boxes = tool_boxes(t, width, true);
    V low = V::Constant(std::numeric_limits<double>::infinity()), high = -low;
    for (const auto& box : boxes) {
        const V center = cam_tcp * box.center, bounds = cam_tcp.linear().cwiseAbs() * box.half;
        low = low.cwiseMin(center - bounds);
        high = high.cwiseMax(center + bounds);
    }
    const V pad = V::Constant(t.clearance_cap_m + 1e-12);
    std::vector<std::size_t> ids;
    index_.inside({vec(low - pad), vec(high + pad)}, ids);
    const Pose tcp_cam = cam_tcp.inverse();
    Interference out{0, t.clearance_cap_m};
    const double threshold = (t.guard_m + 1e-12) * (t.guard_m + 1e-12);
    double min2 = t.clearance_cap_m * t.clearance_cap_m;
    for (const auto id : ids) {
        const V p = tcp_cam * eigen(points_[id].position);
        double d2 = std::numeric_limits<double>::infinity();
        for (const auto& box : boxes)
            d2 = std::min(d2, ((p - box.center).cwiseAbs() - box.half).cwiseMax(0.).squaredNorm());
        if (d2 <= threshold)
            ++out.hits;
        min2 = std::min(min2, d2);
    }
    out.clearance_m = std::sqrt(min2);
    return out;
}

Decision rank(const std::vector<Target>& targets, const CollisionScene& scene, const Pose& base_cam,
              const Tool& tool) {
    validate_rigid_transform(base_cam);
    tool.validate();
    Decision result;
    if (scene.empty())
        return result;
    for (const auto& target : targets) {
        validate_rigid_transform(target.camera_from_object);
        if (target.object_id <= 0 ||
            !(target.registration_confidence >= 0 && target.registration_confidence <= 1))
            throw std::invalid_argument("Invalid registration confidence or object ID");
        const Pose base_obj = base_cam * target.camera_from_object;
        for (std::size_t i = 0; i < target.candidates.size(); ++i) {
            const auto& seed = target.candidates[i];
            const Pose cam_tcp = target.camera_from_object * seed.object_from_tcp,
                       base_tcp = base_cam * cam_tcp;
            const auto contact = scene.check(cam_tcp, seed.opening_m, tool);
            const std::array<double, 4> f{
                target.registration_confidence,
                unit((base_obj.translation().z() - tool.height_origin_m) / tool.height_range_m),
                unit(contact.clearance_m / tool.clearance_cap_m), unit(-base_tcp.linear()(2, 2))};
            const double score = std::inner_product(f.begin(), f.end(), tool.weights.begin(), 0.);
            result.ranked.push_back(
                {target.object_id, target.instance, i, base_tcp, seed.opening_m, contact, f, score});
        }
    }
    std::sort(result.ranked.begin(), result.ranked.end(), [](const Candidate& a, const Candidate& b) {
        return std::make_tuple(a.interference.hits != 0, -a.score, a.instance, a.seed, a.object_id) <
               std::make_tuple(b.interference.hits != 0, -b.score, b.instance, b.seed, b.object_id);
    });
    return result;
}

const Candidate* Decision::best() const {
    return ranked.empty() || ranked.front().interference.hits ? nullptr : &ranked.front();
}
} // namespace vision_engine::grasp
