#include "guidance_replay.hpp"
#include "benchmark_scene.hpp"
#include "pose_report.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace {
namespace ve = vision_engine;
namespace vp = ve::pose;
namespace vg = ve::grasp;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

struct Condition {
    const char* name;
    unsigned cut;
    double noise;
    bool hole, walls;
};
constexpr Condition conditions[] = {{"unoccluded", 0, 0, false, false},
                                    {"heavy_occlusion", 65, .35, false, false},
                                    {"strong_noise", 0, 2., false, false},
                                    {"missing_depth", 0, .35, true, false},
                                    {"bin_corner", 0, .35, false, true}};

void add_walls(ve::Cloud& cloud) {
    auto low = cloud.front().position;
    for (const auto& p : cloud) {
        low.x = std::min(low.x, p.position.x);
        low.y = std::min(low.y, p.position.y);
    }
    low.x -= .001;
    low.y -= .001;
    for (int i = 0; i <= 65; ++i)
        for (int j = 0; j <= 80; ++j) {
            const double d = .002 * i, z = .60 + .002 * j;
            cloud.push_back({{low.x, low.y + d, z}, {}, {}});
            cloud.push_back({{low.x + d, low.y, z}, {}, {}});
        }
}

void spatial(std::ostream& out, const ve::Cloud& points, unsigned seed) {
    const auto start = Clock::now();
    const ve::KdTree tree(points);
    const auto build = ms(start);
    constexpr std::size_t queries = 384;
    std::array<ve::Vec3, queries> probes{};
    for (std::size_t i = 0; i < queries; ++i)
        probes[i] = points[i * points.size() / queries].position + ve::Vec3{.0006, -.0007, .0011};
    std::array<double, queries> brute{}, indexed{};
    const auto b = Clock::now();
    for (std::size_t i = 0; i < queries; ++i) {
        brute[i] = std::numeric_limits<double>::infinity();
        for (const auto& p : points) {
            const auto d = p.position - probes[i];
            brute[i] = std::min(brute[i], ve::dot(d, d));
        }
    }
    const auto brute_ms = ms(b);
    std::vector<ve::KdTree::Hit> hit;
    const auto k = Clock::now();
    for (std::size_t i = 0; i < queries; ++i) {
        tree.query(probes[i], std::numeric_limits<double>::infinity(), 1, hit);
        indexed[i] = hit.at(0).first;
    }
    const auto kd_ms = ms(k);
    if (brute != indexed)
        throw std::runtime_error("KD-tree differs from exhaustive nearest neighbor");
    out << "{\"kind\":\"spatial\",\"seed\":" << seed << ",\"points\":" << points.size()
        << ",\"queries\":" << queries << ",\"build_ms\":" << build << ",\"brute_ms\":" << brute_ms
        << ",\"query_ms\":" << kd_ms << "}\n";
}

void controlled(std::ostream& out, const guidance::Options& o) {
    const auto catalog = ve::load_objects(o.config / "objects_meta.yaml");
    const auto selected =
        std::find_if(catalog.begin(), catalog.end(), [](const auto& m) { return m.id == 22; });
    if (selected == catalog.end())
        throw std::invalid_argument("The controlled benchmark requires T-LESS CAD 22");
    const auto& object = *selected;
    const auto mesh = ve::read_mesh(o.dataset / object.cad_path, object.scale_to_m);
    const auto options = vp::load_pose_options(o.config / "pipeline_config.yaml");
    const auto surface = vp::sample_surface(mesh, options.surface_samples, options.coarse.seed);
    const vp::PpfEstimator ppf(surface, options.ppf);
    const vp::RobustIcp icp(options.fine);
    const auto tool = vg::load_tool(o.config / "pipeline_config.yaml");
    const auto seeds = vg::antipodal_seeds(object, mesh, tool);
    const auto base_cam = ve::BopGrabber(o.dataset / o.scene, false).world_from_camera(2);
    for (unsigned seed : {37u, 811u, 2027u}) {
        const double phase = seed % 11;
        const auto truth =
            benchmark_scene::rigid({.31 + .03 * phase, -.49, .7}, .57 + .09 * phase, {.06, -.034, .71});
        const auto independent = vp::sample_surface(mesh, options.surface_samples, seed);
        for (const auto& condition : conditions) {
            auto cloud =
                benchmark_scene::observation(independent, truth, seed, condition.cut, condition.noise).scene;
            if (condition.hole)
                cloud.erase(std::remove_if(cloud.begin(), cloud.end(),
                                           [](const auto& p) {
                                               return std::abs(p.position.x - .06) < .012 &&
                                                      std::abs(p.position.y + .034) < .022;
                                           }),
                            cloud.end());
            ve::Cloud obstacles = cloud;
            if (condition.walls)
                add_walls(obstacles);
            const auto n = Clock::now();
            const auto normals = ve::oriented_normals(cloud, 18, .012);
            const auto normal_ms = ms(n);
            const auto p = Clock::now();
            const auto coarse = ppf.estimate(cloud);
            const auto ppf_ms = ms(p);
            const auto f = Clock::now();
            vp::Registration fine;
            if (coarse.camera_from_object)
                fine = icp.refine(surface, cloud, *coarse.camera_from_object);
            const auto icp_ms = ms(f);
            vg::Decision decision;
            const auto g = Clock::now();
            if (fine.camera_from_object)
                decision = vg::rank({{22, 0, *fine.camera_from_object, fine.fitness, seeds}},
                                    vg::CollisionScene(obstacles), base_cam, tool);
            const auto grasp_ms = ms(g);
            const auto blocked =
                std::count_if(decision.ranked.begin(), decision.ranked.end(),
                              [](const auto& candidate) { return candidate.interference.hits != 0; });
            out << "{\"kind\":\"controlled\",\"condition\":\"" << condition.name << "\",\"seed\":" << seed
                << ",\"points\":" << cloud.size() << ",\"obstacles\":" << obstacles.size()
                << ",\"pca_normals\":" << normals.size() << ",\"normals_ms\":" << normal_ms
                << ",\"ppf_ms\":" << ppf_ms << ",\"icp_ms\":" << icp_ms << ",\"grasp_ms\":" << grasp_ms
                << ",\"candidates\":" << decision.ranked.size() << ",\"blocked\":" << blocked
                << ",\"estimate\":";
            std::optional<vp::PoseError> error;
            if (fine.camera_from_object)
                error = vp::evaluate_pose(object, mesh, *fine.camera_from_object, truth);
            pose_report::registration(out, fine, icp_ms, error);
            out << "}\n";
        }
        spatial(out, independent, seed);
    }
}

int run(int argc, char** argv) {
    if (argc != 4)
        throw std::invalid_argument("run_optimization_benchmark BACKEND REPEATS RAW.jsonl");
    guidance::Options o;
    o.dataset = "datasets/raw/tless_phase1";
    o.scene = "test_primesense/000014";
    o.config = "config";
    o.manifest = "models/phase3_model.json";
    o.backend = ve::infer::parse_backend(argv[1]);
    const int repeats = std::stoi(argv[2]);
    if (repeats < 1 || repeats > 1000)
        throw std::invalid_argument("Invalid repeats");
    std::ofstream out(argv[3], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(12);
    ve::BopGrabber reader(o.dataset / o.scene, false);
    guidance::Session session(o);
    for (int iteration = -1; iteration < repeats; ++iteration)
        for (int id : reader.frame_ids()) {
            const auto input = reader.read(id);
            const auto base = reader.world_from_camera(id);
            const auto result = session.process(*input, base);
            if (iteration >= 0)
                guidance::write(out, result, id, base, "bop_world_as_base");
        }
    controlled(out, o);
    return 0;
}
} // namespace
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "run_optimization_benchmark: " << e.what() << '\n';
        return 1;
    }
}
