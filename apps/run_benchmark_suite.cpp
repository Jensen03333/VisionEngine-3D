#include "benchmark_scene.hpp"
#include "pose_report.hpp"
#include "vision_engine/core/scoped_profiler.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace ve = vision_engine;
namespace vp = ve::pose;
namespace fs = std::filesystem;
namespace {
using benchmark_scene::rigid;
using benchmark_scene::observation;

void trials(const fs::path& dataset, const fs::path& config) {
    const auto options = vp::load_pose_options(config / "pipeline_config.yaml");
    const auto objects = ve::load_objects(config / "objects_meta.yaml");
    const auto it = std::find_if(objects.begin(), objects.end(), [](const auto& o) { return o.id == 22; });
    if (it == objects.end() || it->symmetry != ve::Symmetry::asymmetric)
        throw std::invalid_argument("Controlled full-rotation trial requires the T-LESS 22 asymmetric CAD");
    const auto mesh = ve::read_mesh(dataset / it->cad_path, it->scale_to_m);
    const auto model = vp::sample_surface(mesh, options.surface_samples, options.coarse.seed);
    std::cout << std::setprecision(17);
    for (const unsigned seed : {37u, 811u, 2027u}) {
        const double phase = static_cast<double>(seed % 11);
        const auto truth = rigid({.31 + .03 * phase, -.49, .7}, .57 + .09 * phase, {.06,-.034,.71});
        const auto drift = rigid({-.3,.63,.31 + .02 * phase}, .12, {.003,-.002,.002});
        const auto initial = truth * drift;
        const auto sample = vp::sample_surface(mesh, options.surface_samples, seed);
        for (unsigned cut : {0u, 35u, 60u}) {
            for (double noise : {0., .35, .8}) {
                const auto c = observation(sample, truth, seed, cut, noise);
                for (auto kernel : {vp::Kernel::huber, vp::Kernel::tukey}) {
                    auto fine = options.fine;
                    fine.kernel = kernel;
                    const vp::RobustIcp solver(fine);
                    ve::ScopedProfiler::Microseconds duration{};
                    vp::Registration result;
                    {
                        const ve::ScopedProfiler timer(duration);
                        result = solver.refine(model, c.scene, initial);
                    }
                    std::optional<vp::PoseError> error;
                    if (result.camera_from_object)
                        error = vp::evaluate_pose(*it, mesh, *result.camera_from_object, truth);
                    std::cout << "{\"object_id\":" << it->id << ",\"seed\":" << seed << ",\"cut_percent\":" << cut
                              << ",\"noise_z_mm\":" << noise << ",\"visible\":" << c.visible
                              << ",\"clutter\":" << c.clutter << ",\"kernel\":\""
                              << (kernel == vp::Kernel::huber ? "huber" : "tukey") << "\",\"truth\":";
                    pose_report::matrix(std::cout, truth);
                    std::cout << ",\"initial\":";
                    pose_report::matrix(std::cout, initial);
                    std::cout << ",\"fine\":";
                    pose_report::registration(std::cout, result, duration.count() / 1000, error);
                    std::cout << "}\n";
                }
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "run_benchmark_suite [--dataset BOP_ROOT] [--config DIR]\n";
            return 0;
        }
        fs::path dataset = "datasets/raw/tless_phase1", config = "config";
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (i + 1 == argc) throw std::invalid_argument("Missing value for " + key);
            if (key == "--dataset") dataset = argv[++i];
            else if (key == "--config") config = argv[++i];
            else throw std::invalid_argument("Unknown option: " + key);
        }
        trials(dataset, config);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "run_benchmark_suite: " << e.what() << '\n';
        return 1;
    }
}
