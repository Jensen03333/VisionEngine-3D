#include "pose_replay.hpp"
#include "pose_report.hpp"
#include "vision_engine/core/scoped_profiler.hpp"

namespace ve = vision_engine;
namespace vp = ve::pose;

PoseReplay::Model::Model(ve::Mesh input, const vp::PoseOptions& o, bool use_ppf)
    : mesh(std::move(input)), surface(vp::sample_surface(mesh, o.surface_samples, o.coarse.seed)) {
    if (use_ppf) {
        auto estimator = std::make_unique<vp::PpfEstimator>(surface, o.ppf);
        indexed_pairs = estimator->indexed_pairs();
        coarse = std::move(estimator);
    } else coarse = std::make_unique<vp::FpfhRansacEstimator>(surface, o.coarse);
}

PoseReplay::PoseReplay(const std::filesystem::path& dataset, const std::filesystem::path& config, bool use_ppf)
    : dataset_(dataset), options_(vp::load_pose_options(config / "pipeline_config.yaml")), fine_(options_.fine),
      use_ppf_(use_ppf) {
    for (auto& object : ve::load_objects(config / "objects_meta.yaml"))
        catalog_.emplace(object.id, std::move(object));
    if (use_ppf_) {
        for (const auto& [id, object] : catalog_) {
            ve::ScopedProfiler::Microseconds elapsed{};
            {
                const ve::ScopedProfiler timer(elapsed);
                prepared_.try_emplace(id, ve::read_mesh(dataset_ / object.cad_path, object.scale_to_m), options_, true);
            }
            prepared_.at(id).prepare_ms = elapsed.count()/1000;
        }
    }
}

void PoseReplay::write_index_summary(std::ostream& out) const {
    if (!use_ppf_) return;
    out << "\"ppf_model_indices\":[";
    bool first = true;
    for (const auto& [id, m] : prepared_) {
        if (!first) out << ',';
        out << "{\"object_id\":" << id << ",\"indexed_pairs\":" << m.indexed_pairs
            << ",\"prepare_ms\":" << m.prepare_ms << '}';
        first = false;
    }
    out << "],";
}

PoseReplay::Estimate PoseReplay::estimate(int id, const ve::Cloud& instance) {
    const auto& object = catalog_.at(id);
    auto it = prepared_.find(id);
    ve::ScopedProfiler::Microseconds preparation{}, coarse_time{}, fine_time{};
    if (it == prepared_.end()) {
        const ve::ScopedProfiler timer(preparation);
        it = prepared_.try_emplace(id, ve::read_mesh(dataset_ / object.cad_path, object.scale_to_m), options_, use_ppf_).first;
    }
    const auto& model = it->second;
    vp::Registration coarse;
    std::optional<vp::Registration> fine;
    {
        const ve::ScopedProfiler timer(coarse_time);
        coarse = model.coarse->estimate(instance);
    }
    if (coarse.camera_from_object) {
        const ve::ScopedProfiler timer(fine_time);
        fine = fine_.refine(model.surface, instance, *coarse.camera_from_object);
    }
    return {std::move(coarse), std::move(fine), preparation.count()/1000., coarse_time.count()/1000.,
            fine_time.count()/1000.};
}

void PoseReplay::write(std::ostream& out, int id, const ve::Cloud& instance, const ve::RigidPose* reference) {
    const auto solution = estimate(id, instance);
    const auto evaluation = [&](const vp::Registration& r) -> std::optional<vp::PoseError> {
        if (!reference || !r.camera_from_object)
            return {};
        vp::Pose truth = vp::Pose::Identity();
        truth.linear() = Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(reference->rotation.data());
        const auto t = reference->translation_m;
        truth.translation() = Eigen::Vector3d(t.x, t.y, t.z);
        return vp::evaluate_pose(catalog_.at(id), mesh(id), *r.camera_from_object, truth);
    };
    out << ",\"registration\":{\"engine\":\"" << (use_ppf_ ? "ppf" : "fpfh") << "\",\"model_prepare_ms\":"
        << solution.prepare_ms << ",\"coarse\":";
    pose_report::registration(out, solution.coarse, solution.coarse_ms, evaluation(solution.coarse));
    out << ",\"fine\":";
    if (solution.fine) pose_report::registration(out, *solution.fine, solution.fine_ms, evaluation(*solution.fine));
    else out << "null";
    out << '}';
}
