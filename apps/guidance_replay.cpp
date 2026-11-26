#include "guidance_replay.hpp"
#include "pose_report.hpp"
#ifdef VE_WITH_VIZ
#include "vision_engine/viz/diagnostics.hpp"
#endif
#include <yaml-cpp/yaml.h>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace guidance {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}
vg::Pose read_base(const YAML::Node& n, int id) {
    if (n["length_unit"].as<std::string>() != "m")
        throw std::invalid_argument("Expected base transform in metres");
    const auto entry = n["frames"] ? n["frames"][std::to_string(id)] : n;
    const auto m = entry["T_base_cam"].as<std::array<double, 16>>();
    vg::Pose p(Eigen::Map<const Eigen::Matrix<double, 4, 4, Eigen::RowMajor>>(m.data()));
    ve::validate_rigid_transform(p);
    return p;
}
} // namespace

Session::Session(const Options& o)
    : engine_(o.manifest, o.backend), models_(o.dataset, o.config, true),
      cloud_(ve::load_options(o.config / "pipeline_config.yaml")),
      tool_(vg::load_tool(o.config / "pipeline_config.yaml")) {
    for (const auto& [id, object] : models_.catalog())
        seeds_[id] = vg::expand_symmetry(object, vg::antipodal_seeds(object, models_.mesh(id), tool_),
                                         tool_.symmetry_steps);
}

Frame Session::process(const ve::FrameContext& frame, const vg::Pose& base_cam) {
    const auto start = Clock::now();
    Frame result;
    result.prediction = engine_.predict(frame);
    const auto depth_start = Clock::now();
    const auto raw = ve::metric_depth(frame);
    const auto& k = frame.metadata().camera;
    const auto depth = ve::clean_depth(raw, k.width, k.height, cloud_.depth);
    result.depth_ms = elapsed(depth_start);
    const auto cloud_start = Clock::now();
    // Preserve every positive measured return for collision, including the target and the support plane.
    result.obstacles = ve::backproject(frame, raw);
    result.cloud_ms = elapsed(cloud_start);
    std::vector<vg::Target> targets;
    for (std::size_t i = 0; i < result.prediction.instances.size(); ++i) {
        const auto& det = result.prediction.instances[i];
        const auto begin = Clock::now();
        auto points = ve::process_instance(frame, depth, det.mask, cloud_);
        result.cloud_ms += elapsed(begin);
        auto estimate = models_.estimate(det.object_id, points.cloud);
        result.ppf_ms += estimate.coarse_ms;
        result.icp_ms += estimate.fine_ms;
        if (estimate.fine && estimate.fine->camera_from_object)
            targets.push_back({det.object_id, i, *estimate.fine->camera_from_object, estimate.fine->fitness,
                               seeds_.at(det.object_id)});
        result.instances.push_back({std::move(points), std::move(estimate)});
    }
    const auto grasp_start = Clock::now();
    if (!targets.empty())
        result.decision = vg::rank(targets, vg::CollisionScene(result.obstacles), base_cam, tool_);
    result.json = vg::packet(result.decision, vg::Format::json);
    result.ascii = vg::packet(result.decision, vg::Format::ascii);
    result.grasp_ms = elapsed(grasp_start);
    result.total_ms = elapsed(start);
    return result;
}

void write(std::ostream& out, const Frame& f, int id, const vg::Pose& base_cam, const char* source) {
    out << std::setprecision(12) << "{\"frame\":" << id << ",\"base_source\":\"" << source
        << "\",\"T_base_cam\":";
    pose_report::matrix(out, base_cam);
    out << ",\"obstacle_points\":" << f.obstacles.size()
        << ",\"ms\":{\"preprocess\":" << f.prediction.preprocess_ms
        << ",\"forward\":" << f.prediction.forward_ms << ",\"decode\":" << f.prediction.decode_ms
        << ",\"depth\":" << f.depth_ms << ",\"cloud\":" << f.cloud_ms << ",\"ppf\":" << f.ppf_ms
        << ",\"icp\":" << f.icp_ms << ",\"grasp\":" << f.grasp_ms << ",\"total\":" << f.total_ms
        << "},\"instances\":[";
    for (std::size_t i = 0; i < f.instances.size(); ++i) {
        if (i)
            out << ',';
        const auto& e = f.instances[i].estimate;
        out << "{\"object_id\":" << f.prediction.instances[i].object_id << ",\"coarse\":";
        pose_report::registration(out, e.coarse, e.coarse_ms, {});
        out << ",\"fine\":";
        if (e.fine)
            pose_report::registration(out, *e.fine, e.fine_ms, {});
        else
            out << "null";
        out << '}';
    }
    out << "],\"candidates\":[";
    for (std::size_t i = 0; i < f.decision.ranked.size(); ++i) {
        const auto& c = f.decision.ranked[i];
        if (i)
            out << ',';
        out << "{\"object_id\":" << c.object_id << ",\"instance\":" << c.instance << ",\"seed\":" << c.seed
            << ",\"hits\":" << c.interference.hits << ",\"clearance_m\":" << c.interference.clearance_m
            << ",\"opening_m\":" << c.opening_m << ",\"score\":" << c.score << ",\"factors\":["
            << c.factors[0] << ',' << c.factors[1] << ',' << c.factors[2] << ',' << c.factors[3]
            << "],\"T_base_tcp\":";
        pose_report::matrix(out, c.base_from_tcp);
        out << '}';
    }
    out << "],\"packet\":" << f.json.substr(0, f.json.size() - 2) << ",\"ascii\":\""
        << f.ascii.substr(0, f.ascii.size() - 2) << "\"}\n";
}

int replay(const Options& o) {
    ve::BopGrabber reader(o.dataset / o.scene, false);
    Session session(o);
    fs::create_directories(o.output);
    const auto temp =
        o.output / ("guidance-" + std::to_string(Clock::now().time_since_epoch().count()) + ".tmp");
    std::ofstream out(temp, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const bool calibrated = !o.base_camera.empty();
    const auto base = calibrated ? YAML::LoadFile(o.base_camera.string()) : YAML::Node();
    try {
        for (int id : o.frame ? std::vector<int>{*o.frame} : reader.frame_ids()) {
            const auto base_cam = calibrated ? read_base(base, id) : reader.world_from_camera(id);
            const auto frame = reader.read(id);
            const auto result = session.process(*frame, base_cam);
            write(out, result, id, base_cam, calibrated ? "calibrated_base" : "bop_world_as_base");
            if (o.port)
                vg::send_tcp(o.host, o.port, o.format == vg::Format::json ? result.json : result.ascii);
#ifdef VE_WITH_VIZ
            if (!o.diagnostics_dir.empty() || o.workbench) {
                std::vector<ve::viz::Fit> fits;
                for (std::size_t i = 0; i < result.instances.size(); ++i) {
                    const auto& instance = result.instances[i];
                    if (!instance.estimate.fine || !instance.estimate.fine->camera_from_object)
                        continue;
                    const auto object = result.prediction.instances[i].object_id;
                    fits.push_back({i, session.models().mesh(object), session.models().surface(object),
                                    instance.points.cloud, *instance.estimate.fine->camera_from_object});
                }
                auto dir = o.diagnostics_dir.empty() ? o.output / "diagnostics" : o.diagnostics_dir;
                if (!o.frame)
                    dir /= std::to_string(id);
                const std::array<const char*, 4> names{"CPU FP32", "CUDA FP32", "CUDA FP16",
                                                       "CUDA FP16 + review"};
                ve::viz::diagnostics({*frame,
                                      result.prediction,
                                      result.obstacles,
                                      fits,
                                      result.decision,
                                      session.tool(),
                                      base_cam,
                                      names.at(static_cast<std::size_t>(o.backend)),
                                      {result.depth_ms + result.cloud_ms, result.ppf_ms, result.icp_ms,
                                       result.grasp_ms, result.total_ms}},
                                     dir, o.workbench, o.preview_ms);
            }
#endif
            std::cout << "frame=" << id << " candidates=" << result.decision.ranked.size() << ' '
                      << result.ascii;
        }
        out.close();
        fs::rename(temp, o.output / "guidance.jsonl");
    } catch (...) {
        std::error_code error;
        out.exceptions(std::ios::goodbit);
        out.close();
        fs::remove(temp, error);
        throw;
    }
    return 0;
}
} // namespace guidance
