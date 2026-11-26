#include "vision_engine/core/buffered_grabber.hpp"
#include "vision_engine/io/bop.hpp"
#include "vision_engine/pointcloud/pipeline.hpp"
#ifdef VE_WITH_GUIDANCE
#include "guidance_replay.hpp"
#endif
#ifdef VE_WITH_POSE
#include "pose_replay.hpp"
#endif
#ifdef VE_WITH_INFERENCE
#include "vision_engine/infer/ort_seg_engine.hpp"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <set>
#include <sstream>

namespace ve = vision_engine;
namespace fs = std::filesystem;

namespace {
struct Args {
    fs::path dataset = "datasets/raw/tless_phase1", scene = "test_primesense/000014", config = "config",
             output = "datasets/generated/phase1";
    std::optional<int> frame, instance;
    bool scene_only{};
#ifdef VE_WITH_GUIDANCE
    bool grasp{};
    guidance::Options guide;
#endif
#ifdef VE_WITH_POSE
    bool estimate_pose{};
    bool use_ppf{};
    std::unique_ptr<PoseReplay> registration;
#endif
#ifdef VE_WITH_INFERENCE
    std::optional<ve::infer::Backend> backend;
    std::optional<fs::path> model_manifest;
    std::unique_ptr<ve::infer::OrtSegEngine> engine;
#endif
};

int id_value(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid numeric ID");
    return std::stoi(value);
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string opt = argv[i];
#ifdef VE_WITH_GUIDANCE
        if (opt == "--grasp") { a.grasp = true; continue; }
#endif
#ifdef VE_WITH_VIZ
        if (opt == "--workbench") { a.grasp=true; a.guide.workbench=true; continue; }
#endif
#ifdef VE_WITH_POSE
        if (opt == "--pose") {
            a.estimate_pose = true;
            continue;
        }
#endif
        if (opt == "--scene-only") {
            a.scene_only = true;
            continue;
        }
        if (i + 1 >= argc)
            throw std::invalid_argument("Missing value for " + opt);
        const std::string value = argv[++i];
        if (opt == "--dataset")
            a.dataset = value;
        else if (opt == "--scene")
            a.scene = value;
        else if (opt == "--config")
            a.config = value;
        else if (opt == "--output")
            a.output = value;
        else if (opt == "--frame")
            a.frame = id_value(value);
        else if (opt == "--instance")
            a.instance = id_value(value);
#ifdef VE_WITH_VIZ
        else if (opt == "--diagnostics") { a.grasp=true; a.guide.diagnostics_dir=value; }
        else if (opt == "--preview-ms") { a.grasp=true; a.guide.workbench=true; a.guide.preview_ms=id_value(value); }
#endif
#ifdef VE_WITH_GUIDANCE
        else if (opt == "--base-camera") a.guide.base_camera=value;
        else if (opt == "--tcp-host") a.guide.host=value;
        else if (opt == "--tcp-port") {
            const int port=id_value(value);
            if (port<1 || port>65535) throw std::invalid_argument("Invalid TCP port");
            a.guide.port=static_cast<unsigned short>(port);
        } else if (opt == "--wire-format") {
            if (value!="ascii" && value!="json") throw std::invalid_argument("Expected json or ascii");
            a.guide.format=value=="json" ? ve::grasp::Format::json : ve::grasp::Format::ascii;
        }
#endif
#ifdef VE_WITH_POSE
        else if (opt == "--pose-engine") {
            if (value != "ppf" && value != "fpfh") throw std::invalid_argument("Expected ppf or fpfh");
            a.use_ppf = value == "ppf";
            a.estimate_pose = true;
        }
#endif
#ifdef VE_WITH_INFERENCE
        else if (opt == "--backend")
            a.backend = ve::infer::parse_backend(value);
        else if (opt == "--model-manifest")
            a.model_manifest = value;
#endif
        else
            throw std::invalid_argument("Unknown option: " + opt);
    }
    if (a.instance && (!a.frame || a.scene_only))
        throw std::invalid_argument("--instance requires --frame and instance masks");
#ifdef VE_WITH_POSE
    if (a.estimate_pose && a.scene_only)
        throw std::invalid_argument("--pose requires instance clouds");
#endif
#ifdef VE_WITH_INFERENCE
    if (a.backend && (a.scene_only || a.instance))
        throw std::invalid_argument("--backend returns predicted instances; incompatible with --scene-only and --instance");
    if (a.model_manifest && !a.backend
#ifdef VE_WITH_GUIDANCE
        && !a.grasp
#endif
    )
        throw std::invalid_argument("--model-manifest requires --backend");
#endif
#ifdef VE_WITH_GUIDANCE
    if (a.guide.host.empty() != (a.guide.port==0)) throw std::invalid_argument("Supply both TCP host and port");
    if (!a.grasp && (a.guide.port || !a.guide.base_camera.empty()))
        throw std::invalid_argument("Guidance options require --grasp");
    if (a.grasp && (a.scene_only || a.instance || (a.estimate_pose && !a.use_ppf)))
        throw std::invalid_argument("Grasp mode uses predicted instances and PPF");
#endif
    return a;
}

std::string six(std::size_t n) {
    std::ostringstream s;
    s << std::setw(6) << std::setfill('0') << n;
    return s.str();
}

void xyz(std::ostream& s, ve::Vec3 v) {
    s << '[' << v.x << ',' << v.y << ',' << v.z << ']';
}

template <class A> void array(std::ostream& s, const A& a) {
    s << '[';
    bool first = true;
    for (const auto& v : a) {
        if (!first)
            s << ',';
        s << v;
        first = false;
    }
    s << ']';
}

void counts(std::ostream& s, const ve::CloudCounts& c) {
    s << "{\"projected\":" << c.projected << ",\"workspace\":" << c.workspace << ",\"voxels\":" << c.voxels
      << ",\"off_plane\":" << c.off_plane << ",\"supported\":" << c.supported << ",\"normals\":" << c.normals
      << "}";
}

const char* instance_status(const ve::InstanceCloud& instance) {
    if (!instance.eroded_pixels)
        return "empty_eroded_mask";
    if (!instance.counts.projected)
        return "no_usable_depth";
    if (!instance.counts.workspace)
        return "outside_workspace";
    if (instance.cloud.empty())
        return "insufficient_neighbors";
    return "ok";
}

void write_flying_mask(const fs::path& path, const ve::DepthResult& depth, const ve::CameraIntrinsics& k) {
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "P5\n" << k.width << ' ' << k.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(depth.rejected_flying.data()),
              static_cast<std::streamsize>(depth.rejected_flying.size()));
    out.close();
}

const char* symmetry(ve::Symmetry s) {
    if (s == ve::Symmetry::discrete)
        return "discrete_symmetric";
    return s == ve::Symmetry::continuous ? "continuous_symmetric" : "asymmetric";
}

void catalog(std::ostream& s, const Args& args) {
    bool first = true;
    for (const auto& m : ve::load_objects(args.config / "objects_meta.yaml")) {
        auto mesh = ve::read_mesh(args.dataset / m.cad_path, m.scale_to_m);
        auto lo = mesh.vertices_m.front(), hi = lo;
        for (auto v : mesh.vertices_m) {
            lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
            hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
        }
        const auto delta = hi - lo - m.bounds_size_m;
        const auto origin = lo - m.bounds_min_m;
        const double discrepancy = std::max({std::abs(delta.x), std::abs(delta.y), std::abs(delta.z),
                                             std::abs(origin.x), std::abs(origin.y), std::abs(origin.z)});
        if (!first)
            s << ',';
        first = false;
        s << "\n{\"id\":" << m.id << ",\"symmetry\":\"" << symmetry(m.symmetry)
          << "\",\"vertices\":" << mesh.vertices_m.size() << ",\"triangles\":" << mesh.triangles.size()
          << ",\"diameter_m\":" << m.diameter_m << ",\"max_aabb_disagreement_m\":" << discrepancy << '}';
    }
}

void process(std::ostream& s, const Args& a, const fs::path& run, const ve::BopGrabber& reader,
             const ve::FrameContext& frame, const ve::CloudOptions& options) {
    const auto& meta = frame.metadata();
    const auto dir = run / six(meta.sequence);
    fs::create_directories(dir);
    const auto scene = ve::process_scene(frame, options);
    ve::write_cloud(dir / "raw.ply", scene.raw_workspace);
    ve::write_cloud(dir / "clean.ply", scene.clean);
    const auto& k = meta.camera;
    write_flying_mask(dir / "flying.pgm", scene.depth, k);
    s << "\n{\"frame_id\":" << meta.sequence << ",\"width\":" << k.width << ",\"height\":" << k.height
      << ",\"has_capture_time\":" << (meta.has_capture_time ? "true" : "false")
      << ",\"meters_per_tick\":" << meta.meters_per_depth_unit << ",\"K\":";
    const auto km = k.matrix();
    array(s, std::array<double, 9>{km.data()[0], km.data()[1], km.data()[2], km.data()[3], km.data()[4],
                                   km.data()[5], km.data()[6], km.data()[7], km.data()[8]});
    s << ",\"invalid\":" << scene.depth.invalid << ",\"flying\":" << scene.depth.flying
      << ",\"raw_workspace\":" << scene.raw_workspace.size() << ",\"counts\":";
    counts(s, scene.counts);
    s << ",\"plane\":{\"inliers\":" << scene.support.inliers;
    if (scene.support.inliers) {
        s << ",\"detected\":true,\"normal\":";
        xyz(s, scene.support.normal);
        s << ",\"offset_m\":" << scene.support.offset_m << ",\"rms_m\":" << scene.support.rms_m;
    } else {
        s << ",\"detected\":false,\"normal\":null,\"offset_m\":null,\"rms_m\":null";
    }
    s << "},\"depth_us\":" << scene.depth_time.count() << ",\"geometry_us\":" << scene.geometry_time.count()
      << ",\"instances\":[";
#ifdef VE_WITH_INFERENCE
    std::optional<bool> reviewed;
    if (a.engine) {
        const auto prediction = a.engine->predict(frame);
        reviewed = prediction.fp32_reviewed;
        for (std::size_t j = 0; j < prediction.instances.size(); ++j) {
            const auto& det = prediction.instances[j];
            const auto cloud = ve::process_instance(frame, scene.depth, det.mask, options);
            const auto stem = "prediction_" + six(j) + "_obj_" + six(static_cast<unsigned>(det.object_id));
            ve::write_cloud(dir / (stem + ".ply"), cloud.cloud);
            std::ofstream mask(dir / (stem + ".pgm"), std::ios::binary);
            mask.exceptions(std::ios::failbit | std::ios::badbit);
            mask << "P5\n" << k.width << ' ' << k.height << "\n1\n";
            mask.write(reinterpret_cast<const char*>(det.mask.data()), static_cast<std::streamsize>(det.mask.size()));
            mask.close();
            if (j) s << ',';
            s << "{\"prediction_index\":" << j << ",\"object_id\":" << det.object_id << ",\"score\":" << det.score
              << ",\"bbox_xyxy\":";
            array(s, det.box);
            s << ",\"mask_pixels\":" << cloud.mask_pixels << ",\"eroded_pixels\":" << cloud.eroded_pixels
              << ",\"status\":\"" << instance_status(cloud) << "\",\"counts\":";
            counts(s, cloud.counts);
#ifdef VE_WITH_POSE
            if (a.registration)
                a.registration->write(s, det.object_id, cloud.cloud);
#endif
            s << '}';
        }
    } else
#endif
    if (!a.scene_only) {
        const auto poses = reader.annotations(static_cast<int>(meta.sequence));
        if (a.instance && static_cast<std::size_t>(*a.instance) >= poses.size())
            throw std::out_of_range("Unknown GT instance index");
        bool first = true;
        for (std::size_t j = 0; j < poses.size(); ++j) {
            if (a.instance && j != static_cast<std::size_t>(*a.instance))
                continue;
            const auto& gt = poses[j];
            const auto cloud =
                ve::process_instance(frame, scene.depth, reader.visible_mask(frame, j), options);
            const auto name =
                "instance_" + six(j) + "_obj_" + six(static_cast<unsigned>(gt.object_id)) + ".ply";
            ve::write_cloud(dir / name, cloud.cloud);
            if (!first)
                s << ',';
            first = false;
            s << "{\"gt_index\":" << j << ",\"object_id\":" << gt.object_id << ",\"visible_fraction\":";
            if (gt.visible_fraction)
                s << *gt.visible_fraction;
            else
                s << "null";
            s << ",\"gt_R_m2c\":";
            array(s, gt.camera_from_object.rotation);
            s << ",\"gt_t_m2c_m\":";
            xyz(s, gt.camera_from_object.translation_m);
            s << ",\"status\":\"" << instance_status(cloud) << "\",\"mask_pixels\":" << cloud.mask_pixels
              << ",\"eroded_pixels\":" << cloud.eroded_pixels << ",\"counts\":";
            counts(s, cloud.counts);
#ifdef VE_WITH_POSE
            if (a.registration)
                a.registration->write(s, gt.object_id, cloud.cloud, &gt.camera_from_object);
#endif
            s << '}';
        }
    }
    s << ']';
#ifdef VE_WITH_INFERENCE
    if (reviewed.has_value())
        s << ",\"mask_source\":\"prediction\",\"fp32_reviewed\":" << (*reviewed ? "true" : "false");
#endif
    s << '}';
    std::cout << "frame=" << meta.sequence << " raw_workspace=" << scene.raw_workspace.size()
              << " flying=" << scene.depth.flying << " plane=" << scene.support.inliers
              << " clean=" << scene.clean.size() << '\n';
}

int run(Args a) {
#ifdef VE_WITH_GUIDANCE
    if (a.grasp) {
        auto& o=a.guide;
        o.dataset=a.dataset; o.scene=a.scene; o.config=a.config; o.output=a.output; o.frame=a.frame;
        o.manifest=a.model_manifest.value_or("models/phase3_model.json");
        o.backend=a.backend.value_or(ve::infer::Backend::cpu);
        return guidance::replay(o);
    }
#endif
    const auto cfg = ve::load_options(a.config / "pipeline_config.yaml");
    const auto scene = a.dataset / a.scene;
#ifdef VE_WITH_POSE
    if (a.estimate_pose)
        a.registration = std::make_unique<PoseReplay>(a.dataset, a.config, a.use_ppf);
#endif
    bool use_labels = !a.scene_only;
#ifdef VE_WITH_INFERENCE
    if (a.backend)
        a.engine = std::make_unique<ve::infer::OrtSegEngine>(a.model_manifest.value_or("models/phase3_model.json"), *a.backend);
    use_labels = use_labels && !a.engine;
#endif
    ve::BopGrabber annotations(scene, use_labels);
    fs::create_directories(a.output);
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path dir;
    unsigned attempt = 0;
    do {
        dir = a.output / ("clouds-" + std::to_string(tick) + "-" + std::to_string(attempt++));
    } while (!fs::create_directory(dir));
    std::ofstream s(dir / "summary.tmp");
    s.exceptions(std::ios::failbit | std::ios::badbit);
    s << std::setprecision(12)
      << "{\"schema\":1,\"coordinate_frame\":\"camera_optical_frame\",\"length_unit\":\"m\","
      << "\"cloud_directory\":\"" << dir.filename().string() << "\",";
#ifdef VE_WITH_POSE
    if (a.registration) a.registration->write_index_summary(s);
#endif
    s << "\"models\":[";
    if (use_labels)
        catalog(s, a);
    s << "],\"frames\":[";
    if (a.frame)
        process(s, a, dir, annotations, *annotations.read(*a.frame), cfg);
    else {
        ve::BufferedGrabber stream(std::make_unique<ve::BopGrabber>(scene, use_labels));
        bool first = true;
        while (auto frame = stream.next()) {
            if (!first)
                s << ',';
            first = false;
            process(s, a, dir, annotations, *frame, cfg);
        }
    }
    s << "]}\n";
    s.close();
    fs::rename(dir / "summary.tmp", a.output / "summary.json");
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "run_vision_pipeline [--dataset BOP_ROOT] [--scene SPLIT/SCENE] [--config DIR] "
                         "[--output DIR] [--frame ID [--instance GT_INDEX]] [--scene-only]"
#ifdef VE_WITH_GUIDANCE
                         " [--grasp [--base-camera FILE] [--tcp-host IP --tcp-port PORT --wire-format json|ascii]]"
#endif
#ifdef VE_WITH_VIZ
                         " [--diagnostics DIR] [--workbench]"
#endif
#ifdef VE_WITH_POSE
                         " [--pose] [--pose-engine fpfh|ppf]"
#endif
#ifdef VE_WITH_INFERENCE
                         " [--backend cpu|cuda-fp32|cuda-fp16|cuda-fp16-checked [--model-manifest FILE]]"
#endif
                         "\n";
            return 0;
        }
        return run(parse(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "run_vision_pipeline: " << e.what() << '\n';
        return 1;
    }
}
