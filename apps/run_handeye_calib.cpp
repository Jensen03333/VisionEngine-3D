#include "vision_engine/calib/calibration.hpp"
#include <opencv2/imgcodecs.hpp>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>

namespace vc = vision_engine::calib;
namespace fs = std::filesystem;

namespace {
using Writer = cv::FileStorage;

YAML::Node load(const fs::path& path) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot open " + path.string());
    return YAML::Load(in);
}

void atomic_bytes(const fs::path& path, const char* bytes, std::size_t size) {
    const auto parent = path.has_parent_path() ? path.parent_path() : fs::current_path();
    fs::create_directories(parent);
    const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path staging;
    unsigned seq = 0;
    do {
        staging = parent / (".calibration-" + std::to_string(tick) + "-" + std::to_string(seq++));
    } while (!fs::create_directory(staging));
    const auto part = staging / "result";
    try {
        std::ofstream dest(part, std::ios::binary);
        dest.exceptions(std::ios::failbit | std::ios::badbit);
        dest.write(bytes, static_cast<std::streamsize>(size));
        dest.close();
        fs::rename(part, path);
        fs::remove(staging);
    } catch (...) {
        std::error_code ec;
        fs::remove(part, ec);
        fs::remove(staging, ec);
        throw;
    }
}

void save(Writer& data, const fs::path& path) {
    const auto text = data.releaseAndGetString();
    atomic_bytes(path, text.data(), text.size());
}

cv::Mat read_image(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open image " + path.string());
    const auto size = in.tellg();
    if (size <= 0 || size > 256 * 1024 * 1024)
        throw std::runtime_error("Invalid image file size");
    std::vector<uchar> data(static_cast<std::size_t>(size));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    auto image = cv::imdecode(data, cv::IMREAD_COLOR);
    if (!in || image.empty())
        throw std::runtime_error("Cannot decode " + path.string());
    return image;
}

void save_image(const fs::path& path, const cv::Mat& im) {
    std::vector<uchar> data;
    if (!cv::imencode(".png", im, data))
        throw std::runtime_error("PNG encoding failed");
    atomic_bytes(path, reinterpret_cast<const char*>(data.data()), data.size());
}

void put_pose(Writer& w, const vc::Pose& p) {
    w << "[:";
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            w << p.matrix()(i, j);
    w << "]";
}

void put_k(Writer& w, const vision_engine::CameraIntrinsics& k) {
    const auto m = k.matrix();
    w << "[:";
    for (int i = 0; i < 9; ++i)
        w << m.data()[i];
    w << "]";
}

void pixels(Writer& w, const std::vector<cv::Point2f>& points) {
    w << "[";
    for (auto p : points)
        w << "[:" << static_cast<double>(p.x) << static_cast<double>(p.y) << "]";
    w << "]";
}

vc::Pose pose(const YAML::Node& n) { return vc::pose_from_row_major(n.as<std::array<double, 16>>()); }

vc::Mount mount_type(const std::string& s) {
    if (s == "eye_in_hand")
        return vc::Mount::eye_in_hand;
    if (s == "eye_to_hand")
        return vc::Mount::eye_to_hand;
    throw std::invalid_argument("Expected eye_in_hand or eye_to_hand");
}

std::string key(vc::Mount m) { return m == vc::Mount::eye_in_hand ? "T_tcp_cam" : "T_base_cam"; }

bool is_fit(const YAML::Node& n) {
    const auto v = n["role"].as<std::string>();
    if (v == "fit")
        return true;
    if (v == "holdout")
        return false;
    throw std::invalid_argument("Expected fit/holdout role");
}

struct Capture {
    vc::CornerView corners;
    bool fit;
    fs::path path;
};

void camera(const fs::path& manifest, const fs::path& out) {
    const auto spec = load(manifest);
    const auto b = spec["board"];
    const vc::Board board{b["columns"].as<int>(), b["rows"].as<int>(), b["square_m"].as<double>()};
    board.points();
    const auto order = spec["positive_board_x"].as<std::string>("detector");
    if (order != "detector" && order != "image_up")
        throw std::invalid_argument("Unknown board orientation convention");
    std::vector<Capture> records;
    std::vector<vc::CornerView> train;
    std::vector<std::string> misses;
    std::set<std::string> ids;
    cv::Size size;
    for (const auto& row : spec["views"]) {
        const auto id = row["id"].as<std::string>();
        if (id.empty() || !ids.insert(id).second)
            throw std::invalid_argument("Duplicate or blank view ID");
        const auto path = manifest.parent_path() / fs::u8path(row["path"].as<std::string>());
        const auto im = read_image(path);
        if (size.empty())
            size = im.size();
        if (im.size() != size)
            throw std::invalid_argument("Mixed raster dimensions");
        auto corners = vc::detect_checkerboard(im, board);
        const bool fit = is_fit(row);
        if (corners.empty()) {
            misses.push_back(id);
            continue;
        }
        if (order == "image_up") {
            const auto along_x = corners[board.columns - 1] - corners.front();
            if (std::abs(along_x.y) < 0.3 * cv::norm(along_x))
                throw std::invalid_argument("Board orientation ambiguous in view " + id);
            if (along_x.y > 0)
                std::reverse(corners.begin(), corners.end());
        }
        records.push_back({{id, std::move(corners)}, fit, path});
        if (fit)
            train.push_back(records.back().corners);
    }
    const auto result = vc::calibrate_camera(size, board, train);
    const vc::UndistortionMap map(result.lens);
    Writer w("camera.json", Writer::WRITE | Writer::MEMORY | Writer::FORMAT_JSON);
    w << "schema" << 1 << "width" << size.width << "height" << size.height << "square_m" << board.square_m
      << "columns" << board.columns << "rows" << board.rows << "positive_board_x" << order << "initial_K";
    put_k(w, result.initialization);
    w << "K";
    put_k(w, result.lens.intrinsics);
    w << "distortion" << "[:";
    for (double d : result.lens.distortion)
        w << d;
    w << "]" << "fit_mean_px" << result.mean_px << "fit_rms_px" << result.rms_px << "missing" << "[";
    for (const auto& id : misses)
        w << id;
    w << "]" << "views" << "[";
    std::size_t fitted = 0, held = 0;
    double mean = 0, rms2 = 0;
    const Capture* preview = &records.front();
    for (const auto& c : records) {
        auto v = c.fit ? result.views[fitted++] : vc::evaluate_view(result.lens, board, c.corners);
        if (!c.fit) {
            if (held == 0)
                preview = &c;
            ++held;
            mean += v.mean_px;
            rms2 += v.rms_px * v.rms_px;
        }
        w << "{" << "id" << c.corners.id << "role" << (c.fit ? "fit" : "holdout") << "T_cam_target";
        put_pose(w, v.camera_from_target);
        w << "mean_px" << v.mean_px << "rms_px" << v.rms_px << "max_px" << v.max_px << "observed_px";
        pixels(w, c.corners.pixels);
        w << "projected_px";
        pixels(w, v.projected);
        w << "}";
    }
    w << "]" << "fit_views" << static_cast<int>(fitted) << "holdout_views" << static_cast<int>(held);
    if (held) {
        w << "holdout_mean_px" << mean / static_cast<double>(held) << "holdout_rms_px"
          << std::sqrt(rms2 / static_cast<double>(held));
    }
    w << "map_samples" << "[";
    for (int iy = 0; iy < 5; ++iy)
        for (int ix = 0; ix < 5; ++ix) {
            const int x = ix * (size.width - 1) / 4, y = iy * (size.height - 1) / 4;
            const auto source = map.source_pixel(x, y);
            w << "[:" << x << y << static_cast<double>(source.x) << static_cast<double>(source.y) << "]";
        }
    w << "]" << "preview_id" << preview->corners.id;
    const auto im = read_image(preview->path);
    // Unique preview assets keep the previous published JSON valid on an interrupted run.
    const auto generation = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto raw = "observed-" + generation + ".png", corrected = "undistorted-" + generation + ".png";
    save_image(out / raw, im);
    save_image(out / corrected, map.apply(im));
    w << "preview_observed" << raw << "preview_undistorted" << corrected;
    save(w, out / "camera.json");
    std::cout << "camera fit=" << fitted << " holdout=" << held << " missing=" << misses.size()
              << " fit_mean_px=" << result.mean_px << " fit_rms_px=" << result.rms_px;
    if (held)
        std::cout << " holdout_mean_px=" << mean / static_cast<double>(held);
    std::cout << '\n';
}

struct RobotRow {
    std::string id;
    vc::Observation poses;
    bool fit;
};

struct Residual {
    int n{};
    double trans2{}, angle2{};

    void add(double t, double a) {
        ++n;
        trans2 += t * t;
        angle2 += a * a;
    }

    void write(Writer& w) const {
        w << "{" << "count" << n;
        if (n)
            w << "translation_rms_mm" << std::sqrt(trans2 / n) << "rotation_rms_deg" << std::sqrt(angle2 / n);
        w << "}";
    }
};

struct PixelInputs {
    vc::Lens lens;
    vc::Board board;
    std::vector<vc::RobotImage> training, holdout;
};

std::optional<PixelInputs> pixel_inputs(const YAML::Node& s, const std::vector<RobotRow>& rows) {
    const auto spec = s["checkerboard"];
    if (!spec)
        return {};
    const auto k = spec["K"].as<std::array<double, 9>>();
    if (k[1] != 0 || k[3] != 0 || k[6] != 0 || k[7] != 0 || k[8] != 1)
        throw std::invalid_argument("Invalid camera matrix");
    PixelInputs p{{{spec["width"].as<unsigned>(), spec["height"].as<unsigned>(), k[0], k[4], k[2], k[5], 0},
                   spec["distortion"].as<std::array<double, 5>>()},
                  {spec["columns"].as<int>(), spec["rows"].as<int>(), spec["square_m"].as<double>()},
                  {},
                  {}};
    const auto count = p.board.points().size();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        vc::CornerView view{rows[i].id, {}};
        const auto observed = s["samples"][i]["observed_px"];
        if (!observed.IsSequence() || observed.size() != count)
            throw std::invalid_argument("Missing measured robot-image corners");
        for (const auto& point : observed) {
            auto xy = point.as<std::array<float, 2>>();
            view.pixels.emplace_back(xy[0], xy[1]);
        }
        (rows[i].fit ? p.training : p.holdout).push_back({rows[i].poses.base_from_tcp, std::move(view)});
    }
    return p;
}

void write_refinement(Writer& w, const PixelInputs& px, vc::Mount mount, const vc::Pose& x,
                      const vc::Pose& anchor) {
    const auto r = vc::refine_hand_eye_pixels(px.lens, px.board, mount, px.training, x, anchor);
    w << "refined" << "{" << key(mount);
    put_pose(w, r.extrinsic);
    w << "anchor";
    put_pose(w, r.anchor);
    w << "accepted_steps" << r.accepted_steps << "initial_robot_rms_px" << r.initial_rms_px
      << "fit_robot_rms_px" << r.final_rms_px;
    if (!px.holdout.empty())
        w << "holdout_robot_rms_px"
          << vc::robot_reprojection_rms(px.lens, px.board, mount, px.holdout, r.extrinsic, r.anchor);
    w << "}";
}

void solve_session(Writer& w, const YAML::Node& s, bool detailed) {
    const auto name = s["name"].as<std::string>(), mode = s["mount"].as<std::string>();
    const auto mount = mount_type(mode);
    if (s["length_unit"].as<std::string>() != "m")
        throw std::invalid_argument("Expected metre pose translations");
    std::vector<RobotRow> rows;
    std::vector<vc::Observation> training;
    std::set<std::string> ids;
    for (const auto& row : s["samples"]) {
        const auto id = row["id"].as<std::string>();
        if (id.empty() || !ids.insert(id).second)
            throw std::invalid_argument("Duplicate or blank robot observation ID");
        rows.push_back({id, {pose(row["T_base_tcp"]), pose(row["T_cam_target"])}, is_fit(row)});
        if (rows.back().fit)
            training.push_back(rows.back().poses);
    }
    const auto px = pixel_inputs(s, rows);
    w << "{" << "name" << name << "mount" << mode << "methods" << "{";
    for (auto method : {vc::Method::tsai_lenz, vc::Method::daniilidis}) {
        const auto solved = vc::calibrate_hand_eye(training, mount, method);
        std::vector<vc::Pose> anchors;
        for (const auto& t : training)
            anchors.push_back(vc::closure(t, mount, solved.extrinsic));
        const auto fixed = vc::mean_pose(anchors);
        w << (method == vc::Method::tsai_lenz ? "tsai_lenz" : "daniilidis") << "{" << key(mount);
        put_pose(w, solved.extrinsic);
        w << "motion_pairs" << static_cast<int>(solved.motions) << "excitation_ratio"
          << solved.excitation_ratio
          << (mount == vc::Mount::eye_in_hand ? "T_base_target_anchor" : "T_tcp_target_anchor");
        put_pose(w, fixed);
        Residual fit, holdout;
        if (detailed)
            w << "samples" << "[";
        for (const auto& row : rows) {
            const auto p = vc::closure(row.poses, mount, solved.extrinsic);
            const double t = (p.translation() - fixed.translation()).norm() * 1000,
                         a = vc::rotation_error_deg(p, fixed);
            (row.fit ? fit : holdout).add(t, a);
            if (detailed) {
                w << "{" << "id" << row.id << "role" << (row.fit ? "fit" : "holdout") << "translation_mm" << t
                  << "rotation_deg" << a << "T_base_cam";
                put_pose(w, vc::base_from_camera(mount, solved.extrinsic, row.poses.base_from_tcp));
                w << "T_base_target";
                put_pose(w, vc::base_from_object(mount, solved.extrinsic, row.poses.base_from_tcp,
                                                 row.poses.camera_from_target));
                w << "}";
            }
        }
        if (detailed)
            w << "]";
        w << "fit";
        fit.write(w);
        w << "holdout";
        holdout.write(w);
        if (px)
            write_refinement(w, *px, mount, solved.extrinsic, fixed);
        w << "}";
    }
    w << "}" << "}";
}

void handeye(const fs::path& manifest, const fs::path& output, bool detailed) {
    const auto sessions = load(manifest)["sessions"];
    if (!sessions.IsSequence() || !sessions.size())
        throw std::invalid_argument("Expected a nonempty list of hand-eye sessions");
    Writer w("handeye.json", Writer::WRITE | Writer::MEMORY | Writer::FORMAT_JSON);
    w << "schema" << 1 << "length_unit" << "m" << "sessions" << "[";
    for (const auto& s : sessions)
        solve_session(w, s, detailed);
    w << "]";
    save(w, output);
    std::cout << "hand-eye sessions=" << sessions.size() << " methods=2\n";
}

void transform(const fs::path& calibration, const fs::path& input, const fs::path& output) {
    const auto h = load(calibration)["hand_eye"], n = load(input);
    const auto mount = mount_type(h["mount"].as<std::string>());
    if (h["length_unit"].as<std::string>() != "m" || n["length_unit"].as<std::string>() != "m")
        throw std::invalid_argument("Expected metre transforms");
    const auto x = pose(h[key(mount)]), object = pose(n["T_cam_obj"]);
    const auto base_camera =
        mount == vc::Mount::eye_in_hand ? vc::base_from_camera(mount, x, pose(n["T_base_tcp"])) : x;
    Writer w("mapped.json", Writer::WRITE | Writer::MEMORY | Writer::FORMAT_JSON);
    w << "length_unit" << "m" << "from_frame" << "camera_optical_frame" << "to_frame" << "robot_base_frame"
      << "T_base_cam";
    put_pose(w, base_camera);
    w << "T_base_obj";
    put_pose(w, base_camera * object);
    save(w, output);
}
} // namespace

int main(int argc, char** argv) {
    try {
        cv::setNumThreads(2);
        const std::string action = argc > 1 ? argv[1] : "--help";
        if (action == "--help") {
            std::cout << "run_handeye_calib camera VIEWS.yaml OUT_DIR\n"
                         "run_handeye_calib handeye SESSIONS.yaml RESULT.json [--summary]\n"
                         "run_handeye_calib transform CALIBRATION.yaml OBJECT.yaml RESULT.json\n";
            return 0;
        }
        if (action == "camera" && argc == 4)
            camera(fs::u8path(argv[2]), fs::u8path(argv[3]));
        else if (action == "handeye" && (argc == 4 || (argc == 5 && std::string(argv[4]) == "--summary")))
            handeye(fs::u8path(argv[2]), fs::u8path(argv[3]), argc == 4);
        else if (action == "transform" && argc == 5)
            transform(fs::u8path(argv[2]), fs::u8path(argv[3]), fs::u8path(argv[4]));
        else
            throw std::invalid_argument("Unknown command or argument count, see --help");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[error] run_handeye_calib: " << e.what() << '\n';
        return 1;
    }
}
