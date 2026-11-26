#include "vision_engine/viz/diagnostics.hpp"
#include <open3d/geometry/Image.h>
#include <open3d/geometry/PointCloud.h>
#include <open3d/geometry/TriangleMesh.h>
#include <open3d/visualization/visualizer/Visualizer.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace vision_engine::viz {
namespace {
using V = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;
namespace og = open3d::geometry;
namespace ov = open3d::visualization;
using Geometry = std::shared_ptr<const og::Geometry>;
constexpr int width = 1920, height = 1080, panel_w = 894, panel_h = 666;
const cv::Scalar paper(245, 245, 240), ink(42, 43, 31), muted(85, 92, 82), green(98, 239, 67),
    red(71, 65, 255);
const std::array<cv::Scalar, 5> palette{
    {{191, 126, 49}, {60, 134, 255}, {173, 92, 236}, {92, 211, 109}, {199, 191, 72}}};
V eigen(Vec3 p) { return {p.x, p.y, p.z}; }
std::string number(double n, int digits = 2) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(digits) << n;
    return out.str();
}
void label(cv::Mat& page, const std::string& s, int x, int y, double size, const cv::Scalar& c,
           int weight = 1) {
    cv::putText(page, s, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, c, weight, cv::LINE_AA);
}
cv::Mat page(const Input& in, const std::string& title, const std::string& left, const std::string& right) {
    cv::Mat mat(height, width, CV_8UC3, paper);
    label(mat, "VISIONENGINE-3D  /  DIAGNOSTICS", 52, 52, .69, muted, 2);
    label(mat, "FRAME " + std::to_string(in.frame.metadata().sequence) + "   /   " + in.backend, 1450, 52,
          .65, muted, 2);
    label(mat, title, 48, 137, 1.75, ink, 3);
    cv::line(mat, {52, 171}, {1868, 171}, {182, 189, 178}, 1);
    label(mat, left, 52, 218, .85, ink, 2);
    label(mat, right, 974, 218, .85, ink, 2);
    return mat;
}
void panel(cv::Mat& page, const cv::Mat& img, int x) {
    if (img.empty())
        return;
    const double scale = std::min(double(panel_w) / img.cols, double(panel_h) / img.rows);
    cv::Mat view;
    cv::resize(img, view, {}, scale, scale, scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR);
    view.copyTo(
        page(cv::Rect(x + (panel_w - view.cols) / 2, 241 + (panel_h - view.rows) / 2, view.cols, view.rows)));
}
cv::Mat segmentation(const Input& in) {
    auto result = page(in, "Instance segmentation", "Sensor RGB", "Predicted instance masks");
    const auto& meta = in.frame.metadata();
    const bool gray = meta.color_format == ColorFormat::gray8;
    cv::Mat raw(static_cast<int>(meta.camera.height), static_cast<int>(meta.camera.width),
                gray ? CV_8UC1 : CV_8UC3, const_cast<std::uint8_t*>(in.frame.color().data()));
    cv::Mat rgb;
    cv::cvtColor(raw, rgb, gray ? cv::COLOR_GRAY2BGR : cv::COLOR_RGB2BGR);
    cv::Mat overlay = rgb.clone();
    for (std::size_t i = 0; i < in.prediction.instances.size(); ++i) {
        const auto& det = in.prediction.instances[i];
        const auto c = palette[i % palette.size()];
        cv::Mat mask(rgb.size(), CV_8UC1, const_cast<std::uint8_t*>(det.mask.data()));
        cv::Mat tint = overlay.clone();
        tint.setTo(c, mask);
        cv::addWeighted(overlay, .52, tint, .48, 0, overlay);
        const auto& b = det.box;
        cv::rectangle(overlay, cv::Point(cvRound(b[0]), cvRound(b[1])),
                      cv::Point(cvRound(b[2]), cvRound(b[3])), c, 2);
        const int y = std::max(19, cvRound(b[1])),
                  x = std::clamp(cvRound(b[0]), 0, std::max(0, overlay.cols - 118));
        cv::rectangle(overlay, {x, y - 18}, {x + 116, y}, c, -1);
        label(overlay, "ID " + std::to_string(det.object_id) + "  " + number(det.score), x + 3, y - 4, .47,
              {16, 23, 19}, 1);
    }
    panel(result, rgb, 52);
    panel(result, overlay, 974);
    label(result, std::to_string(rgb.cols) + " x " + std::to_string(rgb.rows) + " px  |  aligned RGB-D", 52,
          964, .75, muted);
    label(result,
          std::to_string(in.prediction.instances.size()) + " instances  |  forward " +
              number(in.prediction.forward_ms) + " ms",
          974, 964, .75, ink, 2);
    label(result,
          "Preprocess " + number(in.prediction.preprocess_ms) + " ms    /    decode " +
              number(in.prediction.decode_ms) + " ms",
          974, 1012, .63, muted);
    return result;
}

struct View {
    ov::Visualizer visualizer;
    View() {
        if (!visualizer.CreateVisualizerWindow("VisionEngine offscreen", panel_w, panel_h, 0, 0, false))
            throw std::runtime_error("Open3D could not create an OpenGL context");
        auto& options = visualizer.GetRenderOption();
        options.background_color_ = {.067, .095, .11};
        options.light_on_ = false;
        options.mesh_show_back_face_ = true;
        options.point_size_ = 3.;
    }
    ~View() { visualizer.DestroyVisualizerWindow(); }
    void add(const Geometry& g) {
        if (!visualizer.AddGeometry(g, false))
            throw std::runtime_error("Open3D rejected diagnostic geometry");
    }
    void camera(const V& focus, double radius, double yaw, double pitch, double magnification) {
        // A virtual pinhole camera in optical coordinates gives all panels the same physical scale.
        const V direction{std::sin(yaw) * std::cos(pitch), -std::sin(pitch),
                          -std::cos(yaw) * std::cos(pitch)};
        const V right = V::UnitY().cross(-direction).normalized(), down = (-direction).cross(right);
        Eigen::Matrix3d rotation;
        rotation.row(0) = right.transpose();
        rotation.row(1) = down.transpose();
        rotation.row(2) = (-direction).transpose();
        const V eye = focus + direction * (radius * 2.7 / magnification);
        open3d::camera::PinholeCameraParameters cam;
        const double focal = .87 * panel_h;
        cam.intrinsic_.SetIntrinsics(panel_w, panel_h, focal, focal, (panel_w - 1) * .5, (panel_h - 1) * .5);
        cam.extrinsic_.setIdentity();
        cam.extrinsic_.topLeftCorner<3, 3>() = rotation;
        cam.extrinsic_.topRightCorner<3, 1>() = -rotation * eye;
        auto& control = visualizer.GetViewControl();
        visualizer.ResetViewPoint(true);
        control.SetConstantZNear(.002);
        control.SetConstantZFar(4.);
        if (!control.ConvertFromPinholeCameraParameters(cam, true))
            throw std::runtime_error("Invalid diagnostic camera");
    }
    cv::Mat capture() {
        visualizer.PollEvents();
        const auto image = visualizer.CaptureScreenFloatBuffer(true);
        if (!visualizer.GetViewControl().GetMVPMatrix().allFinite())
            throw std::runtime_error("Nonfinite Open3D projection matrix");
        if (!image || image->width_ != panel_w || image->height_ != panel_h)
            throw std::runtime_error("Open3D capture failed");
        cv::Mat rgb(panel_h, panel_w, CV_32FC3, image->data_.data()), bytes, bgr;
        rgb.convertTo(bytes, CV_8UC3, 255);
        cv::cvtColor(bytes, bgr, cv::COLOR_RGB2BGR);
        return bgr;
    }
    cv::Point project(const V& p) {
        const Eigen::Vector4f clip =
            visualizer.GetViewControl().GetMVPMatrix() * p.homogeneous().cast<float>();
        if (clip.w() <= 0)
            return {-10000, -10000};
        return {cvRound((clip.x() / clip.w() + 1) * .5 * panel_w),
                cvRound((1 - clip.y() / clip.w()) * .5 * panel_h)};
    }
};

std::shared_ptr<og::TriangleMesh> cad(const Fit& f) {
    auto m = std::make_shared<og::TriangleMesh>();
    m->vertices_.reserve(f.mesh.vertices_m.size());
    for (auto v : f.mesh.vertices_m)
        m->vertices_.push_back(f.camera_from_object * eigen(v));
    for (const auto& tri : f.mesh.triangles)
        m->triangles_.emplace_back(static_cast<int>(tri[0]), static_cast<int>(tri[1]),
                                   static_cast<int>(tri[2]));
    m->ComputeVertexNormals();
    for (const auto& n : m->vertex_normals_)
        m->vertex_colors_.push_back(V{.41, .79, .79} * (.55 + .45 * std::abs(n.dot(V{-.3, -.4, -.866}))));
    return m;
}

std::shared_ptr<og::PointCloud> scene_points(const Input& in) {
    auto cloud = std::make_shared<og::PointCloud>();
    cloud->points_.reserve(in.obstacles.size());
    cloud->colors_.reserve(cloud->points_.capacity());
    for (std::size_t i = 0; i < in.obstacles.size(); ++i) {
        const auto& p = in.obstacles[i];
        if (p.position.z < .30 || p.position.z > 1.30)
            continue;
        cloud->points_.push_back(eigen(p.position));
        cloud->colors_.emplace_back(p.rgb[0] / 255., p.rgb[1] / 255., p.rgb[2] / 255.);
    }
    return cloud;
}

void axes(View& view, cv::Mat& img, const Pose& pose, double size) {
    const std::array<cv::Scalar, 3> colors{{{100, 100, 255}, {110, 230, 100}, {255, 158, 80}}};
    for (int i = 0; i < 3; ++i)
        cv::arrowedLine(img, view.project(pose.translation()), view.project(pose * (size * V::Unit(i))),
                        colors[i], 2, cv::LINE_AA);
}
void wire(View& view, cv::Mat& img, const Input& in, const grasp::Candidate& c, const cv::Scalar& color) {
    const Pose cam_tcp = in.base_from_camera.inverse() * c.base_from_tcp;
    for (const auto& b : grasp::tool_boxes(in.tool, c.opening_m, false)) {
        std::array<cv::Point, 8> projected;
        for (int i = 0; i < 8; ++i) {
            V q = b.center;
            for (int j = 0; j < 3; ++j)
                q[j] += (i & (1 << j) ? 1. : -1.) * b.half[j];
            projected[i] = view.project(cam_tcp * q);
        }
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 3; ++j)
                if (!(i & (1 << j)))
                    cv::line(img, projected[i], projected[i | (1 << j)], color, 3, cv::LINE_AA);
    }
}

struct Orbit {
    double yaw = .55, pitch = .47, zoom = 1.;
};
const Fit* selected(const Input& in) {
    const auto best = in.decision.best();
    if (best)
        for (const auto& fit : in.fits)
            if (fit.instance == best->instance)
                return &fit;
    return in.fits.empty() ? nullptr : &in.fits.front();
}

cv::Mat heatmap(const Input& in, View& view, const Orbit& orbit) {
    auto page_img = page(in, "Registration residuals", "Registered CAD and observed surface",
                         "Nearest CAD sample distance");
    const auto* fit = selected(in);
    if (!fit || fit->observed.empty()) {
        label(page_img, "No converged instance", 52, 390, 1., muted);
        return page_img;
    }
    const auto residuals = residuals_mm(*fit);
    auto observed = std::make_shared<og::PointCloud>();
    auto heat = std::make_shared<og::PointCloud>();
    for (std::size_t i = 0; i < residuals.size(); ++i) {
        observed->points_.push_back(eigen(fit->observed[i].position));
        const auto color = heat_color(residuals[i]);
        heat->colors_.emplace_back(color[0] / 255., color[1] / 255., color[2] / 255.);
    }
    heat->points_ = observed->points_;
    observed->PaintUniformColor({.93, .73, .44});
    const V center = heat->GetCenter();
    const double radius = std::max(.015, (heat->GetMaxBound() - heat->GetMinBound()).norm() * .285);
    view.visualizer.ClearGeometries();
    view.add(cad(*fit));
    view.add(observed);
    view.camera(center, radius, orbit.yaw, orbit.pitch, orbit.zoom);
    view.visualizer.GetRenderOption().point_size_ = 4.;
    auto aligned = view.capture();
    axes(view, aligned, fit->camera_from_object, .016);
    panel(page_img, aligned, 52);
    view.visualizer.ClearGeometries();
    view.add(heat);
    view.camera(center, radius, orbit.yaw, orbit.pitch, orbit.zoom);
    view.visualizer.GetRenderOption().point_size_ = 8.;
    panel(page_img, view.capture(), 974);
    const double mean = std::accumulate(residuals.begin(), residuals.end(), 0.) / residuals.size();
    auto sorted = residuals;
    std::sort(sorted.begin(), sorted.end());
    label(page_img,
          "ID " + std::to_string(in.prediction.instances[fit->instance].object_id) + "  |  " +
              std::to_string(residuals.size()) + " observed points  |  mean " + number(mean) + " mm",
          52, 964, .72, ink, 2);
    label(page_img, "Gold: observed surface    /    Teal: fitted CAD mesh", 52, 1014, .61, muted);
    for (int x = 0; x < 580; ++x) {
        const auto rgb = heat_color(3. * x / 579);
        cv::line(page_img, {974 + x, 944}, {974 + x, 964}, {double(rgb[2]), double(rgb[1]), double(rgb[0])});
    }
    label(page_img, "0", 974, 999, .60, muted);
    label(page_img, "1 mm", 1152, 999, .60, muted);
    label(page_img, "3+ mm", 1506, 999, .60, muted);
    label(page_img,
          "P95 " + number(sorted[static_cast<std::size_t>(std::ceil(.95 * sorted.size())) - 1]) + " mm", 1620,
          960, .67, ink, 2);
    return page_img;
}

cv::Mat grippers(const Input& in, View& view, const Orbit& orbit) {
    auto result = page(in, "Grasp guidance", "Scene and selected grasp", "Collision-rejected candidate");
    const auto* best = in.decision.best();
    const grasp::Candidate* rejected = nullptr;
    for (const auto& c : in.decision.ranked) {
        if (!c.interference.hits)
            continue;
        if (!rejected || (best && c.instance == best->instance)) {
            rejected = &c;
            if (best && c.instance == best->instance)
                break;
        }
    }
    auto points = scene_points(in);
    if (points->points_.empty()) {
        label(result, "No observed depth", 52, 390, 1., muted);
        return result;
    }
    const auto* focus = selected(in);
    const V center = focus ? V(focus->camera_from_object.translation()) : points->GetCenter();
    const Pose cam_base = in.base_from_camera.inverse();
    for (int i = 0; i < 2; ++i) {
        const auto* candidate = i ? rejected : best;
        if (!candidate) {
            label(result, i ? "No rejected candidate" : "No valid grasp", i ? 974 : 52, 410, .85, muted);
            continue;
        }
        const V pivot = i ? V((cam_base * candidate->base_from_tcp).translation()) : center;
        view.visualizer.ClearGeometries();
        view.add(points);
        view.visualizer.GetRenderOption().point_size_ = 3.;
        view.camera(pivot, i ? .093 : .151, orbit.yaw, orbit.pitch, orbit.zoom);
        const auto raw = view.capture();
        for (const auto& f : in.fits)
            view.add(cad(f));
        auto rendered = view.capture();
        cv::addWeighted(raw, .55, rendered, .45, 0, rendered);
        for (const auto& f : in.fits)
            axes(view, rendered, f.camera_from_object, .018);
        wire(view, rendered, in, *candidate, i ? red : green);
        panel(result, rendered, i ? 974 : 52);
    }
    if (best)
        label(result,
              "CLEAR   ID " + std::to_string(best->object_id) + "   |   opening " +
                  number(best->opening_m * 1000, 1) + " mm   |   margin " +
                  number(best->interference.clearance_m * 1000) + " mm",
              52, 959, .68, ink, 2);
    if (rejected)
        label(result,
              "REJECT   ID " + std::to_string(rejected->object_id) + "   |   " +
                  std::to_string(rejected->interference.hits) + " returns in swept tool",
              974, 959, .68, ink, 2);
    const auto& t = in.stage_ms;
    label(result,
          "RGB-D " + number(t[0], 1) + " ms     PPF " + number(t[1], 1) + " ms     ICP " + number(t[2], 1) +
              " ms     Grasp " + number(t[3], 1) + " ms     Total " + number(t[4], 1) + " ms",
          52, 1020, .67, muted);
    return result;
}
} // namespace

Color heat_color(double mm) {
    if (!(mm >= 0 && std::isfinite(mm)))
        throw std::invalid_argument("Invalid residual");
    const V blue{35, 76, 210}, emerald{28, 196, 124}, hot{247, 56, 49};
    const V color = mm <= 1 ? V(blue + (emerald - blue) * mm)
                            : V(emerald + (hot - emerald) * std::min(1., (mm - 1) / 2.));
    return {static_cast<std::uint8_t>(std::lround(color.x())),
            static_cast<std::uint8_t>(std::lround(color.y())),
            static_cast<std::uint8_t>(std::lround(color.z()))};
}
std::vector<double> residuals_mm(const Fit& fit) {
    validate_rigid_transform(fit.camera_from_object);
    if (fit.cad_samples.empty())
        throw std::invalid_argument("Empty reference surface");
    KdTree tree(fit.cad_samples);
    const auto inverse = fit.camera_from_object.inverse();
    std::vector<double> out;
    out.reserve(fit.observed.size());
    std::vector<KdTree::Hit> hit;
    for (const auto& p : fit.observed) {
        const V q = inverse * eigen(p.position);
        tree.query({q.x(), q.y(), q.z()}, std::numeric_limits<double>::infinity(), 1, hit);
        out.push_back(1000. * std::sqrt(hit.front().first));
    }
    return out;
}

void diagnostics(const Input& in, const std::filesystem::path& output, bool interactive, int preview_ms) {
    std::filesystem::create_directories(output);
    View view;
    Orbit orbit;
    std::array<cv::Mat, 3> panels{segmentation(in), heatmap(in, view, orbit), grippers(in, view, orbit)};
    const std::array<const char*, 3> names{"segmentation.png", "residuals.png", "guidance.png"};
    for (std::size_t i = 0; i < names.size(); ++i)
        if (!cv::imwrite((output / names[i]).string(), panels[i]))
            throw std::runtime_error("PNG export failed");
    if (!interactive)
        return;
    const std::string window = "VisionEngine | 0 overview  1-3 focus  A/D W/S orbit  +/- zoom  Esc close";
    cv::namedWindow(window, cv::WINDOW_NORMAL);
    cv::resizeWindow(window, 1280, 720);
    int mode = 0;
    const auto start = std::chrono::steady_clock::now();
    for (;;) {
        if (mode)
            cv::imshow(window, panels[mode - 1]);
        else {
            cv::Mat dashboard(height, width, CV_8UC3, paper);
            for (int i = 0; i < 3; ++i) {
                cv::Mat half;
                cv::resize(panels[i], half, {width / 2, height / 2}, 0, 0, cv::INTER_AREA);
                half.copyTo(
                    dashboard(cv::Rect((i % 2) * width / 2, (i / 2) * height / 2, width / 2, height / 2)));
            }
            label(dashboard, "Guidance output", 1008, 660, 1.1, ink, 2);
            label(dashboard, in.decision.best() ? "Observed path clear" : "No valid grasp", 1008, 744, .9,
                  muted);
            label(dashboard, "1-3   Focus view       A/D W/S   Orbit", 1008, 866, .7, muted);
            label(dashboard, "+/-   Zoom              0   Overview", 1008, 922, .7, muted);
            cv::imshow(window, dashboard);
        }
        const int key = cv::waitKey(40);
        if (key == 27 || cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) < 1)
            break;
        if (preview_ms > 0 &&
            std::chrono::steady_clock::now() - start >= std::chrono::milliseconds(preview_ms))
            break;
        if (key >= '0' && key <= '3') {
            mode = key - '0';
            continue;
        }
        if (key == 'a')
            orbit.yaw -= .15;
        else if (key == 'd')
            orbit.yaw += .15;
        else if (key == 'w')
            orbit.pitch = std::min(1.35, orbit.pitch + .12);
        else if (key == 's')
            orbit.pitch = std::max(-1.35, orbit.pitch - .12);
        else if (key == '+')
            orbit.zoom = std::min(1.8, orbit.zoom * 1.1);
        else if (key == '-')
            orbit.zoom = std::max(.5, orbit.zoom / 1.1);
        else
            continue;
        panels[1] = heatmap(in, view, orbit);
        panels[2] = grippers(in, view, orbit);
    }
    cv::destroyWindow(window);
}
} // namespace vision_engine::viz
