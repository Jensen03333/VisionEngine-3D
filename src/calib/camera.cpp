#include "vision_engine/calib/calibration.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>

namespace vision_engine::calib {
void Lens::validate() const {
    const auto& k = intrinsics;
    if (!k.width || !k.height || !(k.fx > 0 && k.fy > 0) || !std::isfinite(k.fx + k.fy + k.cx + k.cy) ||
        k.skew != 0)
        throw std::invalid_argument("Expected zero-skew finite pinhole intrinsics");
    for (double d : distortion)
        if (!std::isfinite(d))
            throw std::invalid_argument("Nonfinite distortion");
}

namespace {
cv::Matx33d intrinsics(const Lens& lens) {
    lens.validate();
    const auto& k = lens.intrinsics;
    return {k.fx, 0, k.cx, 0, k.fy, k.cy, 0, 0, 1};
}

cv::Mat coefficients(const Lens& lens) { return cv::Mat(lens.distortion, true); }

void validate_view(const CornerView& view, std::size_t count) {
    if (view.pixels.size() != count || view.id.empty())
        throw std::invalid_argument("Incomplete checkerboard observation");
    for (auto p : view.pixels)
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            throw std::invalid_argument("Nonfinite corner");
}

cv::Matx33d normalization(const std::vector<cv::Point2d>& pts) {
    cv::Point2d center(0, 0);
    for (const auto& p : pts)
        center += p;
    center *= 1.0 / static_cast<double>(pts.size());
    double radius = 0;
    for (const auto& p : pts)
        radius += cv::norm(p - center);
    radius /= static_cast<double>(pts.size());
    if (radius < 1e-10)
        throw std::invalid_argument("Coincident checkerboard corners");
    const double s = std::sqrt(2.0) / radius;
    return {s, 0, -s * center.x, 0, s, -s * center.y, 0, 0, 1};
}

cv::Matx33d homography(const std::vector<cv::Point2d>& board, const std::vector<cv::Point2d>& image) {
    const auto a = normalization(board), b = normalization(image);
    cv::Mat system = cv::Mat::zeros(static_cast<int>(2 * board.size()), 9, CV_64F);
    for (std::size_t i = 0; i < board.size(); ++i) {
        const auto world = a * cv::Vec3d(board[i].x, board[i].y, 1);
        const auto pixel = b * cv::Vec3d(image[i].x, image[i].y, 1);
        for (int axis = 0; axis < 2; ++axis) {
            double* row = system.ptr<double>(static_cast<int>(2 * i) + axis);
            for (int j = 0; j < 3; ++j) {
                row[3 * axis + j] = world[j];
                row[6 + j] = -pixel[axis] * world[j];
            }
        }
    }
    cv::Mat s, vt;
    cv::SVD::compute(system, s, cv::noArray(), vt);
    if (s.at<double>(7) < 1e-8 * s.at<double>(0))
        throw std::invalid_argument("Degenerate planar homography");
    cv::Matx33d h;
    for (int i = 0; i < 9; ++i)
        h.val[i] = vt.at<double>(8, i);
    h = b.inv() * h * a;
    const double n = cv::norm(h.col(0));
    if (!(n > 1e-12))
        throw std::invalid_argument("Singular homography");
    return h * (1.0 / n);
}

cv::Vec<double, 5> constraint(const cv::Matx33d& h, int i, int j) {
    return {h(0, i) * h(0, j), h(1, i) * h(1, j), h(0, i) * h(2, j) + h(2, i) * h(0, j),
            h(1, i) * h(2, j) + h(2, i) * h(1, j), h(2, i) * h(2, j)};
}

CameraIntrinsics zhang(cv::Size size, const std::vector<cv::Point3f>& points,
                       const std::vector<CornerView>& views) {
    const double s = std::max(size.width, size.height), u0 = (size.width - 1) * 0.5,
                 v0 = (size.height - 1) * 0.5;
    std::vector<cv::Point2d> board;
    for (auto p : points)
        board.emplace_back(p.x, p.y);
    cv::Mat v(static_cast<int>(2 * views.size()), 5, CV_64F);
    std::set<std::string> ids;
    for (std::size_t i = 0; i < views.size(); ++i) {
        validate_view(views[i], points.size());
        if (!ids.insert(views[i].id).second)
            throw std::invalid_argument("Duplicate calibration view");
        std::vector<cv::Point2d> pixels;
        for (auto p : views[i].pixels)
            pixels.emplace_back((p.x - u0) / s, (p.y - v0) / s);
        const auto h = homography(board, pixels);
        const auto orthogonal = constraint(h, 0, 1), equal = constraint(h, 0, 0) - constraint(h, 1, 1);
        for (int j = 0; j < 5; ++j) {
            v.at<double>(static_cast<int>(2 * i), j) = orthogonal[j];
            v.at<double>(static_cast<int>(2 * i + 1), j) = equal[j];
        }
    }
    cv::Mat w, vt;
    cv::SVD::compute(v, w, cv::noArray(), vt);
    if (w.at<double>(3) < 1e-5 * w.at<double>(0))
        throw std::invalid_argument("Insufficient board tilt diversity for Zhang calibration");
    const double* b = vt.ptr<double>(4);
    const double cx = -b[2] / b[0], cy = -b[3] / b[1], lambda = b[4] + b[2] * cx + b[3] * cy;
    const double fx = std::sqrt(lambda / b[0]), fy = std::sqrt(lambda / b[1]);
    if (!std::isfinite(fx + fy + cx + cy) || fx <= 0 || fy <= 0)
        throw std::domain_error("Zhang constraints did not yield physical intrinsics");
    return {static_cast<unsigned>(size.width),
            static_cast<unsigned>(size.height),
            s * fx,
            s * fy,
            s * cx + u0,
            s * cy + v0,
            0};
}

ViewFit score(const std::vector<cv::Point3f>& object, const CornerView& observed, const cv::Mat& r,
              const cv::Mat& t, const cv::Mat& k, const cv::Mat& d) {
    ViewFit fit{Pose::Identity(), {}, 0, 0, 0};
    cv::Mat rotation;
    cv::Rodrigues(r, rotation);
    for (int i = 0; i < 3; ++i) {
        fit.camera_from_target.translation()[i] = t.at<double>(i);
        for (int j = 0; j < 3; ++j)
            fit.camera_from_target.linear()(i, j) = rotation.at<double>(i, j);
    }
    for (auto p : object)
        if ((fit.camera_from_target * Eigen::Vector3d(p.x, p.y, p.z)).z() <= 0)
            throw std::domain_error("Checkerboard is behind the camera");
    cv::projectPoints(object, r, t, k, d, fit.projected);
    for (std::size_t i = 0; i < object.size(); ++i) {
        const double e = cv::norm(fit.projected[i] - observed.pixels[i]);
        fit.mean_px += e;
        fit.rms_px += e * e;
        fit.max_px = std::max(fit.max_px, e);
    }
    const double n = static_cast<double>(object.size());
    fit.mean_px /= n;
    fit.rms_px = std::sqrt(fit.rms_px / n);
    check_pose(fit.camera_from_target);
    return fit;
}
} // namespace

std::vector<cv::Point3f> Board::points() const {
    if (columns < 3 || rows < 3 || columns > 256 || rows > 256 || !(square_m > 0 && std::isfinite(square_m)))
        throw std::invalid_argument("Invalid checkerboard geometry in metres");
    std::vector<cv::Point3f> points;
    points.reserve(static_cast<std::size_t>(columns * rows));
    for (int y = 0; y < rows; ++y)
        for (int x = 0; x < columns; ++x)
            points.emplace_back(static_cast<float>(x * square_m), static_cast<float>(y * square_m), 0.0f);
    return points;
}

std::vector<cv::Point2f> detect_checkerboard(const cv::Mat& image, const Board& board) {
    board.points();
    if (image.empty() || image.depth() != CV_8U)
        throw std::invalid_argument("Checkerboard requires an 8-bit image");
    cv::Mat gray;
    if (image.channels() == 1)
        gray = image;
    else if (image.channels() == 3)
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    else if (image.channels() == 4)
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    else
        throw std::invalid_argument("Unsupported checkerboard color format");
    std::vector<cv::Point2f> corners;
    // The sector-based detector returns subpixel centers directly.
    if (!cv::findChessboardCornersSB(gray, {board.columns, board.rows}, corners,
                                     cv::CALIB_CB_NORMALIZE_IMAGE))
        corners.clear();
    return corners;
}

CameraFit calibrate_camera(cv::Size size, const Board& board, const std::vector<CornerView>& views) {
    if (views.size() < 3 || size.width <= 0 || size.height <= 0)
        throw std::invalid_argument("Camera calibration needs three or more views");
    const auto object = board.points();
    CameraFit fit{};
    fit.initialization = zhang(size, object, views);
    fit.lens.intrinsics = fit.initialization;
    cv::Mat k = cv::Mat(intrinsics(fit.lens)).clone(), d = cv::Mat::zeros(5, 1, CV_64F);
    std::vector<std::vector<cv::Point3f>> objects(views.size(), object);
    std::vector<std::vector<cv::Point2f>> pixels;
    for (const auto& view : views)
        pixels.push_back(view.pixels);
    std::vector<cv::Mat> rotation, translation;
    const double rms = cv::calibrateCamera(objects, pixels, size, k, d, rotation, translation,
                                           cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_USE_QR,
                                           {cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 70, 1e-11});
    if (!std::isfinite(rms))
        throw std::runtime_error("Camera nonlinear fit did not converge");
    auto& c = fit.lens.intrinsics;
    c.fx = k.at<double>(0, 0);
    c.fy = k.at<double>(1, 1);
    c.cx = k.at<double>(0, 2);
    c.cy = k.at<double>(1, 2);
    for (int i = 0; i < 5; ++i)
        fit.lens.distortion[i] = d.at<double>(i);
    intrinsics(fit.lens);
    for (std::size_t i = 0; i < views.size(); ++i) {
        auto result = score(object, views[i], rotation[i], translation[i], k, d);
        fit.mean_px += result.mean_px;
        fit.rms_px += result.rms_px * result.rms_px;
        fit.views.push_back(std::move(result));
    }
    fit.mean_px /= static_cast<double>(views.size());
    fit.rms_px = std::sqrt(fit.rms_px / static_cast<double>(views.size()));
    return fit;
}

ViewFit evaluate_view(const Lens& lens, const Board& board, const CornerView& view) {
    const auto object = board.points();
    validate_view(view, object.size());
    const cv::Mat k(intrinsics(lens)), d = coefficients(lens);
    cv::Mat r, t;
    if (!cv::solvePnP(object, view.pixels, k, d, r, t, false, cv::SOLVEPNP_ITERATIVE))
        throw std::runtime_error("PnP failed");
    return score(object, view, r, t, k, d);
}

UndistortionMap::UndistortionMap(const Lens& lens) {
    const auto k = intrinsics(lens);
    const auto& c = lens.intrinsics;
    cv::initUndistortRectifyMap(k, coefficients(lens), cv::noArray(), k,
                                {static_cast<int>(c.width), static_cast<int>(c.height)}, CV_32FC1, x_, y_);
}

cv::Mat UndistortionMap::apply(const cv::Mat& image) const {
    if (image.empty() || image.size() != x_.size())
        throw std::invalid_argument("Image/map dimensions differ");
    cv::Mat output;
    cv::remap(image, output, x_, y_, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
    return output;
}

cv::Point2f UndistortionMap::source_pixel(int x, int y) const {
    if (x < 0 || y < 0 || x >= x_.cols || y >= x_.rows)
        throw std::out_of_range("Map pixel outside image");
    return {x_.at<float>(y, x), y_.at<float>(y, x)};
}
} // namespace vision_engine::calib
