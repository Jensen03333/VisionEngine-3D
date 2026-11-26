#pragma once

#include "vision_engine/core/frame_context.hpp"
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>

namespace vision_engine::calib {
using Pose = Eigen::Isometry3d;

enum class Mount { eye_in_hand, eye_to_hand };
enum class Method { tsai_lenz, daniilidis };

struct Observation {
    Pose base_from_tcp;
    Pose camera_from_target;
};

struct HandEyeResult {
    Pose extrinsic; // gripper_from_camera (eye in hand) or base_from_camera (eye to hand)
    std::size_t motions;
    double excitation_ratio; // min / max singular value of the translation design
};

void check_pose(const Pose& pose);
Pose pose_from_row_major(const std::array<double, 16>& values);
HandEyeResult calibrate_hand_eye(const std::vector<Observation>& captures, Mount mount, Method method);
Pose base_from_camera(Mount mount, const Pose& extrinsic, const Pose& base_from_tcp);
Pose base_from_object(Mount mount, const Pose& extrinsic, const Pose& base_from_tcp,
                      const Pose& camera_from_object);
Pose closure(const Observation& capture, Mount mount, const Pose& extrinsic);
Pose mean_pose(const std::vector<Pose>& poses);
double rotation_error_deg(const Pose& a, const Pose& b);

struct Board {
    int columns, rows; // inner corners
    double square_m;
    std::vector<cv::Point3f> points() const;
};

struct CornerView {
    std::string id;
    std::vector<cv::Point2f> pixels;
};

struct Lens {
    CameraIntrinsics intrinsics;
    std::array<double, 5> distortion; // k1,k2,p1,p2,k3
    void validate() const;
};

struct ViewFit {
    Pose camera_from_target;
    std::vector<cv::Point2f> projected;
    double mean_px, rms_px, max_px;
};

struct RobotImage {
    Pose base_from_tcp;
    CornerView observation;
};

struct PixelRefinement {
    Pose extrinsic, anchor;
    double initial_rms_px, final_rms_px;
    int accepted_steps;
};

PixelRefinement refine_hand_eye_pixels(const Lens& lens, const Board& board, Mount mount,
                                       const std::vector<RobotImage>& training, const Pose& initial_extrinsic,
                                       const Pose& initial_anchor);
double robot_reprojection_rms(const Lens& lens, const Board& board, Mount mount,
                              const std::vector<RobotImage>& captures, const Pose& extrinsic,
                              const Pose& anchor);

struct CameraFit {
    Lens lens;
    CameraIntrinsics initialization;
    std::vector<ViewFit> views;
    double mean_px, rms_px;
};

std::vector<cv::Point2f> detect_checkerboard(const cv::Mat& image, const Board& board);
CameraFit calibrate_camera(cv::Size size, const Board& board, const std::vector<CornerView>& views);
ViewFit evaluate_view(const Lens& lens, const Board& board, const CornerView& view);

class UndistortionMap {
  public:
    explicit UndistortionMap(const Lens& lens);
    cv::Mat apply(const cv::Mat& image) const;
    cv::Point2f source_pixel(int output_x, int output_y) const;

  private:
    cv::Mat x_, y_;
};
} // namespace vision_engine::calib
