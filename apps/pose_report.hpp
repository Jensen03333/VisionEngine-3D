#pragma once
#include "vision_engine/pose/registration.hpp"
#include <ostream>

namespace pose_report {
namespace vp = vision_engine::pose;
inline void matrix(std::ostream& out, const vp::Pose& p) {
    out << '[';
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out << (r || c ? "," : "") << p.matrix()(r, c);
    out << ']';
}

inline void number(std::ostream& out, std::optional<double> value) {
    if (value) out << *value;
    else out << "null";
}

inline void registration(std::ostream& out, const vp::Registration& r, double elapsed_ms,
                         const std::optional<vp::PoseError>& error) {
    out << "{\"status\":\"" << vp::name(r.status) << "\",\"elapsed_ms\":" << elapsed_ms
        << ",\"iterations\":" << r.iterations << ",\"inliers\":" << r.inliers
        << ",\"model_points\":" << r.model_points << ",\"fitness\":" << r.fitness << ",\"rmse_mm\":";
    number(out, r.rmse_mm);
    out << ",\"plane_rmse_mm\":";
    number(out, r.plane_rmse_mm);
    out << ",\"T_cam_obj\":";
    if (r.camera_from_object) matrix(out, *r.camera_from_object);
    else out << "null";
    out << ",\"error\":";
    if (error) {
        out << "{\"metric\":\"" << (error->metric == vp::DistanceMetric::add ? "ADD" : "ADD-S")
            << "\",\"distance_mm\":" << error->distance_mm << ",\"translation_mm\":" << error->translation_mm
            << ",\"rotation_deg\":" << error->rotation_deg << ",\"below_0_1d\":"
            << (error->below_tenth_diameter ? "true" : "false") << '}';
    } else out << "null";
    out << '}';
}
} // namespace pose_report
