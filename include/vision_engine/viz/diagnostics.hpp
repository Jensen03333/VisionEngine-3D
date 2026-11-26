#pragma once
#include "vision_engine/grasp/guidance.hpp"
#include "vision_engine/infer/ort_seg_engine.hpp"

namespace vision_engine::viz {
struct Fit {
    std::size_t instance;
    const Mesh& mesh;
    const Cloud& cad_samples;
    const Cloud& observed;
    Eigen::Isometry3d camera_from_object;
};
struct Input {
    const FrameContext& frame;
    const infer::Segmentation& prediction;
    const Cloud& obstacles;
    const std::vector<Fit>& fits;
    const grasp::Decision& decision;
    const grasp::Tool& tool;
    Eigen::Isometry3d base_from_camera;
    std::string backend;
    std::array<double, 5> stage_ms; // depth + instance cloud, PPF, ICP, grasp, wall total
};
// RGB transfer function in millimetres. Distance is observed point to nearest registered CAD sample.
Color heat_color(double mm);
std::vector<double> residuals_mm(const Fit& fit);
void diagnostics(const Input& input, const std::filesystem::path& output, bool interactive,
                 int preview_ms = 0);
} // namespace vision_engine::viz
