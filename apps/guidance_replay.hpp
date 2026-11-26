#pragma once
#include "pose_replay.hpp"
#include "vision_engine/grasp/guidance.hpp"
#include "vision_engine/infer/ort_seg_engine.hpp"
#include "vision_engine/pointcloud/pipeline.hpp"

namespace guidance {
namespace ve = vision_engine;
namespace vg = ve::grasp;
namespace fs = std::filesystem;
struct Options {
    fs::path dataset, scene, config, output, manifest, base_camera;
    std::optional<int> frame;
    ve::infer::Backend backend = ve::infer::Backend::cpu;
    std::string host;
    unsigned short port{};
    vg::Format format = vg::Format::json;
    fs::path diagnostics_dir;
    bool workbench{};
    int preview_ms{};
};
struct Instance {
    ve::InstanceCloud points;
    PoseReplay::Estimate estimate;
};
struct Frame {
    ve::infer::Segmentation prediction;
    ve::Cloud obstacles;
    std::vector<Instance> instances;
    vg::Decision decision;
    double depth_ms{}, cloud_ms{}, ppf_ms{}, icp_ms{}, grasp_ms{}, total_ms{};
    std::string json, ascii;
};
class Session {
  public:
    explicit Session(const Options& options);
    Frame process(const ve::FrameContext& frame, const vg::Pose& base_cam);
    const PoseReplay& models() const { return models_; }
    const vg::Tool& tool() const { return tool_; }

  private:
    ve::infer::OrtSegEngine engine_;
    PoseReplay models_;
    ve::CloudOptions cloud_;
    vg::Tool tool_;
    std::map<int, std::vector<vg::Seed>> seeds_;
};
void write(std::ostream& out, const Frame& frame, int id, const vg::Pose& base_cam, const char* base_source);
int replay(const Options& options);
} // namespace guidance
