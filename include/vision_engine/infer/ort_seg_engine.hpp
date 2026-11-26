#pragma once

#include "vision_engine/core/frame_context.hpp"
#include "vision_engine/pointcloud/geometry.hpp"
#include <array>
#include <filesystem>
#include <memory>
#include <string>

namespace vision_engine::infer {
enum class Backend { cpu, cuda_fp32, cuda_fp16, cuda_fp16_checked };
Backend parse_backend(const std::string &name);

struct SegmentationConfig {
    std::vector<int> object_ids;
    float confidence{}, nms_iou{};
    int max_detections{};
    float proposal_confidence = 0.001f; // Phase 3 collected candidates here, then scored the working point.
    float edge_radius_px = 0.5f, score_radius = 1.f / 1024; // Checked deployment loads validation margins.
};

struct Letterbox {
    int width, height, side, resized_width, resized_height, left, top;
    float gain;
};

struct Detection {
    int object_id;
    float score;
    std::array<float, 4> box; // Clipped xyxy, in original image pixels.
    Mask mask;                // Original registered grid, foreground = 1.
};

Letterbox prepare_rgb(const FrameContext::ColorBuffer &pixels, int width, int height, ColorFormat format, int side,
                      std::vector<float> &nchw);

std::vector<Detection> decode_masks(const std::vector<float> &head, int anchors,
                                    const std::vector<float> &prototypes, int channels, int proto_width,
                                    int proto_height, const Letterbox &image, const SegmentationConfig &config,
                                    bool *near_decision_boundary = nullptr);

struct Segmentation {
    std::vector<Detection> instances;
    double preprocess_ms{}, forward_ms{}, decode_ms{};
    bool fp32_reviewed{};
};

// Optional capture of graph I/O, expanded losslessly to float32 for external comparison.
struct TensorCapture {
    std::vector<float> input, head, prototypes;
};

class OrtSegEngine final {
  public:
    explicit OrtSegEngine(const std::filesystem::path &manifest, Backend backend,
                          const std::filesystem::path &profile_prefix = {});
    ~OrtSegEngine();
    OrtSegEngine(const OrtSegEngine &) = delete;
    OrtSegEngine &operator=(const OrtSegEngine &) = delete;
    Segmentation predict(const FrameContext &frame);
    Segmentation predict(const FrameContext::ColorBuffer &pixels, int width, int height, ColorFormat format,
                         TensorCapture *capture = nullptr);
    static std::string runtime_version();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace vision_engine::infer
