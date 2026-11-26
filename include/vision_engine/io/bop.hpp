#pragma once
#include "vision_engine/core/camera_grabber.hpp"
#include <Eigen/Geometry>
#include "vision_engine/pointcloud/geometry.hpp"
#include <memory>
#include <optional>
#include <string>

namespace vision_engine {
struct ColorImage {
    unsigned width, height;
    ColorFormat format;
    FrameContext::ColorBuffer pixels;
};
ColorImage read_color_png(const std::filesystem::path& path);

struct RigidPose {
    std::array<double, 9> rotation; // row-major, object to camera
    Vec3 translation_m;
};

struct InstanceTruth {
    int object_id;
    RigidPose camera_from_object;
    std::optional<double> visible_fraction;
};

class BopGrabber final : public ICameraGrabber {
  public:
    explicit BopGrabber(std::filesystem::path scene, bool load_annotations = true);
    ~BopGrabber() override;
    FrameContext::Ptr next() override;
    FrameContext::Ptr read(int frame_id) const;
    const std::vector<int>& frame_ids() const noexcept;
    Eigen::Isometry3d world_from_camera(int frame_id) const; // measured BOP camera extrinsics, in metres
    std::vector<InstanceTruth> annotations(int frame_id) const;
    Mask visible_mask(const FrameContext& frame, std::size_t instance_index) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::size_t cursor_{};
};

enum class Symmetry { asymmetric, discrete, continuous };

struct ObjectModel {
    int id{};
    std::filesystem::path cad_path;
    double scale_to_m{}, diameter_m{};
    Vec3 bounds_min_m{}, bounds_size_m{};
    Symmetry symmetry{};
    std::vector<std::array<double, 16>> discrete_transforms;
    Vec3 axis{}, offset_m{};
};

struct Mesh {
    std::vector<Vec3> vertices_m;
    std::vector<std::array<std::uint32_t, 3>> triangles;
};

std::vector<ObjectModel> load_objects(const std::filesystem::path& yaml);
Mesh read_mesh(const std::filesystem::path& file, double scale_to_m);
} // namespace vision_engine
