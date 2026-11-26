#pragma once
#include "vision_engine/core/rigid_transform.hpp"
#include "vision_engine/io/bop.hpp"
#include "vision_engine/pointcloud/kd_tree.hpp"
#include <optional>

namespace vision_engine::grasp {
using Pose = Eigen::Isometry3d;
using V = Eigen::Vector3d;

struct Tool {
    double finger_m = .006, pad_depth_m = .012, finger_length_m = .060, tip_beyond_tcp_m = .005;
    double palm_m = .015, opening_extra_m = .012, max_opening_m = .110, approach_m = .060;
    double guard_m = .001, clearance_cap_m = .020, height_origin_m = 0., height_range_m = .15;
    unsigned symmetry_steps = 12;
    std::array<double, 4> weights{.35, .15, .30, .20};
    void validate() const;
};
Tool load_tool(const std::filesystem::path& pipeline_yaml);

// +X closes the jaws, +Z runs from the palm toward the part. Opening is the inner gap.
struct Seed {
    Pose object_from_tcp;
    double opening_m;
};
std::vector<Seed> antipodal_seeds(const ObjectModel& object, const Mesh& mesh, const Tool& tool);
std::vector<Seed> expand_symmetry(const ObjectModel& object, const std::vector<Seed>& seeds, unsigned steps);

struct Box {
    V center, half;
}; // TCP-local axes, order: negative finger, positive finger, palm
std::array<Box, 3> tool_boxes(const Tool& tool, double opening_m, bool swept);
struct Interference {
    std::size_t hits{};   // unique measured points within guard distance of the swept union
    double clearance_m{}; // capped minimum Euclidean distance to the uninflated swept union
};
class CollisionScene {
  public:
    explicit CollisionScene(const Cloud& obstacles);
    CollisionScene(Cloud&&) = delete;
    Interference check(const Pose& camera_from_tcp, double opening_m, const Tool& tool) const;
    bool empty() const { return points_.empty(); }

  private:
    const Cloud& points_;
    KdTree index_;
};

struct Target {
    int object_id;
    std::size_t instance;
    Pose camera_from_object;
    double registration_confidence;
    std::vector<Seed> candidates; // already expanded, in the object frame
};
struct Candidate {
    int object_id;
    std::size_t instance, seed;
    Pose base_from_tcp;
    double opening_m;
    Interference interference;
    std::array<double, 4> factors; // registration, height, clearance, downward approach
    double score;
};
struct Decision {
    std::vector<Candidate> ranked;
    const Candidate* best() const;
};
Decision rank(const std::vector<Target>& targets, const CollisionScene& scene, const Pose& base_from_camera,
              const Tool& tool);

enum class Format { json, ascii };
// Each message includes a CRLF terminator. R = Rz(rz) Ry(ry) Rx(rx), angles in degrees.
std::string packet(const Decision& decision, Format format);
void send_tcp(const std::string& host, unsigned short port, const std::string& framed_packet);
} // namespace vision_engine::grasp
