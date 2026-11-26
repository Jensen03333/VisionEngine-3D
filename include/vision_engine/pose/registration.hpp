#pragma once
#include "vision_engine/core/rigid_transform.hpp"
#include "vision_engine/io/bop.hpp"
#include <memory>

namespace vision_engine::pose {
using Pose = Eigen::Isometry3d; // T_cam_obj, translation in metres
enum class Kernel { huber, tukey };
enum class Status { consensus, converged, insufficient_overlap, no_consensus, degenerate, iteration_limit, stalled };
const char* name(Status status);

struct Registration {
    Status status = Status::insufficient_overlap;
    std::optional<Pose> camera_from_object; // Set only for consensus or convergence.
    std::size_t inliers{}, model_points{};
    double fitness{}; // Inlier model voxels / all model voxels at the reported scale.
    std::optional<double> rmse_mm, plane_rmse_mm;
    unsigned iterations{};
};

struct FpfhOptions {
    double voxel_m = .004, feature_radius_m = .018, correspondence_m = .007;
    double edge_ratio = .85, min_fitness = .10, normal_cosine = .5;
    unsigned max_neighbors = 64, trials = 5000, seed = 1729;
};

struct PpfOptions {
    double voxel_m = .004, distance_step_m = .004, correspondence_m = .007;
    double cluster_translation_m = .012, cluster_rotation_deg = 25.;
    double min_fitness = .08, min_scene_coverage = .25, normal_cosine = .5;
    unsigned angle_bins = 30, model_budget = 600, scene_budget = 600, references = 48, workers = 2;
};

struct IcpScale {
    double voxel_m, correspondence_m, kernel_m;
    unsigned max_iterations;
};
struct IcpOptions {
    std::vector<IcpScale> scales{{.005, .016, .006, 40}, {.003, .009, .003, 35}, {.0015, .004, .0012, 35}};
    Kernel kernel = Kernel::huber;
    double normal_cosine = .5, min_fitness = .06, translation_tolerance_m = .000015,
           rotation_tolerance_rad = .0005;
    std::size_t min_inliers = 12;
};
struct PoseOptions {
    FpfhOptions coarse;
    IcpOptions fine;
    std::size_t surface_samples = 10000;
    PpfOptions ppf;
};
PoseOptions load_pose_options(const std::filesystem::path& yaml);
// Area-stratified surface samples with outward normals from consistently wound CAD faces.
Cloud sample_surface(const Mesh& mesh, std::size_t count, unsigned seed);

class IPoseEstimator {
  public:
    virtual ~IPoseEstimator() = default;
    virtual Registration estimate(const Cloud& scene) const = 0;
};

using Descriptor = std::array<float, 33>; // Three 11-bin marginals. Unsupported points have a zero histogram.
std::vector<Descriptor> fpfh_descriptors(const Cloud& oriented, double radius_m, unsigned max_neighbors);

class FpfhRansacEstimator final : public IPoseEstimator {
  public:
    explicit FpfhRansacEstimator(const Cloud& model, FpfhOptions options = {});
    Registration estimate(const Cloud& scene) const override;
  private:
    FpfhOptions options_;
    Cloud model_;
    std::vector<Descriptor> descriptors_;
};

// Ordered Drost feature: distance in metres followed by three angles in radians.
std::optional<std::array<double, 4>> point_pair_feature(const Point& first, const Point& second);

struct PpfCandidate {
    Registration registration;
    unsigned votes{}, references{};
    double scene_coverage{}, score{};
};

class PpfEstimator final : public IPoseEstimator {
  public:
    explicit PpfEstimator(const Cloud& model, PpfOptions options = {});
    Registration estimate(const Cloud& scene) const override;
    std::vector<PpfCandidate> candidates(const Cloud& scene) const;
    std::size_t indexed_pairs() const;
  private:
    struct Index;
    std::shared_ptr<const Index> index_;
    std::vector<PpfCandidate> search(const Cloud& scene, unsigned& references_tested) const;
};

class PointToPointIcp {
  public:
    explicit PointToPointIcp(IcpOptions options = {});
    Registration refine(const Cloud& model, const Cloud& scene, const Pose& initial) const;
  private:
    IcpOptions options_;
};

class RobustIcp {
  public:
    explicit RobustIcp(IcpOptions options = {});
    Registration refine(const Cloud& model, const Cloud& scene, const Pose& initial) const;
  private:
    IcpOptions options_;
};

enum class DistanceMetric { add, adds };
struct PoseError {
    DistanceMetric metric;
    double translation_mm, rotation_deg, distance_mm;
    bool below_tenth_diameter;
};
// Uses the complete CAD vertex set and the catalog symmetry/diameter, independent of registration sampling.
PoseError evaluate_pose(const ObjectModel& object, const Mesh& mesh, const Pose& estimate, const Pose& truth);
} // namespace vision_engine::pose
