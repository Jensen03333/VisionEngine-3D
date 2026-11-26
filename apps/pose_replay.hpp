#pragma once
#include "vision_engine/pose/registration.hpp"
#include <map>
#include <ostream>

class PoseReplay {
  public:
    PoseReplay(const std::filesystem::path& dataset, const std::filesystem::path& config, bool use_ppf);
    void write_index_summary(std::ostream& out) const;
    struct Estimate {
        vision_engine::pose::Registration coarse;
        std::optional<vision_engine::pose::Registration> fine;
        double prepare_ms{}, coarse_ms{}, fine_ms{};
    };
    Estimate estimate(int object_id, const vision_engine::Cloud& instance);
    const vision_engine::Mesh& mesh(int id) const { return prepared_.at(id).mesh; }
    const vision_engine::Cloud& surface(int id) const { return prepared_.at(id).surface; }
    const auto& catalog() const { return catalog_; }
    void write(std::ostream& out, int object_id, const vision_engine::Cloud& instance,
               const vision_engine::RigidPose* reference = nullptr);
  private:
    struct Model {
        Model(vision_engine::Mesh mesh, const vision_engine::pose::PoseOptions& options, bool use_ppf);
        vision_engine::Mesh mesh;
        vision_engine::Cloud surface;
        std::unique_ptr<vision_engine::pose::IPoseEstimator> coarse;
        std::size_t indexed_pairs{};
        double prepare_ms{};
    };
    std::filesystem::path dataset_;
    vision_engine::pose::PoseOptions options_;
    vision_engine::pose::RobustIcp fine_;
    bool use_ppf_;
    std::map<int, vision_engine::ObjectModel> catalog_;
    std::map<int, Model> prepared_;
};
