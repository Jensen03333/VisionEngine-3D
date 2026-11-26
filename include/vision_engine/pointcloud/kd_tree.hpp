#pragma once
#include "vision_engine/pointcloud/geometry.hpp"
#include <utility>

namespace vision_engine {
// Borrows an immutable cloud. Each caller owns its query buffer, so an index can be shared.
class KdTree {
  public:
    using Hit = std::pair<double, std::size_t>; // squared distance in m², original point index
    explicit KdTree(const Cloud& cloud);
    KdTree(Cloud&&) = delete;
    void query(Vec3 p, double radius_squared, std::size_t k, std::vector<Hit>& hits) const;
    void inside(const Workspace& box, std::vector<std::size_t>& indices) const;

  private:
    void build(std::size_t begin, std::size_t end, unsigned axis);
    void range(std::size_t begin, std::size_t end, unsigned axis, const Workspace& box,
               std::vector<std::size_t>& indices) const;
    void nearest(std::size_t begin, std::size_t end, unsigned axis, Vec3 point, Hit& best) const;
    void search(std::size_t begin, std::size_t end, unsigned axis, Vec3 p, double radius_squared,
                std::size_t k, std::vector<Hit>& hits) const;
    const Cloud& cloud_;
    std::vector<std::size_t> order_;
};
} // namespace vision_engine
