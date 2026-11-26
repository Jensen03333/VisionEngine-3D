#include "vision_engine/pointcloud/geometry.hpp"
#include "vision_engine/pointcloud/kd_tree.hpp"
#include "vision_engine/core/parallel.hpp"
#include "scatter.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace vision_engine {
namespace {
double coordinate(Vec3 p, unsigned axis) {
    if (axis == 0)
        return p.x;
    return axis == 1 ? p.y : p.z;
}

void check_radius(double r) {
    if (!std::isfinite(r) || r <= 0)
        throw std::invalid_argument("Neighborhood radius must be positive");
}
} // namespace

KdTree::KdTree(const Cloud& cloud) : cloud_(cloud), order_(cloud.size()) {
    for (const auto& p : cloud)
        if (!(std::isfinite(p.position.x) && std::isfinite(p.position.y) && std::isfinite(p.position.z)))
            throw std::invalid_argument("Nonfinite KD-tree position");
    std::iota(order_.begin(), order_.end(), std::size_t{0});
    build(0, order_.size(), 0);
}

void KdTree::build(std::size_t begin, std::size_t end, unsigned axis) {
    if (begin >= end)
        return;
    const auto mid = begin + (end - begin) / 2;
    std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end, [&](auto i, auto j) {
        const auto a = coordinate(cloud_[i].position, axis), b = coordinate(cloud_[j].position, axis);
        return a == b ? i < j : a < b;
    });
    build(begin, mid, (axis + 1) % 3);
    build(mid + 1, end, (axis + 1) % 3);
}

void KdTree::query(Vec3 p, double radius2, std::size_t k, std::vector<Hit>& hits) const {
    if (!(radius2 >= 0 && k && std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)))
        throw std::invalid_argument("Invalid KD-tree query");
    hits.clear();
    hits.reserve(std::min(k, cloud_.size()));
#ifdef VE_PARALLEL_KERNELS
    if (k==1) {
        Hit best{radius2, cloud_.size()};
        nearest(0, order_.size(), 0, p, best);
        if (best.second != cloud_.size())
            hits.push_back(best);
        return;
    }
#endif
    search(0, order_.size(), 0, p, radius2, k, hits);
    std::sort_heap(hits.begin(), hits.end());
}

void KdTree::nearest(std::size_t begin, std::size_t end, unsigned axis, Vec3 p, Hit& best) const {
    if (begin >= end)
        return;
    const auto mid = begin + (end - begin) / 2, id = order_[mid];
    const auto& q = cloud_[id].position;
    const double x = p.x - q.x, y = p.y - q.y, z = p.z - q.z;
    const Hit hit{x * x + y * y + z * z, id};
    if (hit < best)
        best = hit;
    const double gap = axis == 0 ? x : axis == 1 ? y : z;
    const auto next = (axis + 1) % 3;
    if (gap < 0) {
        nearest(begin, mid, next, p, best);
        if (gap * gap <= best.first)
            nearest(mid + 1, end, next, p, best);
    } else {
        nearest(mid + 1, end, next, p, best);
        if (gap * gap <= best.first)
            nearest(begin, mid, next, p, best);
    }
}

void KdTree::search(std::size_t begin, std::size_t end, unsigned axis, Vec3 p, double radius2, std::size_t k,
                    std::vector<Hit>& hits) const {
    if (begin >= end)
        return;
    const auto mid = begin + (end - begin) / 2, id = order_[mid];
    const auto delta = p - cloud_[id].position;
    const Hit hit{dot(delta, delta), id};
    if (hit.first <= radius2 && (hits.size() < k || hit < hits.front())) {
        if (hits.size() == k) {
            std::pop_heap(hits.begin(), hits.end());
            hits.pop_back();
        }
        hits.push_back(hit);
        std::push_heap(hits.begin(), hits.end());
    }
    const double gap = coordinate(delta, axis);
    const auto next = (axis + 1) % 3;
    const bool left = gap < 0;
    search(left ? begin : mid + 1, left ? mid : end, next, p, radius2, k, hits);
    const double cutoff = hits.size() == k ? hits.front().first : radius2;
    if (gap * gap <= cutoff)
        search(left ? mid + 1 : begin, left ? end : mid, next, p, radius2, k, hits);
}

void KdTree::inside(const Workspace& box, std::vector<std::size_t>& ids) const {
    for (unsigned i = 0; i < 3; ++i)
        if (!(coordinate(box.low, i) <= coordinate(box.high, i)))
            throw std::invalid_argument("Invalid range bounds");
    ids.clear();
    range(0, order_.size(), 0, box, ids);
}

void KdTree::range(std::size_t begin, std::size_t end, unsigned axis, const Workspace& box,
                   std::vector<std::size_t>& ids) const {
    if (begin >= end)
        return;
    const auto mid = begin + (end - begin) / 2, id = order_[mid];
    const auto p = cloud_[id].position;
    if (box.contains(p))
        ids.push_back(id);
    const auto split = coordinate(p, axis);
    const auto next = (axis + 1) % 3;
    if (coordinate(box.low, axis) <= split)
        range(begin, mid, next, box, ids);
    if (coordinate(box.high, axis) >= split)
        range(mid + 1, end, next, box, ids);
}

Cloud radius_filter(const Cloud& points, double r, std::size_t minimum) {
    check_radius(r);
    if (!minimum)
        return points;
    if (points.size() <= minimum)
        return {};
    KdTree nn(points);
    std::vector<KdTree::Hit> hits;
    Cloud result;
    result.reserve(points.size());
    for (const auto& p : points) {
        nn.query(p.position, r * r, minimum + 1, hits);
        if (hits.size() == minimum + 1) // Includes the query itself or a coincident point.
            result.push_back(p);
    }
    return result;
}

Cloud oriented_normals(const Cloud& points, std::size_t k, double radius, Vec3 viewpoint) {
    check_radius(radius);
    if (k < 3)
        throw std::invalid_argument("Normal estimation requires at least three points");
    if (points.size() < 3)
        return {};
    KdTree nn(points);
    const auto blocks=geometry_blocks(points.size(),300);
    std::array<Cloud,4> local;
    parallel_blocks(blocks, [&](unsigned b) {
        const auto begin=b*points.size()/blocks, end=(b+1)*points.size()/blocks;
        auto& out=local[b];
        out.reserve(end-begin);
        std::vector<KdTree::Hit> hits;
        for (auto i=begin;i<end;++i) {
            auto p=points[i];
            nn.query(p.position,radius*radius,k,hits);
            detail::Scatter scatter;
            for (const auto& hit:hits)
                scatter.add(points[hit.second].position);
            if (auto n = scatter.smallest_axis()) {
                p.normal = dot(*n, viewpoint - p.position) < 0 ? *n * (-1) : *n;
                out.push_back(p);
            }
        }
    });
    Cloud result = std::move(local[0]);
    if (blocks > 1) {
        result.reserve(points.size());
        for (unsigned b = 1; b < blocks; ++b)
            result.insert(result.end(), local[b].begin(), local[b].end());
    }
    return result;
}
} // namespace vision_engine
