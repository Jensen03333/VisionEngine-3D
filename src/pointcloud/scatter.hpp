#pragma once
#include "vision_engine/pointcloud/geometry.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace vision_engine::detail {
// Welford's centered scatter matrix; eigenvectors are identical to those of covariance.
struct Scatter {
    std::size_t count{};
    Vec3 mean{};
    std::array<std::array<double, 3>, 3> sum{};

    void add(Vec3 p) {
        const Vec3 d = p - mean;
        mean = mean + d * (1.0 / static_cast<double>(++count));
        const Vec3 e = p - mean;
        const double u[]{d.x, d.y, d.z}, v[]{e.x, e.y, e.z};
        for (int i = 0; i < 3; ++i)
            for (int j = i; j < 3; ++j) {
                sum[i][j] += u[i] * v[j];
                sum[j][i] = sum[i][j];
            }
    }

    std::optional<Vec3> smallest_axis() const {
        if (count < 3)
            return {};
        auto a = sum;
        double basis[3][3]{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        const double scale = a[0][0] + a[1][1] + a[2][2];
        if (!(scale > 0))
            return {};
        for (int step = 0; step < 32; ++step) {
            int p = 0, q = 1;
            if (std::abs(a[0][2]) > std::abs(a[p][q])) {
                p = 0;
                q = 2;
            }
            if (std::abs(a[1][2]) > std::abs(a[p][q])) {
                p = 1;
                q = 2;
            }
            if (std::abs(a[p][q]) <= scale * 1e-14)
                break;
            const double angle = 0.5 * std::atan2(2 * a[p][q], a[q][q] - a[p][p]);
            const double c = std::cos(angle), s = std::sin(angle);
            const double pp = a[p][p], qq = a[q][q], pq = a[p][q];
            a[p][p] = c * c * pp - 2 * s * c * pq + s * s * qq;
            a[q][q] = s * s * pp + 2 * s * c * pq + c * c * qq;
            a[p][q] = a[q][p] = 0;
            for (int k = 0; k < 3; ++k) {
                if (k != p && k != q) {
                    const double kp = a[k][p], kq = a[k][q];
                    a[k][p] = a[p][k] = c * kp - s * kq;
                    a[k][q] = a[q][k] = s * kp + c * kq;
                }
                const double bp = basis[k][p], bq = basis[k][q];
                basis[k][p] = c * bp - s * bq;
                basis[k][q] = s * bp + c * bq;
            }
        }
        std::array<int, 3> order{0, 1, 2};
        std::sort(order.begin(), order.end(), [&](int i, int j) { return a[i][i] < a[j][j]; });
        if (a[order[1]][order[1]] <= scale * 1e-9)
            return {}; // a line or coincident points
        const int i = order[0];
        return Vec3{basis[0][i], basis[1][i], basis[2][i]};
    }
};
} // namespace vision_engine::detail
