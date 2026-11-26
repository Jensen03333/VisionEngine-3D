#include "vision_engine/infer/ort_seg_engine.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace vision_engine::infer {
namespace {
using Box = std::array<float, 4>;

int even_round(double x) {
    const double lower = std::floor(x);
    const auto i = static_cast<int>(lower);
    return i + (x - lower > 0.5 || (x - lower == 0.5 && i % 2 != 0));
}

std::size_t grid_size(int w, int h) {
    if (w < 1 || h < 1 || static_cast<std::uint64_t>(w) * h > 16'777'216)
        throw std::invalid_argument("Image exceeds the 16 Mpixel deployment budget or is empty");
    return static_cast<std::size_t>(w) * h;
}

struct Sample {
    int lo, hi;
    float fraction;
};

Sample axis_sample(int dst, int src_size, int dst_size) {
    const float x = static_cast<float>((dst + 0.5) * (static_cast<double>(src_size) / dst_size) - 0.5);
    const int i = static_cast<int>(std::floor(x));
    return {std::clamp(i, 0, src_size - 1), std::clamp(i + 1, 0, src_size - 1), x - std::floor(x)};
}

struct ByteSample {
    int lo, hi, a, b;
};
std::vector<ByteSample> byte_axis(int src, int dst, bool horizontal) {
    std::vector<ByteSample> result;
    result.reserve(dst);
    for (int i = 0; i < dst; ++i) {
        const auto s = axis_sample(i, src, dst);
        const float f = horizontal && s.lo == s.hi ? 0.0f : s.fraction;
        result.push_back({s.lo, s.hi, even_round((1.0f - f) * 2048), even_round(f * 2048)});
    }
    return result;
}

float iou(const Box &a, const Box &b) {
    const float w = std::max(0.f, std::min(a[2], b[2]) - std::max(a[0], b[0]));
    const float h = std::max(0.f, std::min(a[3], b[3]) - std::max(a[1], b[1]));
    const float intersection = w * h;
    const float total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection;
    if (!std::isfinite(total) || !std::isfinite(intersection))
        throw std::domain_error("Non-finite NMS box area");
    return total > 0.f ? intersection / total : 0.f;
}

struct Candidate {
    int anchor, category;
    float score;
    Box box;
};

// Both edges of an extent can move. Bound intersection and union independently.
bool ambiguous_overlap(const Box &a, const Box &b, float threshold, float edge_radius) {
    const float w = std::min(a[2], b[2]) - std::max(a[0], b[0]);
    const float h = std::min(a[3], b[3]) - std::max(a[1], b[1]);
    const auto area = [](float x, float y, float delta) {
        return std::max(0.f, x + delta) * std::max(0.f, y + delta);
    };
    const auto sum_areas = [&](float delta) {
        return area(a[2] - a[0], a[3] - a[1], delta) + area(b[2] - b[0], b[3] - b[1], delta);
    };
    const float delta = 2.f * edge_radius;
    const float low = area(w, h, -delta), high = area(w, h, delta);
    return low <= threshold * (sum_areas(delta) - low) && high > threshold * (sum_areas(-delta) - high);
}

std::vector<Candidate> select_boxes(const std::vector<float> &rows, int n, const SegmentationConfig &cfg,
                                    bool *boundary) {
    if (boundary)
        *boundary = false;
    const float score_band = cfg.score_radius;
    std::vector<Candidate> candidates;
    for (int a = 0; a < n; ++a) {
        int best = 0;
        float score = rows[4 * n + a];
        for (int c = 1; c < static_cast<int>(cfg.object_ids.size()); ++c) {
            const float p = rows[(4 + c) * n + a];
            if (p > score) {
                best = c;
                score = p;
            }
        }
        if (score <= cfg.proposal_confidence)
            continue;
        const float x = rows[a], y = rows[n + a], w = rows[2 * n + a], h = rows[3 * n + a];
        if (w <= 0 || h <= 0)
            continue;
        const Box box{x - w / 2, y - h / 2, x + w / 2, y + h / 2};
        if (!std::all_of(box.begin(), box.end(), [](float v) { return std::isfinite(v); }))
            throw std::domain_error("Non-finite decoded box");
        candidates.push_back({a, best, score, box});
    }
    // Equal scores retain their original anchor order.
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const Candidate &a, const Candidate &b) { return a.score > b.score; });
    std::vector<Candidate> kept;
    for (const auto &item : candidates) {
        const bool suppressed = std::any_of(kept.begin(), kept.end(), [&](const Candidate &previous) {
            if (item.category != previous.category)
                return false;
            if (boundary && !*boundary && item.score >= cfg.confidence - score_band)
                *boundary = ambiguous_overlap(item.box, previous.box, cfg.nms_iou, cfg.edge_radius_px);
            return iou(item.box, previous.box) > cfg.nms_iou;
        });
        if (!suppressed) {
            kept.push_back(item);
            if (boundary && std::abs(item.score - cfg.confidence) <= score_band)
                *boundary = true;
        }
        if (static_cast<int>(kept.size()) == cfg.max_detections)
            break;
    }
    return kept;
}

// scale_masks removes letterbox padding at prototype resolution before half-pixel interpolation.
std::vector<Sample> mask_axis(int original, int proto, double gain) {
    const double pad = (proto - original * gain) * 0.5;
    const int start = std::clamp(even_round(pad - 0.1), 0, proto - 1);
    const int end = std::clamp(proto - even_round(pad + 0.1), start + 1, proto);
    std::vector<Sample> result;
    result.reserve(original);
    for (int i = 0; i < original; ++i) {
        auto s = axis_sample(i, end - start, original);
        s.lo += start;
        s.hi += start;
        result.push_back(s);
    }
    return result;
}
} // namespace

Letterbox prepare_rgb(const FrameContext::ColorBuffer &pixels, int width, int height, ColorFormat format, int side,
                      std::vector<float> &nchw) {
    const auto size = grid_size(width, height);
    if (side < 1 || side > 2048 || (format != ColorFormat::rgb8 && format != ColorFormat::gray8))
        throw std::invalid_argument("Invalid input side or pixel format");
    const int channels = format == ColorFormat::rgb8 ? 3 : 1;
    if (pixels.size() != size * channels)
        throw std::invalid_argument("Mismatched color buffer");
    const double gain = static_cast<double>(side) / std::max(width, height);
    const int w = std::max(1, even_round(width * gain)), h = std::max(1, even_round(height * gain));
    const Letterbox image{width, height, side, w, h, (side - w) / 2, (side - h) / 2, static_cast<float>(gain)};
    const int plane = side * side;
    nchw.assign(3 * plane, 114.0f / 255.0f);
    const auto xs = byte_axis(width, w, true);
    const auto ys = byte_axis(height, h, false);
    std::array<float, 256> normalized{};
    for (int i = 0; i < 256; ++i)
        normalized[i] = static_cast<float>(i) / 255.0f;
    for (int y = 0; y < h; ++y) {
        const auto &v = ys[y];
        const auto *upper = pixels.data() + static_cast<std::size_t>(v.lo) * width * channels;
        const auto *lower = pixels.data() + static_cast<std::size_t>(v.hi) * width * channels;
        for (int x = 0; x < w; ++x) {
            const auto &u = xs[x];
            const int index = (image.top + y) * side + image.left + x;
            for (int c = 0; c < channels; ++c) {
                const int a = u.lo * channels + c, b = u.hi * channels + c;
                const int top = (upper[a] * u.a + upper[b] * u.b) >> 4;
                const int bottom = (lower[a] * u.a + lower[b] * u.b) >> 4;
                const int byte = (((v.a * top) >> 16) + ((v.b * bottom) >> 16) + 2) >> 2;
                nchw[c * plane + index] = normalized[byte];
            }
            if (channels == 1)
                nchw[2 * plane + index] = nchw[plane + index] = nchw[index];
        }
    }
    return image;
}

std::vector<Detection> decode_masks(const std::vector<float> &head, int anchors,
                                    const std::vector<float> &prototypes, int channels, int pw, int ph,
                                    const Letterbox &image, const SegmentationConfig &cfg,
                                    bool *near_decision_boundary) {
    const auto area = grid_size(image.width, image.height);
    const auto plane = grid_size(pw, ph);
    if (cfg.object_ids.empty() || cfg.object_ids.size() > 1024 || cfg.max_detections < 1 ||
        cfg.max_detections > 1000 || !(cfg.confidence >= 0 && cfg.confidence <= 1) ||
        !(cfg.proposal_confidence >= 0 && cfg.proposal_confidence <= 1) ||
        !(cfg.nms_iou >= 0 && cfg.nms_iou <= 1) || image.side < 1 || image.side > 2048 || anchors < 1 ||
        anchors > 100000 || channels < 1 || channels > 256 ||
        head.size() != (4 + cfg.object_ids.size() + channels) * anchors || prototypes.size() != plane * channels)
        throw std::invalid_argument("Invalid segmentation contract or tensor dimensions");
    if (near_decision_boundary &&
        (!(cfg.score_radius >= 0 && cfg.score_radius <= 1) ||
         !(cfg.edge_radius_px >= 0 && cfg.edge_radius_px <= static_cast<float>(image.side))))
        throw std::invalid_argument("Invalid decision margins");
    const auto finite = [](float v) { return std::isfinite(v); };
    if (!std::all_of(head.begin(), head.end(), finite) ||
        !std::all_of(prototypes.begin(), prototypes.end(), finite))
        throw std::domain_error("Non-finite model output");
    const auto scores = head.begin() + 4 * anchors;
    if (!std::all_of(scores, scores + static_cast<std::ptrdiff_t>(cfg.object_ids.size()) * anchors,
                     [](float p) { return p >= 0.f && p <= 1.f; }))
        throw std::domain_error("Class probability outside [0,1]");
    const auto kept = select_boxes(head, anchors, cfg, near_decision_boundary);
    std::vector<Detection> result;
    const auto last =
        std::find_if(kept.begin(), kept.end(), [&](const Candidate &item) { return item.score < cfg.confidence; });
    const auto accepted = static_cast<std::size_t>(last - kept.begin());
    if (accepted == 0)
        return result;
    if (accepted * area > 512ULL * 1024 * 1024)
        throw std::length_error("Instance mask memory budget exceeded");
    const double img_gain = static_cast<double>(image.side) / std::max(image.width, image.height);
    const int pad_x = even_round((image.side - image.width * img_gain) * 0.5 - 0.1);
    const int pad_y = even_round((image.side - image.height * img_gain) * 0.5 - 0.1);
    const double proto_gain =
        std::min(static_cast<double>(pw) / image.width, static_cast<double>(ph) / image.height);
    const auto xs = mask_axis(image.width, pw, proto_gain), ys = mask_axis(image.height, ph, proto_gain);
    std::vector<float> logits(plane);
    const auto first_weight = 4 + cfg.object_ids.size();
    result.reserve(accepted);
    for (auto it = kept.begin(); it != last; ++it) {
        const auto &item = *it;
        Box box = item.box;
        std::array<int, 4> bounds{};
        for (int i = 0; i < 4; ++i) {
            const bool horizontal = i % 2 == 0;
            const float coordinate =
                (box[i] - static_cast<float>(horizontal ? pad_x : pad_y)) / static_cast<float>(img_gain);
            box[i] = std::clamp(coordinate, 0.f, static_cast<float>(horizontal ? image.width : image.height));
            bounds[i] = kept.size() < 50 ? even_round(box[i]) : static_cast<int>(std::ceil(box[i]));
        }
        if (bounds[0] >= bounds[2] || bounds[1] >= bounds[3])
            continue;
        // One coefficient row times contiguous CHW prototype planes, accumulating in FP32.
        std::fill(logits.begin(), logits.end(), 0.f);
        for (int c = 0; c < channels; ++c) {
            const float weight = head[(first_weight + c) * anchors + item.anchor];
            const float *basis = prototypes.data() + static_cast<std::size_t>(c) * plane;
            for (std::size_t j = 0; j < plane; ++j)
                logits[j] += weight * basis[j];
        }
        if (!std::all_of(logits.begin(), logits.end(), finite))
            throw std::domain_error("Non-finite prototype mask product");
        Mask mask(area, 0);
        bool foreground = false;
        for (int y = bounds[1]; y < bounds[3]; ++y) {
            const auto &v = ys[y];
            const auto *top = logits.data() + v.lo * pw;
            const auto *bottom = logits.data() + v.hi * pw;
            for (int x = bounds[0]; x < bounds[2]; ++x) {
                const auto &u = xs[x];
                const float a = top[u.lo] * (1.f - u.fraction) + top[u.hi] * u.fraction;
                const float b = bottom[u.lo] * (1.f - u.fraction) + bottom[u.hi] * u.fraction;
                const bool on = a * (1.f - v.fraction) + b * v.fraction > 0;
                mask[static_cast<std::size_t>(y) * image.width + x] = static_cast<std::uint8_t>(on);
                foreground |= on;
            }
        }
        if (foreground)
            result.push_back({cfg.object_ids[item.category], item.score, box, std::move(mask)});
    }
    return result;
}
} // namespace vision_engine::infer
