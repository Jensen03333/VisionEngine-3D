#include "vision_engine/core/frame_context.hpp"
#include "vision_engine/core/scoped_profiler.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <utility>

int main() {
    using namespace vision_engine;
    // This 2x2 in-memory fixture exercises the SDK boundary without a camera or model.
    const FrameMetadata metadata{1, std::chrono::nanoseconds{0},
                                 {2, 2, 200.0, 200.0, 0.5, 0.5}, ColorFormat::gray8, 0.001};
    FrameContext::ColorBuffer gray{10, 20, 30, 40};
    FrameContext::DepthBuffer depth{0, 500, 750, 1000};
    const auto* gray_storage = gray.data();
    const auto* depth_storage = depth.data();
    FrameContext::Ptr frame;
    ScopedProfiler::Microseconds elapsed{};
    {
        const ScopedProfiler timer(elapsed);
        frame = std::make_shared<const FrameContext>(metadata, std::move(gray), std::move(depth));
    }
    const auto downstream = frame;
    frame.reset();
    const bool reused = downstream->color().data() == gray_storage &&
                        downstream->depth().data() == depth_storage;
    std::cout << "fixture=synthetic-2x2-gray8-depth16 sequence=" << downstream->metadata().sequence
              << " samples=" << downstream->depth().size()
              << " same_storage=" << std::boolalpha << reused
              << " frame_publish_us=" << std::fixed << std::setprecision(3) << elapsed.count()
              << '\n';
    return reused ? 0 : 1;
}
