#pragma once
#include "vision_engine/core/frame_context.hpp"
#include <functional>
#include <stdexcept>
#include <utility>

namespace vision_engine {
class ICameraGrabber {
  public:
    virtual ~ICameraGrabber() = default;
    // Null is end of stream. Acquisition/decoding failures are exceptions.
    virtual FrameContext::Ptr next() = 0;
};

// A device owner supplies the SDK-specific capture function and its lifetime.
class LiveRgbdGrabber : public ICameraGrabber {
  public:
    explicit LiveRgbdGrabber(std::function<FrameContext::Ptr()> capture) : capture_(std::move(capture)) {
        if (!capture_)
            throw std::invalid_argument("A live capture callback is required");
    }

    FrameContext::Ptr next() final { return capture_(); }

  private:
    std::function<FrameContext::Ptr()> capture_;
};

class RealSenseGrabber final : public LiveRgbdGrabber {
  public:
    using LiveRgbdGrabber::LiveRgbdGrabber;
};

class OrbbecGrabber final : public LiveRgbdGrabber {
  public:
    using LiveRgbdGrabber::LiveRgbdGrabber;
};
} // namespace vision_engine
