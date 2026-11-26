#pragma once
#include "vision_engine/core/camera_grabber.hpp"
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <thread>

namespace vision_engine {
// Bounded prefetch for finite offline sources. Exceptions reach the consumer after queued frames.
class BufferedGrabber final : public ICameraGrabber {
  public:
    explicit BufferedGrabber(std::unique_ptr<ICameraGrabber> source);
    ~BufferedGrabber() override;
    FrameContext::Ptr next() override;
    BufferedGrabber(const BufferedGrabber&) = delete;
    BufferedGrabber& operator=(const BufferedGrabber&) = delete;

  private:
    void produce() noexcept;
    std::unique_ptr<ICameraGrabber> source_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<FrameContext::Ptr> ready_;
    bool stop_{}, done_{};
    std::exception_ptr error_;
    std::thread worker_;
};
} // namespace vision_engine
