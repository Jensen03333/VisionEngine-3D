#include "vision_engine/core/buffered_grabber.hpp"

namespace vision_engine {
BufferedGrabber::BufferedGrabber(std::unique_ptr<ICameraGrabber> source) : source_(std::move(source)) {
    if (!source_)
        throw std::invalid_argument("Prefetch requires a source");
    worker_ = std::thread(&BufferedGrabber::produce, this);
}

BufferedGrabber::~BufferedGrabber() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    changed_.notify_all();
    worker_.join();
}

void BufferedGrabber::produce() noexcept {
    try {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [&] { return stop_ || ready_.size() < 2; });
            if (stop_)
                break;
            lock.unlock();
            auto frame = source_->next();
            lock.lock();
            if (stop_ || !frame)
                break;
            ready_.push_back(std::move(frame));
            lock.unlock();
            changed_.notify_all();
        }
    } catch (...) {
        std::lock_guard<std::mutex> lock(mutex_);
        error_ = std::current_exception();
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        done_ = true;
    }
    changed_.notify_all();
}

FrameContext::Ptr BufferedGrabber::next() {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait(lock, [&] { return !ready_.empty() || done_; });
    if (ready_.empty()) {
        if (error_)
            std::rethrow_exception(error_);
        return {};
    }
    auto frame = std::move(ready_.front());
    ready_.pop_front();
    lock.unlock();
    changed_.notify_all();
    return frame;
}
} // namespace vision_engine
