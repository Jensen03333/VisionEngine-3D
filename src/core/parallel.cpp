#include "vision_engine/core/parallel.hpp"
#include <algorithm>
#include <array>
#include <exception>
#include <stdexcept>

namespace vision_engine {
unsigned geometry_blocks(std::size_t count, std::size_t minimum) {
    if (!minimum)
        throw std::invalid_argument("Block size must be positive");
#ifdef VE_PARALLEL_KERNELS
    return static_cast<unsigned>(std::clamp<std::size_t>(count / minimum, 1, 4));
#else
    (void)count;
    return 1;
#endif
}
void parallel_blocks(unsigned blocks, const std::function<void(unsigned)>& body) {
    if (blocks < 1 || blocks > 4)
        throw std::invalid_argument("Invalid geometry worker count");
    if (blocks == 1) {
        body(0);
        return;
    }
    std::array<std::exception_ptr, 4> errors;
    const int count = static_cast<int>(blocks);
#ifdef VE_PARALLEL_KERNELS
#pragma omp parallel for num_threads(count) schedule(static, 1)
#endif
    for (int i = 0; i < count; ++i) {
        try {
            body(static_cast<unsigned>(i));
        } catch (...) {
            errors[i] = std::current_exception();
        }
    }
    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);
}
} // namespace vision_engine
