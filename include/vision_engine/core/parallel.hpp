#pragma once
#include <cstddef>
#include <functional>

namespace vision_engine {
// Static contiguous partitions. Small inputs run in the calling thread.
unsigned geometry_blocks(std::size_t count, std::size_t minimum_per_block);
void parallel_blocks(unsigned blocks, const std::function<void(unsigned)>& body);
} // namespace vision_engine
