// Component151204: admit only measured beneficial full-shape ranges.
#pragma once
#include <cstddef>
namespace sout_bounded_sharded_policy {
constexpr unsigned total_limit(std::size_t batch,int features) {
  return batch==81920&&features==128?16384u:batch==61440&&features==256?8192u:4096u;
}
static_assert(total_limit(81920,128)==16384&&total_limit(61440,256)==8192);
static_assert(total_limit(40960,128)==4096&&total_limit(81920,256)==4096);
}
