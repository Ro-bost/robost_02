// Heap allocation counter for --profile (simulation executable only, glibc).
//
// malloc / calloc / realloc and the aligned variants of the whole process go through these
// wrappers, which count and hand over to glibc's own entry points (__libc_*). Eigen's dynamic
// matrices, std::vector, operator new and OSQP all allocate through them, so the profiler can
// tell how many allocations one controller call makes. free is not wrapped: the memory comes
// from glibc's allocator either way.
#include <atomic>
#include <cerrno>
#include <cstddef>

#include "alloc_counter.hpp"

extern "C" {
void* __libc_malloc(std::size_t);
void* __libc_calloc(std::size_t, std::size_t);
void* __libc_realloc(void*, std::size_t);
void* __libc_memalign(std::size_t, std::size_t);
}

namespace {
std::atomic<unsigned long> g_count{0};
inline void Count() { g_count.fetch_add(1, std::memory_order_relaxed); }
}  // namespace

namespace robost_mpc {
unsigned long AllocCount() { return g_count.load(std::memory_order_relaxed); }
}  // namespace robost_mpc

extern "C" {
void* malloc(std::size_t n) noexcept {
  Count();
  return __libc_malloc(n);
}
void* calloc(std::size_t count, std::size_t n) noexcept {
  Count();
  return __libc_calloc(count, n);
}
void* realloc(void* p, std::size_t n) noexcept {
  Count();
  return __libc_realloc(p, n);
}
void* memalign(std::size_t align, std::size_t n) noexcept {
  Count();
  return __libc_memalign(align, n);
}
void* aligned_alloc(std::size_t align, std::size_t n) noexcept {
  Count();
  return __libc_memalign(align, n);
}
int posix_memalign(void** out, std::size_t align, std::size_t n) noexcept {
  Count();
  void* p = __libc_memalign(align, n);
  if (!p) return ENOMEM;
  *out = p;
  return 0;
}
}
