#pragma once

#include <cstddef>
#include <cstdint>
#include <new>

#include <sys/mman.h>

namespace uma_bench
{
// Zeroed memory on huge pages when Linux has some, so that TLB misses do not add traffic. No page exists before it is
// first touched.
class Buffer
{
    static constexpr size_t huge = 2u << 20;
    void* base = MAP_FAILED;
    size_t mapped = 0;

  public:
    char* data = nullptr;
    size_t bytes = 0;

    explicit Buffer(const size_t bytes, bool huge_pages = true)
      : mapped((bytes + huge - 1) / huge * huge + huge)
      , bytes(bytes)
    {
        base = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) throw std::bad_alloc();
        data = (char*)(((uintptr_t)base + huge - 1) / huge * huge);
        madvise(data, mapped - huge, huge_pages ? MADV_HUGEPAGE : MADV_NOHUGEPAGE); // a refusal only means small pages
    }
    ~Buffer() { munmap(base, mapped); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
}
