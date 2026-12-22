#pragma once

#include <chrono>

namespace uma_bench
{
inline double
now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void
cpu_relax() // in every waiting loop: leaves the core to its other thread
{
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}
}
