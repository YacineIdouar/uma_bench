#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <thread>

#include "clock.hpp"
#include "uma_bench/run.hpp"

namespace uma_bench
{
inline void
check_rate(double seconds, Load_rate rate, bool compute)
{
    if (!(seconds > 0.) || !std::isfinite(seconds) || !std::isfinite(rate.bytes_per_second) ||
        rate.bytes_per_second < 0. || !std::isfinite(rate.burst_seconds) || rate.burst_seconds < 0. ||
        (rate.burst_seconds && !rate.bytes_per_second) || (rate.bytes_per_second && compute))
        throw std::invalid_argument("invalid duration or memory load rate");
}

// Absolute deadlines avoid accumulating scheduler delays. Never wait beyond the experiment.
inline double
pace(double begin, double seconds, Load_rate rate, double bytes)
{
    double due = std::min(bytes / rate.bytes_per_second, seconds + rate.burst_seconds);
    if (rate.burst_seconds) due -= std::fmod(due, rate.burst_seconds);
    const double wait = begin + std::min(due, seconds) - now_s();
    if (wait > 0.) std::this_thread::sleep_for(std::chrono::duration<double>(wait));
    return now_s();
}
}
