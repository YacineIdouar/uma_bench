#pragma once

#include <memory>

#include "uma_bench/export.hpp"

namespace uma_bench
{
// Keeps the calling thread on one CPU (Linux number) until the end of the scope, then gives it back the CPUs it had.
class UMA_BENCH_EXPORT Pin
{
  public:
    explicit Pin(int os_cpu); // throws if the thread cannot run there
    ~Pin();
    Pin(const Pin&) = delete;
    Pin& operator=(const Pin&) = delete;

  private:
    struct State;
    std::unique_ptr<State> state;
};
}
