#include "uma_bench/affinity.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

#include <pthread.h>
#include <sched.h>

namespace uma_bench
{
struct Pin::State
{
    cpu_set_t before;
};

Pin::Pin(const int os_cpu)
  : state(new State)
{
    if (os_cpu < 0 || os_cpu >= CPU_SETSIZE) throw std::invalid_argument("no CPU " + std::to_string(os_cpu));
    int err = pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &state->before);
    if (!err)
    {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET((size_t)os_cpu, &one);
        err = pthread_setaffinity_np(pthread_self(), sizeof(one), &one); // the thread has moved when this returns
    }
    if (err)
        throw std::runtime_error("cannot run on CPU " + std::to_string(os_cpu) + ": " + std::strerror(err));
}

Pin::~Pin()
{
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &state->before);
}
}
