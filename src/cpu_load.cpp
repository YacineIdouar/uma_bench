#include "uma_bench/cpu_load.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

#include "clock.hpp"
#include "cpu_kernels.hpp"
#include "memory.hpp"
#include "pacing.hpp"
#include "perf_events.hpp"
#include "uma_bench/affinity.hpp"

namespace uma_bench
{
const char*
to_string(const Cpu_op op)
{
    switch (op)
    {
        case Cpu_op::READ:
            return "read";
        case Cpu_op::WRITE:
            return "write";
        case Cpu_op::WRITE_NT:
            return "write_nt";
        case Cpu_op::COPY:
            return "copy";
        case Cpu_op::COPY_NT:
            return "copy_nt";
        case Cpu_op::READ2_WRITE:
            return "read2_write";
        case Cpu_op::READ_WRITE2:
            return "read_write2";
        case Cpu_op::COMPUTE:
            return "compute";
    }
    return "?";
}

Traffic
expected_traffic(const Cpu_op op, const double bytes)
{
    switch (op)
    {
        case Cpu_op::READ:
            return { bytes, 0. };
        case Cpu_op::WRITE:
            return { bytes, bytes };
        case Cpu_op::WRITE_NT:
            return { 0., bytes };
        case Cpu_op::COPY: // half is read; the other half is read then written
            return { bytes, bytes / 2 };
        case Cpu_op::COPY_NT:
            return { bytes / 2, bytes / 2 };
        case Cpu_op::READ2_WRITE:
            return { bytes, bytes / 3. };
        case Cpu_op::READ_WRITE2:
            return { bytes, 2. * bytes / 3. };
        case Cpu_op::COMPUTE:
            break;
    }
    return {};
}

struct Cpu_load::Impl
{
    struct Job
    {
        Cpu_op op = Cpu_op::READ;
        size_t passes = 0;   // 0: until 'seconds'
        double seconds = 0.;
        size_t bytes = 0; // of each thread that a pass goes over
        Load_rate rate;
        size_t laps = 1;  // how many times
    };
    struct Worker
    {
        std::vector<Pass> passes; // 'start' is an absolute time
        double cycles = 0.;       // < 0: cannot be counted
        std::thread thread;
    };

    size_t bytes;
    size_t window = 0, laps = 1; // see set_window()
    size_t iterations = 1000000;
    std::vector<Worker> workers;

    std::mutex mutex;
    std::condition_variable wake, finished;
    Job job;
    size_t generation = 0; // of the job
    size_t running = 0;
    bool quit = false;
    std::exception_ptr error;
    std::atomic<size_t> ready{ 0 }; // threads that wait for the others before the first pass

    explicit Impl(const size_t bytes)
      : bytes(bytes)
    {
    }

    ~Impl()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            quit = true;
        }
        wake.notify_all();
        for (auto& w : workers)
            if (w.thread.joinable()) w.thread.join();
    }

    void lap(const Kernels& k, const Cpu_op op, char* const p, const size_t bytes) const
    {
        const size_t half = bytes / 2;
        switch (op)
        {
            case Cpu_op::READ:
                return k.read(p, bytes);
            case Cpu_op::WRITE:
                return k.write(p, bytes);
            case Cpu_op::WRITE_NT:
                return k.write_nt(p, bytes);
            case Cpu_op::COPY:
                return k.copy(p + half, p, half);
            case Cpu_op::COPY_NT:
                return k.copy_nt(p + half, p, half);
            case Cpu_op::READ2_WRITE:
            case Cpu_op::READ_WRITE2:
            {
                const size_t third = bytes / 3;
                k.copy(p + third, p, third);
                if (op == Cpu_op::READ2_WRITE) return k.read(p + 2 * third, third);
                return k.write(p + 2 * third, third);
            }
            case Cpu_op::COMPUTE:
                return k.compute(iterations);
        }
    }

    void work(Worker& w, const int os_cpu)
    {
        std::unique_ptr<Pin> pin;
        std::unique_ptr<Buffer> memory;
        std::unique_ptr<Thread_cycles> cycles;
        const Kernels& k = kernels().front();
        try
        {
            pin.reset(new Pin(os_cpu));
            memory.reset(new Buffer(bytes));
            k.write(memory->data, bytes);
            cycles.reset(new Thread_cycles);
        }
        catch (...)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
        }
        size_t seen = 0;
        while (true)
        {
            Job j;
            {
                std::unique_lock<std::mutex> lock(mutex);
                if (--running == 0) finished.notify_all();
                wake.wait(lock, [&] { return quit || generation != seen; });
                if (quit) return;
                seen = generation;
                j = job;
            }
            w.passes.clear();
            w.passes.reserve(j.passes ? j.passes : 4096);
            ready.fetch_add(1);
            while (ready.load() < workers.size())
                cpu_relax();
            const auto cycles_before = cycles->now();
            const double begin = now_s();
            double t = begin;
            size_t offset = 0;
            while (j.passes ? w.passes.size() < j.passes : (w.passes.empty() || t < begin + j.seconds))
            {
                for (size_t i = 0; i < j.laps; i++)
                    lap(k, j.op, memory->data + offset, j.bytes);
                const double end = now_s();
                w.passes.push_back({ t, end - t });
                t = end;
                if (j.rate.bytes_per_second)
                {
                    offset += j.bytes;
                    if (offset + j.bytes > bytes) offset = 0;
                    t = pace(begin, j.seconds, j.rate, (double)w.passes.size() * j.bytes * workers.size());
                }
            }
            const auto cycles_after = cycles->now();
            w.cycles = cycles_before && cycles_after ? (double)(*cycles_after - *cycles_before) : -1.;
        }
    }

    Run execute(const Cpu_op op, const size_t passes_each, const double seconds, Load_rate rate = {})
    {
        const bool whole = !window || op == Cpu_op::COMPUTE;
        if (rate.bytes_per_second && window) throw std::invalid_argument("paced loads need a full buffer");
        size_t chunk = whole ? bytes : window;
        if (rate.bytes_per_second) chunk = std::min<size_t>(chunk, 64u << 10);
        if (op == Cpu_op::READ2_WRITE || op == Cpu_op::READ_WRITE2) chunk -= chunk % (3 * 256);
        const Job j{ op, passes_each, seconds, chunk, rate, whole ? 1 : laps };
        {
            std::unique_lock<std::mutex> lock(mutex);
            job = j;
            running = workers.size();
            ready.store(0);
            generation++;
            wake.notify_all();
            finished.wait(lock, [&] { return running == 0; });
        }
        Run r;
        double begin = workers[0].passes.front().start, end = 0., mhz = 0.;
        size_t passes = 0;
        for (const auto& w : workers)
        {
            const double first = w.passes.front().start, last = w.passes.back().start + w.passes.back().seconds;
            begin = std::min(begin, first);
            end = std::max(end, last);
            passes += w.passes.size();
            mhz = w.cycles < 0. || mhz < 0. ? -1. : mhz + w.cycles / (last - first) * 1e-6 / (double)workers.size();
        }
        for (const auto& w : workers)
        {
            r.passes.push_back(w.passes);
            for (auto& p : r.passes.back())
                p.start -= begin;
        }
        r.host_start = begin;
        r.seconds = std::max(end - begin, seconds);
        if (op != Cpu_op::COMPUTE) r.bytes = (double)passes * (double)j.bytes * (double)j.laps;
        if (mhz > 0. && !rate.bytes_per_second) r.mhz = mhz;
        return r;
    }
};

Cpu_load::Cpu_load(const std::vector<int>& os_cpus, const size_t bytes_per_thread)
  : impl(new Impl(std::max<size_t>(1, (bytes_per_thread + 4095) / 4096) * 4096))
{
    if (os_cpus.empty()) throw std::invalid_argument("Cpu_load: no CPU given");
    for (size_t i = 0; i < os_cpus.size(); i++)
        if (std::count(os_cpus.begin(), os_cpus.end(), os_cpus[i]) > 1) // they would wait for each other forever
            throw std::invalid_argument("Cpu_load: CPU " + std::to_string(os_cpus[i]) + " is given twice");
    impl->workers = std::vector<Impl::Worker>(os_cpus.size());
    impl->running = os_cpus.size();
    for (size_t i = 0; i < os_cpus.size(); i++)
        impl->workers[i].thread = std::thread([this, i, os = os_cpus[i]] { impl->work(impl->workers[i], os); });
    std::unique_lock<std::mutex> lock(impl->mutex);
    impl->finished.wait(lock, [&] { return impl->running == 0; });
    if (impl->error)
    {
        const auto error = impl->error;
        lock.unlock();
        std::rethrow_exception(error);
    }
}

Cpu_load::~Cpu_load() = default;

Run
Cpu_load::run(const Cpu_op op, const size_t passes)
{
    if (!passes) throw std::invalid_argument("Cpu_load::run: 0 passes");
    return impl->execute(op, passes, 0.);
}

Run
Cpu_load::run_for(const Cpu_op op, const double seconds)
{
    return run_for(op, seconds, {});
}

Run
Cpu_load::run_for(Cpu_op op, double seconds, Load_rate rate)
{
    check_rate(seconds, rate, op == Cpu_op::COMPUTE);
    return impl->execute(op, 0, seconds, rate);
}

void
Cpu_load::set_window(const size_t bytes, const size_t laps)
{
    const size_t rounded = (bytes + 4095) / 4096 * 4096;
    if (rounded > impl->bytes) throw std::invalid_argument("Cpu_load::set_window: larger than the memory of a thread");
    if (bytes && !laps) throw std::invalid_argument("Cpu_load::set_window: 0 laps");
    impl->window = rounded;
    impl->laps = laps;
}

size_t
Cpu_load::window() const
{
    return impl->window;
}

void
Cpu_load::set_compute_iterations(const size_t n)
{
    impl->iterations = std::max<size_t>(1, n);
}

size_t
Cpu_load::compute_iterations() const
{
    return impl->iterations;
}

size_t
Cpu_load::bytes_per_thread() const
{
    return impl->bytes;
}

size_t
Cpu_load::threads() const
{
    return impl->workers.size();
}

std::string
Cpu_load::instruction_set()
{
    return kernels().front().name;
}
}
