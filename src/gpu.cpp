// What does not depend on the API: which kernel to launch and when, the chain, the messages, the checks.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include <dlfcn.h>

#include "chain.hpp"
#include "clock.hpp"
#include "pacing.hpp"
#include "gpu_common.hpp"
#include "gpu_device.hpp"
#include "uma_bench/results.hpp"

namespace uma_bench
{
namespace
{
// The message must leave the core now, also from the write buffers of a memory that the CPU does not cache.
inline void
push_out()
{
#if defined(__aarch64__)
    asm volatile("dsb st" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

struct Loaded
{
    const Gpu_module* module = nullptr;
    std::string problem; // why there is no module
};

// Beside the program or the shared library that holds this code, or where it is installed: lib/uma_bench, seen from bin or lib.
std::vector<std::filesystem::path>
module_folders()
{
    if (const char* const chosen = std::getenv("UMA_BENCH_MODULES")) return { chosen };
    Dl_info here;
    if (!dladdr((const void*)&module_folders, &here) || !here.dli_fname) return {};
    std::error_code e;
    std::filesystem::path file = std::filesystem::canonical(here.dli_fname, e);
    if (e) file = std::filesystem::canonical("/proc/self/exe", e); // a program found in the PATH only gives its name
    const auto folder = file.parent_path();
    return { folder, folder / "uma_bench", folder / ".." / UMA_BENCH_LIBDIR / "uma_bench" };
}

Loaded
load(const Gpu_api api)
{
    if (api == Gpu_api::VULKAN)
    {
#ifdef UMA_BENCH_HAS_VULKAN
        return { &vulkan_module(), "" };
#else
        return { nullptr, "uma_bench was built without Vulkan (UMA_BENCH_VULKAN=OFF)" };
#endif
    }
    std::string name = to_string(api), upper = name;
    std::transform(upper.begin(), upper.end(), upper.begin(), [](const char c) { return (char)std::toupper(c); });
    for (const auto& folder : module_folders())
    {
        const auto file = folder / ("libuma_bench_" + name + ".so");
        std::error_code e;
        if (!std::filesystem::exists(file, e)) continue;
        // never closed: the libraries of the vendors do not all bear it
        void* const library = dlopen(file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!library) return { nullptr, dlerror() };
        const auto get = (const Gpu_module* (*)())dlsym(library, UMA_BENCH_GPU_MODULE_SYMBOL);
        const Gpu_module* const module = get ? get() : nullptr;
        if (!module || module->version != Gpu_module::current) return { nullptr, file.string() + " is from another version of uma_bench" };
        return { module, "" };
    }
    return { nullptr, "uma_bench was built without " + upper + " (cmake -DUMA_BENCH_" + upper + "=ON)" };
}

const Loaded&
loaded(const Gpu_api api)
{
    static std::mutex mutex;
    const std::lock_guard<std::mutex> lock(mutex);
    static std::map<Gpu_api, Loaded> all;
    const auto known = all.find(api);
    return known != all.end() ? known->second : all.emplace(api, load(api)).first->second;
}
}

std::string
render_node_of(const std::string& pci)
{
    std::error_code e;
    if (!pci.empty())
        for (const auto& entry : std::filesystem::directory_iterator("/sys/bus/pci/devices/" + pci + "/drm", e))
            if (const std::string name = entry.path().filename(); name.rfind("renderD", 0) == 0) return name;
    return "";
}

const char*
to_string(const Gpu_api api)
{
    switch (api)
    {
        case Gpu_api::VULKAN:
            return "vulkan";
        case Gpu_api::CUDA:
            return "cuda";
        case Gpu_api::HIP:
            return "hip";
        case Gpu_api::SYCL:
            return "sycl";
    }
    return "?";
}

std::string
gpu_api_problem(const Gpu_api api)
{
    return loaded(api).problem;
}

std::vector<Gpu_info>
list_gpus(const Gpu_api api)
{
    std::string ignored;
    return list_gpus(api, ignored);
}

std::vector<Gpu_info>
list_gpus(const Gpu_api api, std::string& diagnostic)
{
    const auto& backend = loaded(api);
    diagnostic = backend.problem;
    if (!backend.module) return {};
    std::vector<Gpu_info> v;
    try
    {
        v = backend.module->list();
    }
    catch (const std::runtime_error& error)
    {
        diagnostic = error.what();
        return {};
    }
    for (auto& g : v)
    {
        g.api = api;
        if (g.render_node.empty()) g.render_node = render_node_of(g.pci);
    }
    // a GPU that is not on a PCI bus: with Vulkan, the driver tells which node it is
    if (api != Gpu_api::VULKAN)
        for (auto& g : v)
            if (g.integrated && g.pci.empty() && g.render_node.empty())
                for (const auto& same : list_gpus())
                    if (same.integrated && same.pci.empty()) g.render_node = same.render_node;
    return v;
}

const char*
to_string(const Gpu_op op)
{
    return gpu_op_name(op);
}

Traffic
expected_traffic(const Gpu_op op, const double bytes)
{
    return gpu_traffic(op, bytes);
}

struct Gpu::Impl
{
    std::unique_ptr<Gpu_device> device;
    uint32_t iterations = 1000;
    size_t window = 0;                // bytes, 0: none
    uint32_t steps = 0;               // vec4 that each thread touches in the window
    uint32_t reads = 0;               // of the next passes, which follow the chain; 0: ordinary passes
    size_t chain = 0;                 // bytes that a chain covers, instead of the data of the other kernels
    int looks_with = -1;              // which kernel of 'messages' works in this memory; -1: not known yet
    bool ready[gpu_kernel_count] = {}; // the kernels that are prepared

    static constexpr Gpu_kernel messages[] = { Gpu_kernel::MESSAGE_VOLATILE, Gpu_kernel::MESSAGE_ATOMIC,
                                               Gpu_kernel::MESSAGE_NON_TEMPORAL };

    void prepare(const Gpu_kernel k)
    {
        if (!ready[(size_t)k]) device->prepare(k);
        ready[(size_t)k] = true;
    }

    bool in_window(const Gpu_op op) const { return window && (op == Gpu_op::READ || op == Gpu_op::WRITE); }

    // The CPU and a message kernel answer each other. No value if one of them does not see the messages of the other.
    std::optional<double> exchange(const Gpu_kernel kernel, volatile uint32_t* const data)
    {
        constexpr uint32_t answer = 64;      // index: 256 bytes further, another line in any cache
        constexpr uint32_t looks = 1u << 20; // of the GPU, a fraction of a second
        constexpr uint32_t stop = 0xffffffff;
        constexpr double warm_up = 20e-3; // seconds, for the clock of the GPU to rise
        constexpr int batches = 15, round_trips = 200;

        prepare(kernel);
        data[0] = 0;
        data[answer] = 0;
        push_out();
        chain = 1; // the data of the other kernels is gone
        device->record(0, kernel, { answer, looks, 0 }, 1);
        device->submit(0);

        uint32_t v = 0;
        const auto answered = [&] // v + 1: the GPU has seen v
        {
            for (uint32_t i = 1; data[answer] != v + 1; i++)
                if (i % 4096 == 0 && device->over(0)) return data[answer] == v + 1;
            return true;
        };
        const auto batch = [&]
        {
            for (int i = 0; i < round_trips; i++)
            {
                data[0] = ++v;
                push_out();
                if (!answered()) return false;
            }
            return true;
        };
        std::vector<double> times;
        bool works = answered();
        for (const double start = now_s(); works && now_s() < start + warm_up;)
            works = batch();
        while (works && times.size() < batches)
        {
            const double start = now_s();
            works = batch();
            times.push_back((now_s() - start) / (2. * round_trips));
        }
        data[0] = stop;
        push_out();
        if (!device->finish(0)) throw std::runtime_error("the GPU still waits for a message");
        if (!works) return {};
        return median(times);
    }

    Run execute(const Gpu_op op, const size_t passes, const double seconds, Load_rate rate = {})
    {
        if (chain && !reads) // the other kernels need their data back
        {
            chain = 0;
            const auto saved = window;
            window = 0; // restore the entire buffer, even if a cache window was requested after the chase
            execute(Gpu_op::WRITE, device->parts, 0.);
            window = saved;
        }
        Gpu_device& d = *device;
        const bool small = in_window(op);
        const Gpu_kernel kernel = reads ? Gpu_kernel::CHASE
                                  : small ? (op == Gpu_op::READ ? Gpu_kernel::WINDOW_READ : Gpu_kernel::WINDOW_WRITE)
                                          : (Gpu_kernel)op;
        prepare(kernel);
        for (size_t s = 0; s < in_flight; s++)
            d.record(s, kernel,
                     { (uint32_t)((small ? window : d.bytes) / vec4_size), reads ? reads : small ? steps : iterations,
                       (uint32_t)(s % d.parts * (d.bytes / vec4_size)) },
                     reads ? 1 : d.groups);
        const bool mixed = op == Gpu_op::READ2_WRITE || op == Gpu_op::READ_WRITE2;
        const double touched = small ? (double)d.groups * group_size * steps * vec4_size
                               : mixed ? (double)(d.bytes / 48 * 48) : (double)d.bytes;
        std::vector<Pass> done;
        double lower = 0., upper = INFINITY;
        double submissions[in_flight] = {};
        const auto collect = [&](const size_t slot)
        {
            if (!d.finish(slot))
                throw std::runtime_error(std::string("the GPU kernel '") + gpu_op_name(op) + "' is still running after 20 s");
            const double finished = now_s();
            done.push_back(d.times(slot, done.empty()));
            // The start of each launch falls between its submission and the host observing its completion.
            const auto& p = done.back();
            lower = std::max(lower, submissions[slot] - p.start);
            upper = std::min(upper, finished - p.start - p.seconds);
        };
        const double begin = now_s();
        size_t submitted = 0;
        while (passes ? submitted < passes : (!submitted || now_s() < begin + seconds))
        {
            if (submitted && rate.bytes_per_second &&
                pace(begin, seconds, rate, submitted * touched) >= begin + seconds) break;
            const size_t slot = submitted % in_flight;
            if (submitted >= in_flight) collect(slot);
            submissions[slot] = now_s();
            d.submit(slot);
            submitted++;
        }
        while (done.size() < submitted)
            collect(done.size() % in_flight);

        Run r;
        r.host_start = (lower + upper) / 2.;
        r.uncertainty = upper >= lower ? (upper - lower) / 2. : INFINITY;
        r.seconds = done.back().start + done.back().seconds;
        if (rate.bytes_per_second) r.seconds = std::max(r.seconds, seconds);
        if (op != Gpu_op::COMPUTE) r.bytes = touched * (double)done.size();
        r.passes.push_back(std::move(done));
        return r;
    }
};

Gpu::Gpu(const Gpu_info& info, const Gpu_options& options)
  : impl(new Impl)
{
    const Loaded& api = loaded(info.api);
    if (!api.module) throw std::runtime_error(api.problem);
    impl->device = api.module->open(info, options);
    impl->device->info.api = info.api;
    impl->device->info.render_node = info.render_node; // list_gpus() may have found it elsewhere
    for (const Gpu_kernel k : { Gpu_kernel::READ, Gpu_kernel::WRITE, Gpu_kernel::COPY, Gpu_kernel::COMPUTE })
        impl->prepare(k);
    impl->execute(Gpu_op::WRITE, impl->device->parts, 0.); // the memory now exists, with data that does not compress

    // Launches that wait in a queue follow each other closely, at least sometimes: other programs may use the GPU
    // between two of them. If a duration never comes near the time from one start to the next, the durations are wrong,
    // and so would be every result. Very short launches are left out: the time between two of them does count.
    const std::vector<Pass> passes = impl->execute(Gpu_op::WRITE, 30, 0.).passes[0];
    std::vector<double> durations, periods;
    for (size_t i = 1; i < passes.size(); i++)
    {
        durations.push_back(passes[i].seconds);
        periods.push_back(passes[i].start - passes[i - 1].start);
    }
    const double closest = *std::min_element(periods.begin(), periods.end());
    if (closest > 0.25e-3 && median(durations) < closest / 4.)
        throw std::runtime_error("the driver of the GPU '" + impl->device->info.name + "' does not time its kernels correctly");
}

Gpu::~Gpu() = default;

Run
Gpu::run(const Gpu_op op, const size_t passes)
{
    if (!passes) throw std::invalid_argument("Gpu::run: 0 passes");
    return impl->execute(op, passes, 0.);
}

Run
Gpu::run_for(const Gpu_op op, const double seconds)
{
    return run_for(op, seconds, {});
}

Run
Gpu::run_for(Gpu_op op, double seconds, Load_rate rate)
{
    check_rate(seconds, rate, op == Gpu_op::COMPUTE);
    return impl->execute(op, 0, seconds, rate);
}

void
Gpu::set_window(const size_t window, const size_t laps)
{
    const size_t block = group_size * vec4_size; // what a group touches at a time
    const size_t rounded = (window + block - 1) / block * block;
    if (rounded > all_bytes()) throw std::invalid_argument("Gpu::set_window: larger than the memory");
    if (window && !laps) throw std::invalid_argument("Gpu::set_window: 0 laps");
    // here, for the first window only: if a driver fails on these kernels, the other loads still work
    if (window)
        for (const Gpu_kernel k : { Gpu_kernel::WINDOW_READ, Gpu_kernel::WINDOW_WRITE })
            impl->prepare(k);
    const double per_thread = (double)rounded * (double)laps / ((double)impl->device->groups * (double)block);
    impl->window = rounded;
    impl->steps = 4 * (uint32_t)std::clamp(std::ceil(per_thread / 4.), 1., 1e8); // the kernel reads four at a time
}

size_t
Gpu::window() const
{
    return impl->window;
}

std::optional<double>
Gpu::latency(const size_t window)
{
    const size_t links = window / link_size;
    if (links < 2 || window > all_bytes()) throw std::invalid_argument("Gpu::latency: no chain of this size");
    impl->prepare(Gpu_kernel::CHASE);
    if (impl->chain != links * link_size)
    {
        constexpr size_t words = link_size / sizeof(uint32_t);
        const std::vector<uint32_t> next = random_cycle(links);
        const auto fill = [&](void* const memory)
        {
            ((uint32_t*)memory)[1] = 0; // the chase resumes here on each launch
            for (size_t i = 0; i < links; i++)
                ((uint32_t*)memory)[i * words] = (uint32_t)(next[i] * words);
        };
        Gpu_device& d = *impl->device;
        if (d.type.host_visible)
        {
            fill(d.map());
            d.flush();
            d.unmap();
        }
        else if (!d.upload(links * link_size, fill))
            return {};
        impl->chain = links * link_size;
    }
    // Warm up for at least one full traversal. Bound each dispatch to avoid driver timeouts.
    const Chase_plan plan(links);
    impl->reads = plan.reads;
    Run r;
    try
    {
        r = impl->execute(Gpu_op::COMPUTE, 2 * plan.launches, 0.);
    }
    catch (...)
    {
        impl->reads = 0;
        throw;
    }
    double elapsed = 0.;
    for (size_t i = plan.launches; i < r.passes[0].size(); ++i)
        elapsed += r.passes[0][i].seconds;
    const double seconds = elapsed / (plan.launches * (double)impl->reads);
    impl->reads = 0;
    return seconds;
}

std::optional<double>
Gpu::message_time()
{
    Gpu_device& d = *impl->device;
    if (!d.type.host_visible || !d.type.host_coherent) return {};
    struct Mapped
    {
        Gpu_device& device;
        volatile uint32_t* const data = (volatile uint32_t*)device.map();
        ~Mapped() { device.unmap(); }
    } const mapped{ d };
    for (int i = 0; i < 3; i++) // some caches of a GPU keep the old value, but not for all the ways to read it
    {
        if (impl->looks_with >= 0 && impl->looks_with != i) continue;
        const auto seconds = impl->exchange(Impl::messages[i], mapped.data);
        if (!seconds) continue;
        impl->looks_with = i;
        return seconds;
    }
    return {};
}

std::string
Gpu::message_read() const
{
    const char* const names[] = { "volatile", "atomic", "non-temporal" };
    return impl->looks_with < 0 ? "" : names[impl->looks_with];
}

void
Gpu::set_compute_iterations(const uint32_t n)
{
    impl->iterations = std::max(1u, n);
}

uint32_t
Gpu::compute_iterations() const
{
    return impl->iterations;
}

bool
Gpu::verify()
{
    Gpu_device& d = *impl->device;
    if (!d.type.host_visible) return false;
    const float* const data = (const float*)d.map();
    const size_t n = d.bytes / vec4_size, half = n / 2, parts = d.parts;
    // the same formula as in the kernels; a prime step visits every group and every thread of a group
    const auto expected = [](const size_t i) { return (float)i * 1.0001f + 1.f; };
    std::string wrong;
    const auto compare = [&](const char* const op, const size_t to, const size_t from, const size_t count,
                             float scale = 1.f, size_t second = 0)
    {
        d.invalidate();
        for (size_t k = 0; k <= count && wrong.empty(); k += 997)
        {
            const size_t i = std::min(k, count - 1);
            const float got = data[4 * (to + i)];
            const float want = scale * (expected(from + i) + (second ? expected(from + i + second) : 0.f));
            if (!std::isfinite(got) || std::fabs(got - want) > 1e-5f * want)
                wrong = std::string("the GPU kernel '") + op + "' wrote " + std::to_string(got) + " instead of " +
                        std::to_string(want) + " at index " + std::to_string(to + i);
        }
    };
    const size_t window = impl->window;
    const uint32_t steps = impl->steps;
    impl->window = 0;
    impl->execute(Gpu_op::WRITE, parts, 0.);
    compare("write", 0, 0, n * parts);
    impl->execute(Gpu_op::READ, parts, 0.);
    compare("read", 0, 0, n * parts); // must leave the memory as it was
    const size_t third = n / 3;
    impl->execute(Gpu_op::READ2_WRITE, parts, 0.);
    for (size_t p = 0; p < parts; p++)
        compare("read2_write", p * n + 2 * third, p * n, third, .5f, third);
    impl->execute(Gpu_op::READ_WRITE2, parts, 0.);
    for (size_t p = 0; p < parts; p++)
    {
        compare("read_write2", p * n + third, p * n, third);
        compare("read_write2", p * n + 2 * third, p * n, third, .5f);
    }
    impl->execute(Gpu_op::WRITE, parts, 0.);
    impl->execute(Gpu_op::COPY, parts, 0.);
    for (size_t p = 0; p < parts; p++)
        compare("copy", p * n + half, p * n, half);
    if (window) // the copy has changed the second half: a window that reaches it must put the right values back
    {
        impl->window = window;
        impl->steps = (uint32_t)((window / (group_size * vec4_size) + 3) / 4 * 4);
        impl->execute(Gpu_op::WRITE, 1, 0.);
        impl->execute(Gpu_op::READ, 1, 0.);
        compare("write in a window", 0, 0, window / vec4_size);
        impl->window = 0;
    }
    impl->execute(Gpu_op::WRITE, parts, 0.);
    impl->window = window;
    impl->steps = steps;
    d.unmap();
    if (!wrong.empty()) throw std::runtime_error(wrong);
    return true;
}

const Gpu_info&
Gpu::info() const
{
    return impl->device->info;
}

unsigned
Gpu::groups() const
{
    return impl->device->groups;
}

Run
Gpu::chase_for(double seconds, uint32_t reads)
{
    check_rate(seconds, {}, false);
    if (impl->chain < 2 * link_size || !reads || reads > Chase_plan::limit)
        throw std::invalid_argument("chase_for: initialize the chain and choose 1 to 524288 reads");
    impl->reads = reads;
    struct Reset
    {
        uint32_t& reads;
        ~Reset() { reads = 0; }
    } reset{impl->reads};
    return impl->execute(Gpu_op::COMPUTE, 0, seconds);
}

size_t
Gpu::bytes() const
{
    return impl->device->bytes;
}

size_t
Gpu::all_bytes() const
{
    return impl->device->bytes * impl->device->parts;
}

const Gpu_memory_type&
Gpu::memory_type() const
{
    return impl->device->type;
}
}
