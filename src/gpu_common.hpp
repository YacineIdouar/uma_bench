#pragma once

#include "uma_bench/gpu.hpp"

namespace uma_bench
{
inline const char*
gpu_op_name(const Gpu_op op)
{
    switch (op)
    {
        case Gpu_op::READ:
            return "read";
        case Gpu_op::WRITE:
            return "write";
        case Gpu_op::COPY:
            return "copy";
        case Gpu_op::COMPUTE:
            return "compute";
    }
    return "?";
}

inline Traffic
gpu_traffic(const Gpu_op op, const double bytes)
{
    switch (op)
    {
        case Gpu_op::READ:
            return { bytes, 0. };
        case Gpu_op::WRITE: // GPUs write whole lines without reading them first
            return { 0., bytes };
        case Gpu_op::COPY:
            return { bytes / 2, bytes / 2 };
        case Gpu_op::COMPUTE:
            break;
    }
    return {};
}
}
