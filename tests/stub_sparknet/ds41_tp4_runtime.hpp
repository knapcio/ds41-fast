// Host stand-in for include/ds41_tp4_runtime.hpp, which needs CUDA. ds41_sparknet_transport.cuh takes only
// this type from it. See sparknet_roce_mesh.h in this directory.
#pragma once

#include <cstdint>

namespace ds41::runtime {
struct DistributedArgmaxCandidate {
    double  score    = -1e300;
    int32_t token_id = 0;
    int32_t pad      = 0;
};
} // namespace ds41::runtime
