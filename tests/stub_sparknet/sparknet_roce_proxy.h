// Host stand-in, see sparknet_roce_mesh.h in this directory.
#pragma once

#include "sparknet_roce_mesh.h"

#define SPARKNET_ROCE_MAX_LOCAL_HCAS 4
#define SPARKNET_ROCE_SLOTS 2
#define SPARKNET_ROCE_CTRL_TIMEOUT_WORD 7
#define SPARKNET_ROCE_MODE_EXCHANGE 0x80000000u
#define SPARKNET_ROCE_MODE_SINGLE_LANE 0x40000000u
#define SPARKNET_ROCE_ABI_VERSION (stub_release().host_abi)

struct roce_ctx_t;

extern "C" {
int         roce_abi_version(void);
int         roce_layout(int world, uint64_t slot_bytes, uint64_t* out7);
uint64_t    roce_blob_bytes(void);
roce_ctx_t* roce_create(int world, int rank, const char* const* hca_names, int n_hca, const int* route_hca, int n_stripes,
                        const uint32_t* gid_networks, const int* gid_prefixes, int traffic_class, int ring4, void* region,
                        uint64_t region_bytes, uint64_t slot_bytes, char* err_buf, size_t err_cap);
int         roce_local_blob(roce_ctx_t* c, void* out, uint64_t out_len);
int         roce_connect(roce_ctx_t* c, const void* blobs, uint64_t blobs_len);
int         roce_start(roce_ctx_t* c);
int         roce_failed(roce_ctx_t* c);
const char* roce_error(roce_ctx_t* c);
void        roce_destroy(roce_ctx_t* c);
int         roce_host_op(roce_ctx_t* c, uint32_t seq, uint32_t raw_nbytes, uint64_t timeout_us);
void        roce_wake_all(void);
void        roce_set_host_wake(int enabled);
}
