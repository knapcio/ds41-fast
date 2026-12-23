// Host stand-in for dgx-spark-networking's header, for tests/test_ring4_hardening_host.cpp only. The test
// defines the functions. The version and ABI numbers are run-time values here, so that one process can hold
// four ranks built against different releases.
#pragma once

#include <cstddef>
#include <cstdint>

struct StubSparknetRelease {
    int         version;       // SPARKNET_VERSION_NUMBER
    const char* version_string;
    int         mesh_abi;      // of the headers
    int         mesh_abi_lib;  // of the linked library; differs only in a stale build
    int         mesh_blob;
    int         host_abi;
    uint64_t    host_blob;
};
const StubSparknetRelease& stub_release() noexcept; // of the calling thread's rank

#define SPARKNET_VERSION_NUMBER (stub_release().version)
#define SPARKNET_VERSION_STRING (stub_release().version_string)
#define SPARKNET_ROCE_MESH_ABI_VERSION (stub_release().mesh_abi)
#define SPARKNET_ROCE_MESH_RELAY_SLOTS 64
#define SPARKNET_ROCE_MESH_CTRL_SLOTS 64
#define SPARKNET_ROCE_MESH_CTRL_MAX_PAYLOAD 4080u

struct roce_mesh_t;

extern "C" {
int         roce_mesh_abi_version(void);
int         roce_mesh_blob_size(void);
roce_mesh_t* roce_mesh_create(int rank, int world, int ring4, void* slab_ptr, size_t slab_bytes, int n_hca,
                              const char* const* hca_names, const uint32_t* gid_networks, const int* gid_prefixes,
                              int n_stripes, const int* route_hca, int traffic_class, void* out_blob, char* err_buf,
                              size_t err_cap);
int         roce_mesh_connect(roce_mesh_t* m, const void* all_blobs, size_t blobs_bytes);
int         roce_mesh_start(roce_mesh_t* m);
void        roce_mesh_destroy(roce_mesh_t* m);
int         roce_mesh_post_direct_write(roce_mesh_t* m, int peer_rank, uint32_t rail, size_t local_data_off,
                                        size_t remote_data_off, size_t data_bytes, size_t remote_flag_off,
                                        uint64_t flag_val, uint64_t wr_id);
int         roce_mesh_poll_direct_send_cq(roce_mesh_t* m, int peer_rank, uint32_t rail, uint64_t* wr_ids_out, int max_cqes);
int         roce_mesh_post_ctrl_send(roce_mesh_t* m, int peer_rank, const void* data, size_t nbytes, uint32_t seq);
int         roce_mesh_wait_ctrl_send(roce_mesh_t* m, int peer_rank, uint32_t seq, int timeout_ms);
int         roce_mesh_try_poll_ctrl_recv(roce_mesh_t* m, uint32_t expected_seq, const uint8_t** data_out, size_t* len_out);
int         roce_mesh_is_ring4(const roce_mesh_t* m);
int         roce_mesh_failed(const roce_mesh_t* m);
const char* roce_mesh_error(const roce_mesh_t* m);
uint64_t    roce_mesh_stat(const roce_mesh_t* m, int which);
}
