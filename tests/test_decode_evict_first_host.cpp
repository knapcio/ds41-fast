// tests/test_decode_evict_first_host.cpp — DS41_DECODE_EVICT_FIRST: parser and row limits (host only).
// The byte comparison on a GB10 is tests/test_decode_evict_first_gpu.cu (`make test-decode-evict-first-gpu`).
#include "ds41_decode_evict_first.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace ef = ds41::decode_evict_first;

#define CHECK(x) do { if (!(x)) { \
    std::fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static void parser() {
    unsigned m = 9u;
    for (const char* off : {static_cast<const char*>(nullptr), "", "0"}) {
        m = 9u;
        CHECK(ef::parse_into(off, m) && m == 0u);
    }
    for (unsigned v = 1; v <= 3; ++v) CHECK(ef::parse_into(std::to_string(v).c_str(), m) && m == v);
    for (const char* bad : {"4", "5", "7", "9", "-1", "+1", " 1", "1 ", "01", "10", "1,2", "0x1", "on", "true", "/", ":"}) {
        m = 9u;
        CHECK(!ef::parse_into(bad, m) && m == 0u);
    }
}

static void row_limits() {
    static_assert((ef::kAttention & ef::kMoe) == 0u && ef::kKnown == 3u);
    for (unsigned mask = 0; mask <= ef::kKnown; ++mask) for (unsigned bit : {ef::kAttention, ef::kMoe})
        for (int M = -1; M <= 200; ++M) CHECK(ef::applies(mask, bit, M) == ((mask & bit) != 0u && M >= 49 && M <= 64));
    // Up to 48 rows other kernels run. From 65 rows on a second row tile reads the weights again.
    for (int M : {1, 8, 32, 48, 65, 96, 128, 192}) CHECK(!ef::applies(ef::kKnown, ef::kAttention, M) && !ef::applies(ef::kKnown, ef::kMoe, M));
}

int main() {
    unsetenv("DS41_DECODE_EVICT_FIRST");
    CHECK(ef::mask() == 0u && ef::snapshot().known); // default: off
    // Read once: kernels already captured in a graph and later launches must agree.
    setenv("DS41_DECODE_EVICT_FIRST", "3", 1);
    CHECK(ef::mask() == 0u);
    unsetenv("DS41_DECODE_EVICT_FIRST");
    parser();
    row_limits();
    std::puts("test_decode_evict_first_host: OK");
    return 0;
}
