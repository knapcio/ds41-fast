// tests/test_prefill_thresholds_host.cpp: inventory of every row-count threshold in the prefill path.
//
// Prefix park/resume is exact only while a continuation runs the same kernels as the cold chunk
// (include/ds41_prefix_resume.hpp, dispatch_class). A new `M >= N` switch can break that without
// failing any other test, so this test scans the prefill sources for comparisons of a row count
// with a constant and compares them with tests/prefill_thresholds.txt.
//
// When it fails:
//   1. Decide whether the two sides of the new threshold give identical bits. Measure it, on real
//      weights as well: cache-park and cold runs with continuations on each side.
//   2. If they differ, raise kKernelClassMinRows, or make the kernels agree.
//   3. Run `build/test_prefill_thresholds_host --update` and review the diff of the inventory.

#include "ds41_prefill_moe_tma.cuh"
#include "ds41_prefill_pingpong.hpp"
#include "ds41_prefill_w1w3_tiled.cuh"
#include "ds41_prefix_resume.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace pr = ds41::prefix_resume;
namespace fs = std::filesystem;

#define REQUIRE(c)                                                                  \
    do {                                                                            \
        if (!(c)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);       \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

// The class minimum covers every switch between kernels that have their own GEMM or rounding code.
// Ping-pong vs single-batch share the same bits from kKernelClassMinRows (4096) on, and
// prefix_resume_dispatch_thresholds() clamps pp_min_m to min(pingpong_min_rows(), kKernelClassMinRows).
static_assert(pr::kKernelClassMinRows >= ds41::prefill_moe_tma::kMoeTmaW1W3MinMAuto);
static_assert(pr::kKernelClassMinRows >= ds41::prefill_w1w3_p24d::kW1W3P24dMinMAuto);
static_assert(pr::kKernelClassMinRows >= ds41::pingpong::kMinPingPongChunkTokens);
static_assert(ds41::pingpong::kAutoPingPongMinTokens == ds41::pingpong::kGlpPingPongMinTokens);
static_assert(pr::DispatchThresholds{}.kernel_min_m == pr::kKernelClassMinRows);

static const char* kInventory = "tests/prefill_thresholds.txt";

static std::vector<fs::path> sources() {
    std::vector<fs::path> out;
    for (const auto& e : fs::directory_iterator("src/runtime")) {
        const int n = std::atoi(e.path().filename().string().c_str());
        if ((n >= 4 && n <= 15) || (n >= 22 && n <= 29)) out.push_back(e.path());
    }
    const std::regex inc("ds41_(prefill|tp2_prefill_tma|prefix_resume|ced|csa2|engram_dedup|cyclic4|l2pf|lmhead_g16_rt|decode_m192_fast|kv_layout).*\\.(cuh|hpp)");
    for (const auto& e : fs::directory_iterator("include"))
        if (std::regex_match(e.path().filename().string(), inc)) out.push_back(e.path());
    std::sort(out.begin(), out.end());
    return out;
}

static std::string strip_comment(const std::string& l) {
    const size_t p = l.find("//");
    return p == std::string::npos ? l : l.substr(0, p);
}

static std::map<std::string, int> scan() {
    // Row-count variables: whole chunk, half batch (Ma/Mb/mb.m) and sequence-parallel quarter (m_sp).
    const std::string var = "((?:mb[AB]?\\.)?(?:M|M_q|M_cur|cur_M|cur_M_q|M_mhc|M_mhc_q|M_sp|M_sp_stride|M_local|"
                            "Ma|Mb|Ma_sp|Mb_sp|m|m_sp|m_cur|m_total|ma|mb|rows|chunk_tokens|total_tokens|M_total|proj_m))";
    const std::string rhs = "([0-9]{2,5}|(?:\\w+::)*k[A-Z]\\w*|(?:\\w+::)*env_\\w+\\(\\)|(?:\\w+::)*(?:\\w+[.])?\\w*(?:min|max)_(?:m|tokens)\\w*)";
    const std::regex a("(?:^|[^\\w.>])" + var + " *(<=|>=|<|>) *" + rhs);
    const std::regex b("(?:^|[^\\w.])([0-9]{2,5}) *(<=|<) *" + var + "\\b");
    const std::regex c("constexpr +(?:int|int32_t|size_t|uint32_t) +(k\\w*(?:M|Min\\w*|Max\\w*|Rows|Tokens|Chunk\\w*)) *= *([0-9]+)");
    std::map<std::string, int> out;
    for (const auto& p : sources()) {
        std::ifstream in(p);
        REQUIRE(in.good());
        std::string l;
        while (std::getline(in, l)) {
            l = strip_comment(l);
            const std::string f = p.filename().string() + ": ";
            for (std::sregex_iterator i(l.begin(), l.end(), a), e; i != e; ++i)
                ++out[f + (*i)[1].str() + " " + (*i)[2].str() + " " + (*i)[3].str()];
            for (std::sregex_iterator i(l.begin(), l.end(), b), e; i != e; ++i)
                ++out[f + (*i)[1].str() + " " + (*i)[2].str() + " " + (*i)[3].str()];
            for (std::sregex_iterator i(l.begin(), l.end(), c), e; i != e; ++i)
                ++out[f + (*i)[1].str() + " = " + (*i)[2].str()];
        }
    }
    return out;
}

static std::map<std::string, int> load() {
    std::map<std::string, int> out;
    std::ifstream in(kInventory);
    std::string l;
    while (std::getline(in, l)) {
        if (l.empty() || l[0] == '#') continue;
        std::istringstream s(l);
        int n = 0;
        s >> n;
        std::string rest;
        std::getline(s >> std::ws, rest);
        out[rest] = n;
    }
    return out;
}

// The runtime and the Engram store must use the same SP threshold (sp_min_rows_from_env). A second
// parser of DS41_SP_MIN_M, or a second bound for BINV=1, could disagree with it.
static void check_one_sp_threshold() {
    const std::regex copy("getenv\\(\"DS41_SP_MIN_M\"\\)|max(?:<\\w+>)?\\((?:1025, *(?:base|env_sp_min_m)|(?:base|env_sp_min_m\\(\\)), *1025)");
    std::vector<std::string> found;
    for (const char* dir : {"src", "include"})
        for (const auto& e : fs::recursive_directory_iterator(dir)) {
            if (!e.is_regular_file()) continue;
            std::ifstream in(e.path());
            std::string l;
            while (std::getline(in, l))
                if (std::regex_search(strip_comment(l), copy)) found.push_back(e.path().filename().string() + ": " + l);
        }
    const bool ok = found.size() == 1 && found[0].rfind("ds41_prefix_resume.hpp: ", 0) == 0;
    if (!ok)
        for (const auto& f : found) std::fprintf(stderr, "  SP threshold: %s\n", f.c_str());
    REQUIRE(ok);
}

int main(int argc, char** argv) {
    check_one_sp_threshold();
    const auto now = scan();
    REQUIRE(now.size() > 100); // the scan ran in the repository root and the patterns still match
    if (argc > 1 && std::string(argv[1]) == "--update") {
        std::ofstream o(kInventory);
        o << "# Row-count thresholds in the prefill path: <count> <file>: <comparison or constant>\n"
             "# Generated by build/test_prefill_thresholds_host --update. Read the header of\n"
             "# tests/test_prefill_thresholds_host.cpp before you accept a change.\n";
        for (const auto& [k, n] : now) o << n << " " << k << "\n";
        std::printf("wrote %zu entries to %s\n", now.size(), kInventory);
        return 0;
    }
    const auto want = load();
    int bad = 0;
    for (const auto& [k, n] : now) {
        const auto it = want.find(k);
        if (it == want.end() || it->second != n) {
            std::fprintf(stderr, "  new or changed: %s (now %d, recorded %d)\n", k.c_str(), n, it == want.end() ? 0 : it->second);
            ++bad;
        }
    }
    for (const auto& [k, n] : want)
        if (!now.count(k)) { std::fprintf(stderr, "  removed: %s (recorded %d)\n", k.c_str(), n); ++bad; }
    if (bad) {
        std::fprintf(stderr,
            "FAIL: %d prefill row-count thresholds changed. Check that both sides give identical bits\n"
            "on real weights, adjust kKernelClassMinRows if they do not, then run\n"
            "build/test_prefill_thresholds_host --update.\n", bad);
        return 1;
    }
    std::printf("prefill thresholds: %zu entries match, class minimum %d\n", now.size(), pr::kKernelClassMinRows);
    return 0;
}
