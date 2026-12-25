// Fits the layer budgets of DS41_TP2_CAP_PROFILE=routed (`routed_1214_weights` in include/ds41_tp2_memory_budget.hpp).
//
//   fit_layer_budgets curves <name> <warm-up share> <routes.bin>   misses per decode step of every layer, as CSV
//   fit_layer_budgets fit <curves.csv> [source not to fit ...]     the 40 weights, and what they do for every source
//
// routes.bin holds, for every decode step and layer 0 to 39, six little-endian 64-bit words: bit e is set if a verified
// row of the step used expert e. `curves` replays them through the cache directory of the engine with 72, 84, ... 384
// places, for the places of one Spark and of two. `fit` starts from the entropy weights and changes one
// weight at a time, through the solver that the engine uses, while the misses fall. See tools/README.md.
#include "ds41_tp2_expert_cache.hpp"
#include "ds41_tp2_memory_budget.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using ds41::tp2::EvictionPolicy;
constexpr int      kLayers = 40;
constexpr uint32_t kFirst = 72u, kStep = 12u, kPoints = (384u - kFirst) / kStep + 1u;

// The two servers that share the table: experts in RAM while decoding (with the workspace loan on one Spark), floor per layer.
struct Setup { const char* name; uint32_t places, floor; };
constexpr Setup kSetups[2] = {{"one", 5325u, 72u}, {"two", 10720u, 192u}};
// One Spark: the smallest layer limits the rows of a step, so with none of these totals it may get fewer places than from `entropy`.
constexpr uint32_t kTotals[] = {4500u, 4700u, 4908u, 5066u, 5112u, 5169u, 5325u, 5500u, 5800u};

using Bitmap  = std::array<uint64_t, 6>;
using Weights = std::array<double, kLayers>;
using Curve   = std::array<double, kPoints>;
struct Source { std::string name; std::array<Curve, kLayers> misses{}; };

[[noreturn]] void die(const std::string& why) {
    std::fprintf(stderr, "fit_layer_budgets: %s\n", why.c_str());
    std::exit(1);
}

double misses_per_step(const std::vector<Bitmap>& routes, int layer, uint32_t places, size_t warm) {
    const size_t steps = routes.size() / kLayers;
    auto dir = std::make_unique<ds41::tp2::Tp2LayerDirectory>();
    dir->init(static_cast<uint32_t>(layer), places, 0u, EvictionPolicy::CoRouted, 384u, 4u);
    for (uint32_t s = 0u; s < places; ++s) dir->assign_initial(s, static_cast<uint16_t>(s), 257u + (places - 1u - s) * 255u / (places - 1u));
    size_t misses = 0u;
    ds41::tp2::LayerReservation res;
    for (size_t t = 0u; t < steps; ++t) {
        if (!dir->reserve_decode_bitmap(routes[t * kLayers + static_cast<size_t>(layer)].data(), res, true)) die("a step uses more experts than fit");
        if (t >= warm) misses += res.cold_eids.size();
        dir->commit_reservation(res);
    }
    return static_cast<double>(misses) / static_cast<double>(steps - warm);
}

int curves(const std::string& name, double warm_share, const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto bytes = in ? static_cast<size_t>(in.tellg()) : 0u;
    if (bytes == 0u || bytes % (kLayers * sizeof(Bitmap)) != 0u) die(std::string("not a route file: ") + path);
    std::vector<Bitmap> routes(bytes / sizeof(Bitmap));
    in.seekg(0);
    in.read(reinterpret_cast<char*>(routes.data()), static_cast<std::streamsize>(bytes));
    const auto warm = static_cast<size_t>(static_cast<double>(routes.size() / kLayers) * warm_share);

    Source src;
    std::atomic<uint32_t> next{0u};
    std::vector<std::thread> pool;
    for (unsigned k = 0u; k < std::max(1u, std::thread::hardware_concurrency()); ++k) {
        pool.emplace_back([&] {
            for (uint32_t j; (j = next++) < kLayers * kPoints;) {
                const uint32_t l = j / kPoints, p = j % kPoints;
                src.misses[l][p] = misses_per_step(routes, static_cast<int>(l), kFirst + p * kStep, warm);
            }
        });
    }
    for (auto& t : pool) t.join();
    for (int l = 0; l < kLayers; ++l) {
        std::printf("%s,%d", name.c_str(), l);
        for (const double m : src.misses[static_cast<size_t>(l)]) std::printf(",%.4f", m);
        std::putchar('\n');
    }
    return 0;
}

std::vector<Source> read_curves(const char* path) {
    std::ifstream in(path);
    if (!in) die(std::string("cannot read ") + path);
    std::vector<Source> out;
    size_t rows = 0u;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::string name, x;
        std::getline(s, name, ',');
        std::getline(s, x, ',');
        const int l = std::atoi(x.c_str());
        if (l < 0 || l >= kLayers) die("bad line: " + line.substr(0, 60));
        auto it = std::find_if(out.begin(), out.end(), [&](const Source& q) { return q.name == name; });
        if (it == out.end()) {
            out.emplace_back();
            it = out.end() - 1;
            it->name = name;
        }
        for (double& m : it->misses[static_cast<size_t>(l)]) {
            if (!std::getline(s, x, ',')) die("short line: " + line.substr(0, 60));
            m = std::atof(x.c_str());
        }
        ++rows;
    }
    if (out.empty() || rows != out.size() * kLayers) die("incomplete curves");
    return out;
}

std::array<uint32_t, kLayers> solve(const Weights& w, uint32_t places, uint32_t floor) {
    std::array<uint32_t, kLayers> caps{};
    if (!ds41::tp2_budget::compute_layer_caps_for_total_slots(places, w, caps, floor)) die("the solver failed");
    return caps;
}

double cost(const std::array<Curve, kLayers>& misses, const std::array<uint32_t, kLayers>& caps) {
    double sum = 0.0;
    for (size_t l = 0u; l < kLayers; ++l) {
        const double q = std::max(0.0, (static_cast<double>(caps[l]) - kFirst) / kStep);
        const size_t i = std::min<size_t>(static_cast<size_t>(q), kPoints - 2u);
        sum += misses[l][i] + (misses[l][i + 1u] - misses[l][i]) * (q - static_cast<double>(i));
    }
    return sum;
}

int fit(const std::vector<Source>& all, const std::vector<std::string>& skipped) {
    const Weights entropy = ds41::tp2_budget::cap_profile_weights(ds41::tp2_budget::CapProfile::Entropy);
    const auto skip = [&](const Source& s) { return std::find(skipped.begin(), skipped.end(), s.name) != skipped.end(); };
    for (const std::string& name : skipped) {
        if (std::none_of(all.begin(), all.end(), [&](const Source& s) { return s.name == name; })) die("no source " + name);
    }
    if (std::all_of(all.begin(), all.end(), skip)) die("nothing left to fit");

    std::array<uint32_t, std::size(kTotals)> entropy_smallest{};
    for (size_t t = 0u; t < std::size(kTotals); ++t) {
        const auto caps = solve(entropy, kTotals[t], kSetups[0].floor);
        entropy_smallest[t] = *std::min_element(caps.begin(), caps.end());
    }
    // Every source and both servers count the same: their misses relative to those of the entropy weights.
    const auto objective = [&](const Weights& w) {
        uint32_t missing = 0u;
        for (size_t t = 0u; t < std::size(kTotals); ++t) {
            const auto caps = solve(w, kTotals[t], kSetups[0].floor);
            const uint32_t smallest = *std::min_element(caps.begin(), caps.end());
            if (smallest < entropy_smallest[t]) missing = std::max(missing, entropy_smallest[t] - smallest);
        }
        double sum = missing * 0.05;
        for (const Setup& k : kSetups) {
            const auto caps = solve(w, k.places, k.floor), before = solve(entropy, k.places, k.floor);
            for (const Source& s : all) if (!skip(s)) sum += cost(s.misses, caps) / cost(s.misses, before);
        }
        return sum;
    };
    Weights best = entropy;
    double  at   = objective(best);
    for (int pass = 0; pass < 8; ++pass) {
        const double before = at;
        for (size_t l = 0u; l < kLayers; ++l) {
            for (const double factor : {0.5, 0.7, 0.85, 0.95, 1.05, 1.15, 1.4, 2.0}) {
                Weights w = best;
                w[l] = std::round(w[l] * factor * 100.0) / 100.0;
                if (w[l] < 0.02) continue;
                const double o = objective(w);
                if (o < at - 1e-6) {
                    at   = o;
                    best = w;
                }
            }
        }
        if (before - at < 1e-5) break;
    }
    for (size_t l = 0u; l < kLayers; ++l) std::printf("%.2f%s", best[l], l % 8u == 7u ? "\n" : ", ");
    std::printf("same as routed_1214_weights: %s\n\nchange of misses per step against the entropy weights\n",
                best == ds41::tp2_budget::routed_1214_weights() ? "yes" : "no");
    for (const Source& s : all) {
        std::printf("%-16s", s.name.c_str());
        for (const Setup& k : kSetups) {
            std::printf(" %s: %+5.1f %%", k.name, 100.0 * (cost(s.misses, solve(best, k.places, k.floor)) / cost(s.misses, solve(entropy, k.places, k.floor)) - 1.0));
        }
        std::printf("%s\n", skip(s) ? "  (not in the fit)" : "");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "curves") == 0) return curves(argv[2], std::atof(argv[3]), argv[4]);
    if (argc >= 3 && std::strcmp(argv[1], "fit") == 0) return fit(read_curves(argv[2]), {argv + 3, argv + argc});
    die("usage: curves <name> <warm-up share> <routes.bin> | fit <curves.csv> [source not to fit ...]");
}
