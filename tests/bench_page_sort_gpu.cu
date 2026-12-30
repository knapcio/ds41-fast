// tests/bench_page_sort_gpu.cu: is sort_pages (include/ds41_page_sort.cuh) right, and how long does it take? One GB10.
//
// Takes --gib GiB in pages of 2 MiB and sorts them twice: in one call, and in two calls as an engine makes them, the second one
// with 64 known pages of each kind from the first, which lie outside its own range. Then the judges, each with a kernel or
// references of its own:
//   sets    random sets of 128 pages inside a kind against random sets of all pages, read by `read_units`
//           (`tests/page_sort_bench.cuh`): about 258 GB/s is pure, 252 is 3 % wrong, 234 is a plain mix
//   equal   the two sortings against each other
//   slow    --slow N: every page N times beside kind 1 and N times beside kind 2, in random order, medians. Its references come from
//           a table of 24 x 64 pairs read eight times, not from the sorting
// --hold N: N GiB of other memory of this process, written before the pages are taken, as the expert slots of an engine are.
// --warm S: S seconds of reading and computing before the sorting, for a warm GPU.
// --shapes 1: how far apart are equal and different pairs with other ways to read? (warps, rows of a page, their order)
// --raw file: the time of every test of one more sorting.
//
//   bench_page_sort_gpu [--gib N] [--first N] [--slow N] [--shapes 1] [--limit ms] [--seed N] [--csv file] [--raw file] [--hold N] [--warm S]
//                       [--warps N] [--mul N] [--shift N]
//
// On an error the process ends at once and the driver takes the memory back.
// Exit code: 0 all judges agree, 1 they do not, 2 error.

#include "ds41_sort_memory.cuh"
#include "page_sort_bench.cuh"

__global__ void heat(int turns, uint32_t* sink) {
    float a = static_cast<float>(threadIdx.x), b = 0.5f, c = 1.5f, d = 2.5f;
    for (int i = 0; i < turns; ++i) { a = a * 0.999f + 0.1f; b = b * 0.998f + a; c = c * 0.997f + b; d = d * 0.996f + c; }
    if (a + b + c + d == 12345.0f) atomicExch(&sink[threadIdx.x & 63], 1u);
}

// The times of every test of a sorting, for --raw: pages, us.
struct Recorder {
    ps::GpuReader reader; std::FILE* f;
    bool operator()(const uint32_t* pages, int tests, int per, float* us) {
        const bool ok = reader(pages, tests, per, us);
        for (int t = 0; ok && t < tests; ++t) std::fprintf(f, "%d,%u,%u,%.4f\n", per, pages[t * per], pages[t * per + 1], us[t]);
        return ok;
    }
};

int main(int argc, char** argv) {
    long gib = 16, first_gib = 0; int slow = 8, shapes = 0, seed = 1, hold = 0, warm = 0; ps::ReadShape shape; double limit = 5000.0; std::string csv, raw;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--gib")) gib = std::atol(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--slow")) slow = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--shapes")) shapes = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--first")) first_gib = std::atol(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--hold")) hold = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--warm")) warm = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--warps")) shape.warps = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--mul")) shape.mul = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--shift")) shape.shift = static_cast<uint32_t>(std::atoi(argv[i + 1]));
        else if (!std::strcmp(argv[i], "--seed")) seed = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--limit")) limit = std::atof(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--raw")) raw = argv[i + 1];
        else if (!std::strcmp(argv[i], "--csv")) csv = argv[i + 1];
        else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    if (first_gib == 0) first_gib = gib / 2;
    if (first_gib < 4 || gib - first_gib < 4 || slow < 2 || limit <= 0.0 || shape.warps < 1 || shape.warps > 32 || shape.mul % 2 == 0 || hold < 0 || warm < 0 || warm > 60) {
        std::fprintf(stderr, "--first and the rest from 4 GiB, --slow from 2, --limit above 0, --warps 1 to 32, --mul odd, --warm to 60\n"); return 2; }
    const auto available_gib = []() { return static_cast<long>(ds41::sort_memory::available_bytes() >> 30); };
    if (available_gib() < gib + hold + 10) { std::fprintf(stderr, "%ld GiB of memory available, %ld and 10 to spare needed\n", available_gib(), gib + hold); return 2; }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    void* held = nullptr;
    if (hold) { CK(cudaMalloc(&held, static_cast<size_t>(hold) << 30)); CK(cudaMemset(held, 1, static_cast<size_t>(hold) << 30)); CK(cudaDeviceSynchronize()); }
    const size_t n = static_cast<size_t>(gib) * 512, total = n * ps::kPageBytes;
    CUmemAllocationProp ap{};
    ap.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    ap.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    CUdeviceptr va = 0;
    CU(cuMemAddressReserve(&va, total, 1ULL << 30, 0, 0));
    auto t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < n; ++i) { if (i % 512 == 0 && available_gib() < 8) { std::fprintf(stderr, "memory runs out\n"); return 2; } CUmemGenericAllocationHandle h; CU(cuMemCreate(&h, ps::kPageBytes, &ap, 0)); CU(cuMemMap(va + i * ps::kPageBytes, ps::kPageBytes, 0, h, 0)); CU(cuMemRelease(h)); }
    CUmemAccessDesc acc{}; acc.location = ap.location; acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CU(cuMemSetAccess(va, total, &acc, 1));
    std::printf("%zu pages of 2 MiB taken in %.2f s, %d SMs\n", n, since(t0), prop.multiProcessorCount);
    const uint8_t* const base = reinterpret_cast<const uint8_t*>(va);
    std::mt19937 rng(static_cast<unsigned>(seed));
    cudaStream_t st; CK(cudaStreamCreate(&st));
    uint32_t* sink; CK(cudaMalloc(&sink, 256));

    SetSpeed speed;
    auto sets = [&](std::vector<uint32_t> v, int most, bool mix = true) { // GB/s of sets of kSet pages, in random order or as they are
        if (mix) std::shuffle(v.begin(), v.end(), rng);
        v.resize(static_cast<size_t>(std::min(most, static_cast<int>(v.size()) / kSet)) * kSet);
        for (uint32_t& p : v) p += static_cast<uint32_t>(reinterpret_cast<size_t>(base) / ps::kPageBytes);
        return speed(v);
    };
    double gain = 1e9; // the smallest one of all judged ranges: slower kind / sets of both kinds in turn, read right after each other
    // [from, to). A kind with less than a set of pages in it gets pages of the same kind from outside if `all` have common numbers.
    const auto judge = [&](const char* name, const std::vector<uint8_t>& k, size_t from, size_t to, bool all_common) {
        std::vector<uint32_t> of[3], turns, all;
        for (size_t i = from; i < to; ++i) { of[k[i]].push_back(static_cast<uint32_t>(i)); all.push_back(static_cast<uint32_t>(i)); }
        for (int o = 1; o <= 2; ++o) {
            if (all_common && of[o].size() < 4 * kSet) for (size_t i = 0; i < n && of[o].size() < 4 * kSet; ++i) if ((i < from || i >= to) && k[i] == o) of[o].push_back(static_cast<uint32_t>(i));
            std::shuffle(of[o].begin(), of[o].end(), rng);
        }
        for (size_t i = 0; i < std::min(of[1].size(), of[2].size()); ++i) { turns.push_back(of[1][i]); turns.push_back(of[2][i]); }
        const auto a = sets(of[1], 100), b = sets(of[2], 100), u = sets(of[0], 100), x = sets(turns, 100, false), m = sets(all, 100);
        const double g = a.empty() || b.empty() || x.empty() ? 0.0 : std::min(quant(a, .5), quant(b, .5)) / quant(x, .5);
        std::printf("    %s, random sets of 128 pages, GB/s, median (5 %% to 95 %%): kind 1 %.1f (%.1f to %.1f), kind 2 %.1f (%.1f to %.1f), unknown %.1f, both in turn %.1f, all pages %.1f\n",
                    name, quant(a, .5), quant(a, .05), quant(a, .95), quant(b, .5), quant(b, .05), quant(b, .95), quant(u, .5), quant(x, .5), quant(m, .5));
        std::fflush(stdout);
        gain = std::min(gain, g);
        return g;
    };

    if (warm) { // the same multiply-adds in all threads, and pages from all over the memory in between
        std::vector<uint32_t> all(n); for (size_t i = 0; i < n; ++i) all[i] = static_cast<uint32_t>(i);
        const auto from = std::chrono::steady_clock::now();
        while (since(from) < warm) {
            sets(all, 20);
            for (int k = 0; k < 20; ++k) heat<<<8 * prop.multiProcessorCount, 256, 0, st>>>(20000, sink);
            CK(cudaGetLastError()); CK(cudaStreamSynchronize(st));
        }
        std::printf("%d s of load before the sorting, %d GiB held\n", warm, hold);
    }

    // Kinds of 24 + 64 random pages out of all their pairs, read eight times: the references of the slow judge and of --shapes.
    // Not taken from the sorting.
    struct Signs { std::vector<uint32_t> page, list; std::vector<int> side, row, col; };
    auto find_signs = [&](ps::GpuReader& reader) {
        Signs q;
        while (q.page.size() < 88) { const uint32_t p = static_cast<uint32_t>(rng() % n); if (std::find(q.page.begin(), q.page.end(), p) == q.page.end()) q.page.push_back(p); }
        for (int k = 0; k < 1536; ++k) {
            const int a = k % 24, b = (k + k / 24) % 64;
            q.row.push_back(a); q.col.push_back(b);
            q.list.push_back(q.page[static_cast<size_t>(a)]); q.list.push_back(q.page[static_cast<size_t>(24 + b)]);
        }
        std::vector<std::vector<float>> us(8, std::vector<float>(1536));
        for (auto& v : us) if (!reader(q.list.data(), 1536, 2, v.data())) give_up(cudaGetErrorString(reader.error()));
        double m[24][64], x[24], y[64];
        for (size_t i = 0; i < 1536; ++i) { std::vector<double> v; for (auto& u : us) v.push_back(u[i]); m[q.row[i]][q.col[i]] = quant(v, .5); }
        for (int turn = 0; turn < 2; ++turn) {
            for (auto& l : m) { double s = 0; for (double v : l) s += v / 64; for (double& v : l) v -= s; }
            for (int b = 0; b < 64; ++b) { double s = 0; for (auto& l : m) s += l[b] / 24; for (auto& l : m) l[b] -= s; }
        }
        for (int b = 0; b < 64; ++b) y[b] = m[0][b];
        for (int turn = 0; turn < 50; ++turn) {
            double s = 0; for (int a = 0; a < 24; ++a) { x[a] = 0; for (int b = 0; b < 64; ++b) x[a] += m[a][b] * y[b]; s += x[a] * x[a]; } for (double& v : x) v /= std::sqrt(s);
            s = 0; for (int b = 0; b < 64; ++b) { y[b] = 0; for (int a = 0; a < 24; ++a) y[b] += m[a][b] * x[a]; s += y[b] * y[b]; } for (double& v : y) v /= std::sqrt(s);
        }
        for (double v : x) q.side.push_back(v > 0);
        for (double v : y) q.side.push_back(v <= 0);
        return q;
    };

    if (shapes) { // the same 24 x 64 pairs with every shape: distance of the two humps against their width
        ps::GpuReader reader(base, n);
        const Signs q = find_signs(reader);
        std::vector<float> t(1536);
        std::printf("one line a shape: equal and different pairs in us, sd of one test, distance in sd, per sqrt(us) of reading\n");
        struct Row { uint32_t warps, rows, mul, shift; };
        std::vector<Row> table;
        for (uint32_t mul : {1u, 155u, 511u, 513u, 255u, 257u, 767u, 769u, 383u, 641u, 127u, 63u, 1023u}) table.push_back({4, 1024, mul, 0});
        for (uint32_t shift : {1u, 256u, 512u, 768u}) for (uint32_t mul : {1u, 511u}) table.push_back({4, 1024, mul, shift});
        for (uint32_t warps : {3u, 5u, 6u, 8u}) table.push_back({warps, 1024, 511, 0});
        table.push_back({4, 512, 511, 0}); table.push_back({4, 512, 255, 0}); table.push_back({4, 1024, 511, 0});
        for (const auto [warps, rows, mul, shift] : table) {
            reader.shape = {warps, rows, mul, shift};
            if (!reader(q.list.data(), 1536, 2, t.data())) give_up(cudaGetErrorString(reader.error()));
            std::vector<double> of[2], off;
            const auto different = [&q](size_t i) { return q.side[static_cast<size_t>(q.row[i])] != q.side[static_cast<size_t>(24 + q.col[i])]; };
            for (size_t i = 0; i < t.size(); ++i) of[different(i)].push_back(t[i]);
            const double s[2] = {quant(of[0], .5), quant(of[1], .5)};
            for (size_t i = 0; i < t.size(); ++i) off.push_back(std::fabs(t[i] - s[different(i)]));
            const double sd = quant(off, .683);
            std::printf("  warps %2u, rows %4u, order %4u, shift %3u: %6.2f %6.2f us (%4.1f %%), sd %.2f, apart %.2f, per sqrt(us) %.2f\n", warps, rows, mul, shift, s[0], s[1], 100 * (s[1] / s[0] - 1), sd, (s[1] - s[0]) / sd, (s[1] - s[0]) / sd / std::sqrt(0.5 * (s[0] + s[1])));
            std::fflush(stdout);
        }
        finish(reader);
    }

    std::vector<uint8_t> first(n), kinds(n);
    char line[512];
    if (std::FILE* f = raw.empty() ? nullptr : std::fopen(raw.c_str(), "w")) {
        const auto start = std::chrono::steady_clock::now();
        auto elapsed = [start]() { return 1e3 * since(start); };
        Recorder rec{{base, n}, f}; rec.reader.shape = shape; ps::Report r;
        ps::PageSorter<Recorder, decltype(elapsed)> sorter(rec, elapsed, n, limit);
        const bool fine = sorter.run(kinds.data(), r);
        finish(rec.reader);
        ps::print_line(line, sizeof line, r, fine);
        std::printf("raw times written | %s\n", line);
        std::fclose(f);
    }
    // 0: cannot tell, 1: sorted, 2: practically one kind, and a kernel of this file agrees
    const auto call = [&](const char* name, size_t from, size_t count, const ps::Known* known) {
        ps::Report r;
        const bool fine = ps::sort_pages(base + from * ps::kPageBytes, count, limit, kinds.data() + from, &r, known, shape);
        ps::print_line(line, sizeof line, r, fine);
        std::printf("%s: %s | %d tests, %d of them again\n", name, line, r.tests, r.again);
        if (r.broken) give_up("the GPU does not answer");
        std::vector<uint32_t> all(count); for (size_t i = 0; i < count; ++i) all[i] = static_cast<uint32_t>(from + i);
        const double gbps = quant(sets(all, 60), .5);
        std::printf("    random sets of all pages of this call: %.1f GB/s\n", gbps);
        std::fflush(stdout);
        return !fine ? 0 : !r.one_kind ? 1 : gbps > 246.0 ? 2 : 0;
    };
    // Equal kinds in [from, to). The numbers of two sortings may be swapped: `swap` is decided over the whole range that has common
    // numbers, then every part of it has to agree. 0 if less than 95 % of the pages are known in both.
    const auto swapped = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t from, size_t to) {
        size_t same = 0, both = 0; for (size_t i = from; i < to; ++i) if (a[i] && b[i]) { ++both; same += a[i] == b[i]; }
        return 2 * same < both;
    };
    const auto compare = [&](const char* name, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t from, size_t to, bool swap) {
        size_t same = 0, both = 0;
        for (size_t i = from; i < to; ++i) if (a[i] && b[i]) { ++both; same += (a[i] == b[i]) != swap; }
        const double q = static_cast<double>(same) / static_cast<double>(std::max<size_t>(1, both));
        std::printf("    %s: %.2f %% equal of %zu pages known in both, %zu asked\n", name, 100.0 * q, both, to - from);
        return both * 100 < (to - from) * 95 ? 0.0 : q;
    };
    const int whole = call("one call", 0, n, nullptr);
    if (whole == 1) judge("one call", kinds, 0, n, false);
    first = kinds;
    const size_t cut_at = static_cast<size_t>(first_gib) * 512;
    double equal = 1.0, right = 1.0;
    const int one = call("first of two calls", 0, cut_at, nullptr);
    ps::Known known;
    if (one == 1) {
        std::vector<uint32_t> order(cut_at); for (size_t i = 0; i < cut_at; ++i) order[i] = static_cast<uint32_t>(i);
        std::shuffle(order.begin(), order.end(), rng);
        for (const uint32_t p : order) if (kinds[p] && known.page[kinds[p] - 1].size() < 64) known.page[kinds[p] - 1].push_back(base + p * ps::kPageBytes);
    }
    const int two = call(one == 1 ? "second, with known pages" : "second, without known pages", cut_at, n - cut_at, one == 1 ? &known : nullptr);
    const bool together = one == 1 && two == 1; // the numbers of both calls mean the same
    int    own = 1; // the engine sorts twice too, but without pages it knows
    double own_equal = 1.0;
    if (one == 1) {
        const std::vector<uint8_t> with = kinds;
        own = call("second, without known pages", cut_at, n - cut_at, nullptr);
        if (own == 1 && two == 1) own_equal = compare("without against with them", kinds, with, cut_at, n, swapped(kinds, with, cut_at, n));
        kinds = with;
    }
    if (one == 1) judge("first part", kinds, 0, cut_at, together);
    if (two == 1) judge("second part", kinds, cut_at, n, together);
    // Every sorted part against another answer for it. A part of one kind has its own speed as the proof.
    const auto against = [&](const std::vector<uint8_t>& other) {
        double worst = 1.0;
        const bool all = together && swapped(kinds, other, 0, n);
        if (one == 1) worst = std::min(worst, compare("first part", kinds, other, 0, cut_at, together ? all : swapped(kinds, other, 0, cut_at)));
        if (two == 1) worst = std::min(worst, compare("second part", kinds, other, cut_at, n, together ? all : swapped(kinds, other, cut_at, n)));
        return worst;
    };
    if (whole == 1) { std::printf("    two calls against one:\n"); equal = against(first); }
    bool judged = false;

    // The slow judge also runs if a sorting failed: then it tells whether there was something to find.
    t0 = std::chrono::steady_clock::now();
    ps::GpuReader reader(base, n);
    reader.shape = shape;
    const Signs signs = find_signs(reader);
    std::vector<uint32_t> ref[2];
    for (size_t i = 0; i < signs.page.size(); ++i) ref[signs.side[i]].push_back(signs.page[i]);
    std::printf("slow judge: %zu and %zu references of its own\n", ref[0].size(), ref[1].size());
    if (ref[0].size() >= 16 && ref[1].size() >= 16) {
        const size_t passes = static_cast<size_t>(2 * slow);
        std::vector<float> all(n * passes), us(n), part;
        std::vector<uint32_t> order(n), list(2 * n); for (size_t i = 0; i < n; ++i) order[i] = static_cast<uint32_t>(i);
        for (size_t turn = 0; turn < passes; ++turn) { // even turns beside kind 1, odd ones beside kind 2
            std::shuffle(order.begin(), order.end(), rng);
            auto& q = ref[turn & 1]; std::shuffle(q.begin(), q.end(), rng);
            size_t cursor = 0;
            for (size_t i = 0; i < n; ++i) { if (q[cursor % q.size()] == order[i]) ++cursor; list[2 * i] = order[i]; list[2 * i + 1] = q[cursor++ % q.size()]; }
            if (!reader(list.data(), static_cast<int>(n), 2, us.data())) give_up(cudaGetErrorString(reader.error()));
            for (size_t i = 0; i < n; i += 512) { // each value against the mean of the undisturbed tests among 512 in random order
                const size_t e = std::min(n, i + 512) ; const size_t b = e - std::min<size_t>(512, e);
                part.assign(us.begin() + static_cast<std::ptrdiff_t>(b), us.begin() + static_cast<std::ptrdiff_t>(e));
                std::nth_element(part.begin(), part.begin() + static_cast<std::ptrdiff_t>(part.size() / 2), part.end());
                const float mid = part[part.size() / 2]; double sum = 0.0; int count = 0;
                for (const float v : part) if (std::fabs(v - mid) < 0.12f * mid) { sum += v; ++count; }
                for (size_t t = i; t < e; ++t) all[order[t] * passes + turn] = us[t] - static_cast<float>(sum / std::max(1, count));
            }
        }
        const auto score = [&](size_t page, int half) { // median beside kind 2 minus median beside kind 1. half 0, 1: every other pair of turns, 2: all
            std::vector<double> v[2];
            for (size_t t = 0; t < passes; ++t) if (half == 2 || static_cast<int>((t >> 1) & 1) == half) v[t & 1].push_back(all[page * passes + t]);
            const auto median = [](std::vector<double>& x) { std::sort(x.begin(), x.end()); return 0.5 * (x[(x.size() - 1) / 2] + x[x.size() / 2]); };
            return median(v[1]) - median(v[0]);
        };
        std::vector<double> diff(n), half[2] = {std::vector<double>(n), std::vector<double>(n)};
        for (size_t i = 0; i < n; ++i) { diff[i] = score(i, 2); half[0][i] = score(i, 0); half[1][i] = score(i, 1); }
        const double lo = quant(diff, .001), hi = quant(diff, .999); int bin[40] = {0};
        if (!(hi > lo)) { std::printf("    all pages read alike\nFAIL\n"); return 1; }
        for (double d : diff) bin[std::clamp(static_cast<int>((d - lo) / (hi - lo) * 40), 0, 39)]++;
        std::printf("    %d times beside each kind, %.1f s, us beside kind 2 minus us beside kind 1, %.2f to %.2f:", slow, since(t0), lo, hi); for (int b : bin) std::printf(" %d", b);
        int best = 12; for (int b = 12; b < 28; ++b) if (bin[b] < bin[best]) best = b;
        const double cut = lo + (best + 0.5) / 40 * (hi - lo);
        std::vector<uint8_t> truth(n); size_t split = 0;
        for (size_t i = 0; i < n; ++i) { truth[i] = diff[i] > cut ? 1 : 2; split += (half[0][i] > cut) != (half[1][i] > cut); }
        std::printf("\n    its two halves differ in %.2f %% of the pages\n", 100.0 * static_cast<double>(split) / static_cast<double>(n));
        const double before = gain, own_gain = judge("slow judge", truth, 0, n, false);
        gain = before; // that of the sortings
        judged = own_gain >= 1.05 && split <= n / 50;
        if (!judged) std::printf("    it is not sure itself\n");
        else {
            if (whole == 1) right = compare("one call against the slow judge", first, truth, 0, n, swapped(first, truth, 0, n));
            right = std::min(right, against(truth));
        }
        if (std::FILE* f = csv.empty() ? nullptr : std::fopen(csv.c_str(), "w")) { for (size_t i = 0; i < n; ++i) std::fprintf(f, "%zu,%d,%d,%d,%.3f,%.3f\n", i, first[i], kinds[i], truth[i], half[0][i], half[1][i]); std::fclose(f); }
    }
    else std::printf("    it has too few references of one kind\n");
    finish(reader);
    // Whatever was sorted has to be judged. If all answers are "one kind", their speed is the proof.
    const bool sorted = whole == 1 || one == 1 || two == 1, pass = whole && one && two && own && own_equal > 0.99 && (!sorted || (judged && gain > 1.05 && gain < 1e8 && equal > 0.99 && right > 0.99));
    CK(cudaStreamDestroy(st)); CK(cudaFree(sink));
    CU(cuMemUnmap(va, total)); CU(cuMemAddressFree(va, total)); if (held) CK(cudaFree(held));
    std::printf("%s: answers %d %d %d %d (0 cannot tell, 1 sorted, 2 one kind)", pass ? "PASS" : "FAIL", whole, one, two, own);
    if (gain < 1e8) std::printf(", a kind is faster than both in turn by %.1f %% at least", 100.0 * (gain - 1.0));
    if (whole == 1 && (one == 1 || two == 1)) std::printf(", two calls equal to one %.2f %%", 100.0 * equal);
    if (judged) std::printf(", equal to the slow judge %.2f %%", 100.0 * right); else std::printf(", the slow judge has no answer");
    std::printf("\n");
    return pass ? 0 : 1;
}
