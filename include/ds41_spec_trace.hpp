// include/ds41_spec_trace.hpp: one JSON line per decode step, for offline studies of the draft policy.
//
// Test only, rank 0 only, off unless DS41_SPEC_TRACE names a file. The lines hold token ids of prompts and answers.
//   DS41_SPEC_TRACE=<file>        "req" line per request (prompt, temperature, seed), then one line per step
//   DS41_SPEC_TRACE_ROOT=<K,...>  (not for sampling with exact token or block verification, whose text needs its drafts)
//                                 draft K tokens at every position but verify none of them, so that the file has the
//                                 drafts for every position of the text. Request number i takes entry i of the list.
// The output of a request does not depend on either setting. Steps of several requests get a shorter line without
// tokens: rows, times, reads, and per request the survival of each draft, how many were verified and accepted.
#ifndef DS41_SPEC_TRACE_HPP
#define DS41_SPEC_TRACE_HPP

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace ds41::spec_trace {

inline constexpr int kMaxK = 8;

inline double ms_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) noexcept {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Depths of DS41_SPEC_TRACE_ROOT, 1 to 8 each. Anything else in the list is skipped.
inline std::vector<int> parse_roots(const char* e) {
    std::vector<int> out;
    for (const char* p = e; p != nullptr && *p != '\0';) {
        char* end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) { ++p; continue; }
        if (v >= 1 && v <= kMaxK) out.push_back(static_cast<int>(v));
        p = end;
    }
    return out;
}

struct Step {
    using Clock = std::chrono::steady_clock;
    uint64_t req = 0;
    int      pos = 0;            // position of the first token of this step
    char     source = '-';       // n: drafter, p: prompt lookup, c: other copies, -: none
    int      drafted = 0;        // drafts before any pruning
    int32_t  draft[kMaxK]{};
    float    conf[kMaxK]{};
    bool     has_top = false;    // the three best candidates of each depth and their probabilities
    int32_t  prim[kMaxK]{}, sib[kMaxK]{}, sib2[kMaxK]{};
    double   p1[kMaxK]{}, p2[kMaxK]{}, p3[kMaxK]{};
    int      copy_match = 0, copy_n = 0; // what prompt lookup offers here, used or not
    int32_t  copy[kMaxK]{};
    int      verified = 0, neural = 0, rows = 1, accepted = 0, forks = 0;
    bool     fork_hit = false;
    std::vector<int32_t> emitted;
    double   p_cold = 0.0;
    Clock::time_point begin{}, draft0{}, draft1{}, fwd0{}, fwd1{};
};

// A step of several requests.
struct BatchStep {
    struct Request {
        uint64_t req = 0;
        char     source = '-';      // n: drafter, p: prompt lookup, c: other copies, -: none
        int      drafted = 0;       // drafts with a survival estimate
        float    survival[kMaxK]{};
        int      verified = 0, accepted = 0, emitted = 0;
    };
    int    rows = 0;                // verified rows with the roots
    int    drafters = 0, depth = 0; // requests and depth of the draft pass
    double p_cold = 0.0;
    Step::Clock::time_point begin{}, fwd0{}, fwd1{};
    std::vector<Request> requests;
};

class Tracer {
public:
    Tracer() = default;
    Tracer(const Tracer&) = delete;
    Tracer& operator=(const Tracer&) = delete;
    ~Tracer() { if (f_) std::fclose(f_); }

    void open_from_env() {
        const char* path = std::getenv("DS41_SPEC_TRACE");
        if (f_ || !path || path[0] == '\0') return;
        f_ = std::fopen(path, "w");
        if (f_) roots_ = parse_roots(std::getenv("DS41_SPEC_TRACE_ROOT"));
    }
    bool on() const noexcept { return f_ != nullptr; }

    // Draft depth of this request in root mode, 0 in a normal trace.
    int root_depth(uint64_t req) {
        if (!f_ || roots_.empty()) return 0;
        note_request(req);
        return roots_[(seen_ - 1u) % roots_.size()];
    }

    template <typename Prompt>
    void begin_request(uint64_t req, const Prompt& prompt, float temperature, uint64_t seed) {
        if (!f_ || (header_req_ == req && header_valid_)) return;
        note_request(req);
        header_req_ = req;
        header_valid_ = true;
        std::fprintf(f_, "{\"req\":%llu,\"T\":%.3f,\"seed\":%llu,\"root\":%d,\"prompt\":", static_cast<unsigned long long>(req),
                     static_cast<double>(temperature), static_cast<unsigned long long>(seed), root_depth(req));
        list(prompt.data(), static_cast<int>(prompt.size()));
        std::fputs("}\n", f_);
        have_end_ = false;
    }

    // `lookups` and `misses` are the running totals of the expert cache, `read_bytes` the bytes read ahead.
    void write(const Step& s, uint64_t lookups, uint64_t misses, uint64_t wait_ns) {
        if (!f_) return;
        const auto now = Step::Clock::now();
        std::fprintf(f_, "{\"r\":%llu,\"p\":%d,\"src\":\"%c\",\"kd\":%d,\"d\":", static_cast<unsigned long long>(s.req), s.pos,
                     s.source, s.drafted);
        list(s.draft, s.drafted);
        std::fputs(",\"c\":", f_);
        list(s.conf, s.drafted);
        if (s.has_top) {
            std::fputs(",\"prim\":", f_); list(s.prim, s.drafted);
            std::fputs(",\"sib\":", f_);  list(s.sib, s.drafted);
            std::fputs(",\"sib2\":", f_); list(s.sib2, s.drafted);
            std::fputs(",\"p1\":", f_);   list(s.p1, s.drafted);
            std::fputs(",\"p2\":", f_);   list(s.p2, s.drafted);
            std::fputs(",\"p3\":", f_);   list(s.p3, s.drafted);
        }
        std::fprintf(f_, ",\"cm\":%d,\"cd\":", s.copy_match);
        list(s.copy, s.copy_n);
        std::fprintf(f_, ",\"kv\":%d,\"kn\":%d,\"m\":%d,\"acc\":%d,\"nf\":%d,\"fh\":%d,\"e\":", s.verified, s.neural, s.rows,
                     s.accepted, s.forks, s.fork_hit ? 1 : 0);
        list(s.emitted.data(), static_cast<int>(s.emitted.size()));
        // Milliseconds: since the last step ended, plan, draft, prepare, verify pass, commit.
        std::fprintf(f_, ",\"t\":[%.3f,%.3f,%.3f,%.3f,%.3f,%.3f],\"lk\":%llu,\"ms\":%llu,\"nw\":%.3f,\"pc\":%.4f}\n",
                     have_end_ ? ms_between(end_, s.begin) : -1.0, ms_between(s.begin, s.draft0), ms_between(s.draft0, s.draft1),
                     ms_between(s.draft1, s.fwd0), ms_between(s.fwd0, s.fwd1), ms_between(s.fwd1, now),
                     static_cast<unsigned long long>(lookups - lookups_), static_cast<unsigned long long>(misses - misses_),
                     static_cast<double>(wait_ns - wait_ns_) * 1e-6, s.p_cold);
        lookups_ = lookups;
        misses_ = misses;
        wait_ns_ = wait_ns;
        if ((++lines_ & 15u) == 0u || s.emitted.size() != static_cast<size_t>(s.accepted) + 1u) std::fflush(f_);
        end_ = Step::Clock::now();
        have_end_ = true;
    }

    void write(const BatchStep& s, uint64_t lookups, uint64_t misses, uint64_t wait_ns) {
        if (!f_) return;
        const auto now = Step::Clock::now();
        std::fprintf(f_, "{\"C\":%zu,\"m\":%d,\"nb\":%d,\"kb\":%d,\"q\":[", s.requests.size(), s.rows, s.drafters, s.depth);
        bool first = true;
        for (const auto& r : s.requests) {
            std::fprintf(f_, "%s{\"r\":%llu,\"src\":\"%c\",\"sv\":", first ? "" : ",",
                         static_cast<unsigned long long>(r.req), r.source);
            list(r.survival, r.drafted);
            std::fprintf(f_, ",\"k\":%d,\"a\":%d,\"e\":%d}", r.verified, r.accepted, r.emitted);
            first = false;
        }
        // Milliseconds: since the last step ended, up to the verify pass, verify pass, commit.
        std::fprintf(f_, "],\"t\":[%.3f,%.3f,%.3f,%.3f],\"lk\":%llu,\"ms\":%llu,\"nw\":%.3f,\"pc\":%.4f}\n",
                     have_end_ ? ms_between(end_, s.begin) : -1.0, ms_between(s.begin, s.fwd0), ms_between(s.fwd0, s.fwd1),
                     ms_between(s.fwd1, now), static_cast<unsigned long long>(lookups - lookups_),
                     static_cast<unsigned long long>(misses - misses_), static_cast<double>(wait_ns - wait_ns_) * 1e-6, s.p_cold);
        lookups_ = lookups;
        misses_ = misses;
        wait_ns_ = wait_ns;
        if ((++lines_ & 15u) == 0u) std::fflush(f_);
        end_ = Step::Clock::now();
        have_end_ = true;
    }

private:
    void note_request(uint64_t req) noexcept {
        if (seen_ == 0u || last_req_ != req) { last_req_ = req; ++seen_; }
    }
    void put(int32_t v) { std::fprintf(f_, "%d", v); }
    void put(float v)   { std::fprintf(f_, "%.5g", static_cast<double>(v)); }
    void put(double v)  { std::fprintf(f_, "%.5g", v); }
    template <typename T> void list(const T* v, int n) {
        std::fputc('[', f_);
        for (int i = 0; i < n; ++i) {
            if (i) std::fputc(',', f_);
            put(v[i]);
        }
        std::fputc(']', f_);
    }

    std::FILE* f_ = nullptr;
    std::vector<int> roots_;
    uint64_t last_req_ = 0, seen_ = 0, header_req_ = 0, lines_ = 0;
    uint64_t lookups_ = 0, misses_ = 0, wait_ns_ = 0;
    bool header_valid_ = false, have_end_ = false;
    Step::Clock::time_point end_{};
};

} // namespace ds41::spec_trace

#endif // DS41_SPEC_TRACE_HPP
