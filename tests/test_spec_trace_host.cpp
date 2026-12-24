// Host test of include/ds41_spec_trace.hpp: list parser, root depths per request, one valid JSON line per step.
#include "ds41_spec_trace.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

using namespace ds41::spec_trace;

int main() {
    assert(parse_roots(nullptr).empty() && parse_roots("").empty() && parse_roots("0,9,x").empty());
    assert((parse_roots("5,8") == std::vector<int>{5, 8}));

    unsetenv("DS41_SPEC_TRACE");
    { Tracer off; off.open_from_env(); assert(!off.on() && off.root_depth(1) == 0); }

    const std::string path = std::string(std::getenv("TMPDIR") ? std::getenv("TMPDIR") : "/tmp") + "/ds41_spec_trace_test.jsonl";
    setenv("DS41_SPEC_TRACE", path.c_str(), 1);
    setenv("DS41_SPEC_TRACE_ROOT", "5,7", 1);
    {
        Tracer t;
        t.open_from_env();
        assert(t.on());
        const std::vector<int32_t> prompt{1, 2, 3};
        assert(t.root_depth(10) == 5 && t.root_depth(10) == 5);
        t.begin_request(10, prompt, 0.0f, 7);
        t.begin_request(10, prompt, 0.0f, 7); // written once
        Step s;
        s.req = 10; s.pos = 3; s.source = 'n'; s.drafted = 2; s.draft[0] = 4; s.draft[1] = 5; s.conf[0] = 0.5f;
        s.emitted = {4};
        t.write(s, 100, 10, 2000000);
        t.write(s, 150, 12, 3000000);
        assert(t.root_depth(11) == 7 && t.root_depth(12) == 5);
    }
    std::ifstream f(path);
    const std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    assert(std::count(all.begin(), all.end(), '\n') == 3);
    assert(all.find("{\"req\":10,\"T\":0.000,\"seed\":7,\"root\":5,\"prompt\":[1,2,3]}") == 0);
    assert(all.find("\"d\":[4,5],\"c\":[0.5,0]") != std::string::npos);
    assert(all.find("\"lk\":50,\"ms\":2,\"nw\":1.000") != std::string::npos); // differences, not totals
    std::remove(path.c_str());
    std::cout << "spec_trace: all tests passed\n";
    return 0;
}
