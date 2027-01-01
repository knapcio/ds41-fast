// spinwfe: low-power waits for sparknet's two polling threads inside an UNMODIFIED ds41-fast release library,
// by LD_PRELOAD. No engine rebuild. A stopgap until the idle loops themselves can wait (see README.md here).
//
// sparknet v0.8.0 (compiled into libds41_fast.so) runs two host threads per rank, "sparknet-proxy" and
// "sparknet-mesh", that poll a doorbell flat out while tokens are generated. Both call
// clock_gettime(CLOCK_MONOTONIC_RAW) once every 64 empty polls (idle_now_ns() in _roce_proxy.c). This shim hooks
// that call: on those two threads only, it first waits in WFET (ARMv8.7 timed wait, core clock-gated) for at most
// SPINWFE_NS nanoseconds, then returns the time as usual. Everything else in the process is untouched; the protocol
// is untouched (the loops already tolerate being away: they sleep 3 ms when idle). Timing only.
//
//   SPINWFE_NS=<ns>      wait per hook, 0 = off (default 0). Clamped to 100000.
//   SPINWFE_CONF=<file>  optional live knob: first integer in the file replaces SPINWFE_NS, re-read about once a second.
// Off, a CPU without FEAT_WFxT, or any other thread: the original behaviour, one extra branch per clock_gettime.
//
// Build: gcc -O2 -fPIC -shared -Wall -o libspinwfe.so spinwfe.c -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <stdarg.h>
#include <linux/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int (*real_clock_gettime)(clockid_t, struct timespec *);
static int (*real_setname)(pthread_t, const char *);
static __thread int t_poller;          // 1 on a sparknet polling thread
static int g_ok;                        // CPU has WFxT
static uint64_t g_frq = 1000000000ull;  // CNTFRQ
static volatile int64_t g_ticks;        // wait length in counter ticks, 0 = off
static volatile uint64_t g_last_reload;
static const char *g_conf;
static volatile uint64_t g_waits;

static void set_ns(long ns) {
    if (ns < 0) ns = 0;
    if (ns > 100000) ns = 100000;
    int64_t t = (int64_t)((uint64_t)ns * g_frq / 1000000000ull);
    if (ns > 0 && t <= 0) t = 1;
    g_ticks = g_ok ? t : 0;
}
static void reload(void) {
    if (!g_conf) return;
    FILE *f = fopen(g_conf, "r");
    long a;
    if (!f) return;
    if (fscanf(f, "%ld", &a) == 1) set_ns(a);
    fclose(f);
}
__attribute__((constructor)) static void init(void) {
    real_clock_gettime = dlsym(RTLD_NEXT, "clock_gettime");
    real_setname = dlsym(RTLD_NEXT, "pthread_setname_np");
#if defined(__aarch64__)
    g_ok = (getauxval(AT_HWCAP2) & (1UL << 31)) != 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(g_frq));
#endif
    const char *e = getenv("SPINWFE_NS");
    g_conf = getenv("SPINWFE_CONF");
    set_ns(e ? atol(e) : 0);
    reload();
    fprintf(stderr, "[spinwfe] loaded: wfxt=%d wait=%ld ns conf=%s (threads sparknet-proxy, sparknet-mesh)\n",
            g_ok, (long)((uint64_t)g_ticks * 1000000000ull / g_frq), g_conf ? g_conf : "-");
}
static int is_poller(const char *n) {
    return n && (strncmp(n, "sparknet-proxy", 14) == 0 || strncmp(n, "sparknet-mesh", 13) == 0);
}
int pthread_setname_np(pthread_t th, const char *name) {
    if (!real_setname) real_setname = dlsym(RTLD_NEXT, "pthread_setname_np");
    if (pthread_equal(th, pthread_self())) t_poller = is_poller(name);
    return real_setname(th, name);
}
int prctl(int option, ...) {
    va_list ap; va_start(ap, option);
    unsigned long a2 = va_arg(ap, unsigned long), a3 = va_arg(ap, unsigned long), a4 = va_arg(ap, unsigned long), a5 = va_arg(ap, unsigned long);
    va_end(ap);
    if (option == PR_SET_NAME) t_poller = is_poller((const char *)a2);
    return (int)syscall(SYS_prctl, option, a2, a3, a4, a5);
}
int clock_gettime(clockid_t clk, struct timespec *ts) {
    if (!real_clock_gettime) real_clock_gettime = dlsym(RTLD_NEXT, "clock_gettime");
#if defined(__aarch64__)
    if (t_poller && clk == CLOCK_MONOTONIC_RAW) {
        uint64_t now;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (g_conf && now - g_last_reload > g_frq) { g_last_reload = now; reload(); }
        const int64_t t = g_ticks;
        if (t > 0) {
            const uint64_t dl = now + (uint64_t)t;
            __asm__ volatile("mov x9, %0\n.inst 0xd5031009" : : "r"(dl) : "x9");   // wfet x9
            g_waits++;
        }
    }
#endif
    return real_clock_gettime(clk, ts);
}
uint64_t spinwfe_waits(void) { return g_waits; }
