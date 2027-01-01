// Stand-in for sparknet's two polling loops: spins on a word, clock_gettime every 64 empty polls (as _roce_proxy.c does).
// usage: spintest <seconds>   (run with and without LD_PRELOAD=./libspinwfe.so; compare cycles with perf stat)
#define _GNU_SOURCE
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <time.h>
static atomic_uint door; static atomic_int run = 1; static atomic_ullong polls[3], seen[3], latsum[3];
static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC_RAW, &t); return t.tv_sec * 1000000000ull + t.tv_nsec; }
static atomic_ullong rung_at;
static void *poll(void *a) {
    long id = (long)a; unsigned last = 0; uint64_t idle = 0, lp = 0;
    if (id == 0) pthread_setname_np(pthread_self(), "sparknet-proxy");
    else if (id == 1) prctl(PR_SET_NAME, "sparknet-mesh", 0, 0, 0);
    else pthread_setname_np(pthread_self(), "other-thread");
    while (atomic_load_explicit(&run, memory_order_relaxed)) {
        unsigned s = atomic_load_explicit(&door, memory_order_acquire);
        if (s == last) { idle++; lp++; if ((idle & 63u) == 0) (void)now_ns(); continue; }
        last = s; idle = 0; seen[id]++;
        if (id < 2) { struct timespec r; extern int __clock_gettime(clockid_t, struct timespec *); __clock_gettime(CLOCK_MONOTONIC_RAW, &r);
            latsum[id] += r.tv_sec * 1000000000ull + r.tv_nsec - atomic_load(&rung_at); }
    }
    polls[id] = lp;
    return NULL;
}
int main(int c, char **v) {
    int secs = c > 1 ? atoi(v[1]) : 3; pthread_t th[3];
    for (long i = 0; i < 3; i++) pthread_create(&th[i], NULL, poll, (void *)i);
    struct timespec nap = {0, 2000000}; int rings = 0;   // ring the doorbell every 2 ms
    for (int i = 0; i < secs * 500; i++) { nanosleep(&nap, NULL); struct timespec r; extern int __clock_gettime(clockid_t, struct timespec *); __clock_gettime(CLOCK_MONOTONIC_RAW, &r);
        atomic_store(&rung_at, r.tv_sec * 1000000000ull + r.tv_nsec); atomic_fetch_add(&door, 1); rings++; }
    nanosleep(&nap, NULL); run = 0; for (int i = 0; i < 3; i++) pthread_join(th[i], NULL);
    const char *n[3] = {"sparknet-proxy", "sparknet-mesh", "other-thread"};
    for (int i = 0; i < 3; i++) printf("%-15s polls/s %10llu  doorbells seen %llu/%d  mean notice delay %llu ns\n", n[i], (unsigned long long)polls[i] / secs, (unsigned long long)seen[i], rings, seen[i] && i < 2 ? (unsigned long long)(latsum[i] / seen[i]) : 0ull);
    return 0;
}
