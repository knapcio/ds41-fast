# spinwfe: low-power waits for sparknet's polling threads

An `LD_PRELOAD` shim for ARM64 hosts with `FEAT_WFxT` (DGX Spark / GB10). It needs no engine rebuild and works with the release binaries.

## Why

With `DS41_HOST_WFET=1` the engine's own ring, control and Engram loops can wait in `WFET`. The two host threads of the sparknet transport, `sparknet-proxy` and `sparknet-mesh`, cannot: they poll a doorbell flat out for as long as tokens are generated, and no `DS41_*` setting reaches them. On a four-node `ring4` cluster (v0.22.0, sparknet v0.8.0) each of the two threads used one full P-core on every rank, whatever the load.

Both loops call `clock_gettime(CLOCK_MONOTONIC_RAW)` once every 64 empty polls. The shim hooks that one call. On those two threads only, it first waits in `WFET` for at most `SPINWFE_NS` nanoseconds and then returns the time as usual. Nothing else in the process is changed, and only timing changes: the loops already sleep 3 ms at a time when idle, so a wait of a few microseconds is within what they tolerate.

## Build and use

```bash
gcc -O2 -fPIC -shared -Wall -o libspinwfe.so tools/spinwfe/spinwfe.c -ldl -lpthread
```

Copy `libspinwfe.so` to the same path on every node and add it to `DS41_ENV` in `cluster.conf`:

```bash
LD_PRELOAD=/path/to/libspinwfe.so SPINWFE_NS=5000
```

- `SPINWFE_NS` is the wait per hook in nanoseconds. `0` is off (the default); the value is clamped to 100000.
- `SPINWFE_CONF=/path/to/file` is optional. The first integer in that file replaces `SPINWFE_NS` and is read again about once a second, so the wait can be tuned or turned off on a running engine.
- Every rank prints `[spinwfe] loaded: wfxt=1 wait=5000 ns ...` at start. `wfxt=0` means the CPU lacks `FEAT_WFxT` and the shim does nothing.

## Measured

Four GB10 nodes, `ring4`, 16 streams decoding, busy P-cores per rank from PMU cycles:

| `SPINWFE_NS` | Engine process | The two sparknet threads | 16-stream decode |
| ---: | ---: | ---: | ---: |
| 0 (off) | 4.5 cores | 2.00 cores | 311 to 315 tok/s |
| 1000 | 3.2 cores | | same |
| 2000 | 2.9 cores | | same |
| 5000 | 2.7 cores | 0.21 cores | same |

Decode speed did not change at any setting. [Opt-in low-CPU and power tuning](../../docs/switchless-ring.md#opt-in-low-cpu-and-power-tuning) has the engine settings that go with it.

Measure with PMU cycles, not `top`: a thread waiting in `WFET` still counts as running. On GB10 use the P-core PMU, for example `perf stat -e armv8_pmuv3_1/cycles/ -t <tid> -- sleep 5`.

## Test without an engine

`spintest.c` stands in for the two loops (and runs one thread with another name as a control):

```bash
gcc -O2 -Wall -o spintest tools/spinwfe/spintest.c -lpthread
./spintest 3
LD_PRELOAD=./libspinwfe.so SPINWFE_NS=2000 ./spintest 3
```

With the shim, the two named threads poll 13 to 18 times less often at 1000 ns, the mean delay until a doorbell is noticed grows by 0.3 to 0.5 µs, and the third thread is unchanged.

## Limits

- It depends on sparknet calling `clock_gettime(CLOCK_MONOTONIC_RAW)` in its idle loops and on the two thread names. Measure cycles again after any sparknet update. If the hook no longer matches, the shim does nothing; it cannot break the transport.
- It is a stopgap. The clean fix is a timed wait inside the idle loops of `dgx-spark-networking` itself.
