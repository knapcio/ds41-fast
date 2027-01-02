# Running ds41-fast

This guide builds the CUDA library and Rust frontend once, packs the model, and runs one server across one to four DGX Sparks. Only rank 0 listens for HTTP on `127.0.0.1:8199`. The other ranks run in worker mode.

**Everything here applies to every topology**, unless a line says otherwise. Cables, addresses and limits are on the page of your topology:

| Topology | Page |
| :--- | :--- |
| Four Sparks with a switch | [tp4.md](tp4.md) |
| Four Sparks in a cable ring | [switchless-ring.md](switchless-ring.md) |
| Three Sparks | [tp3.md](tp3.md) |
| Two Sparks | [tp2.md](tp2.md) |
| One Spark | [tp1.md](tp1.md) |

- **New install:** follow [From Hugging Face to the first request](#from-hugging-face-to-the-first-request).
- **Already on an earlier version:** follow [Upgrading from an earlier version](#upgrading-from-an-earlier-version).
- **Want the published benchmark numbers:** use the [fast profile](#fast-profile-the-published-numbers).
- **Multi-turn coding agents:** [prefix caching](#multi-turn-prefix-caching) is on by default.
- **Vision or steering:** see [Vision and opt-in features](#vision-and-opt-in-features).

## Verified NVIDIA DGX Spark stack

| Component | Version or configuration |
| --- | --- |
| Hardware | NVIDIA DGX Spark GB10, one rank per node |
| OS | NVIDIA DGX OS 7.5.0 (Ubuntu 24.04.3 LTS, ARM64) |
| Kernel | 6.17.0-1032-nvidia |
| GPU driver | 595.91.07 |
| CUDA Toolkit | 13.0.88 (default); 13.5.79 as an [optional build](#optional-side-by-side-cuda-13579-build-ptx-9192) |
| cuBLASLt runtime | 13.1.1.3 (CUDA 13.0) or 13.11.0.59 (CUDA 13.5), detected at startup |
| RDMA / RoCE | rdma-core 50.0 / ConnectX-7 200G RoCEv2 |
| Compilers and Python | g++ 13.3.0, rustc 1.100.0, Python 3.12.3 |

**Kernel 7.0:** other owners report [7 to 9 GiB less memory](https://forums.developer.nvidia.com/t/383222) with 7.0.0-1019-nvidia. This has not been measured for ds41-fast. That kernel reserves memory for Kexec HandOver by default, unless `kho=off` is on the kernel command line; the configurations of 7.0.0-1025 and 7.0.0-1027 leave it off. [`scripts/fleet-doctor.py`](../scripts/fleet-doctor.py) warns when the reservation is or may be on, or when a Spark has clearly less memory than usual. It is only a warning and stops nothing.

<a id="upgrading-from-v060-or-v07x"></a>

## Upgrading from an earlier version

**No repacking is needed.** Keep your existing packs and Engram tables. Update `ds41-serve`, `libds41_fast.so`, and the launcher `scripts/` directory together.

**v0.22.1 has startup protocol revision 31 (prefix-resume protocol 9), v0.22.0 has 31 (prefix-resume 8), v0.21.0 has 30, v0.20.4 has 29, v0.20.3 has 28; v0.20.1 and v0.20.2 have 27.** Upgrade all ranks together: the launcher checks binary hashes across all nodes, and v0.22.1 refuses to start with v0.22.0 or older.

**Always update both files together, on every node.** Since v0.20.0 the server and the library refuse to run with one of v0.19.0 or older, and those of v0.20.4, v0.21.0, v0.22.0 and v0.22.1 with any older one. Two versions with the same number of the C interface, such as v0.18.0 and v0.19.0, can start together, and nothing says that they do not match. The launcher only compares each file across the nodes.

1. Stop the cluster: `scripts/cluster_stop.sh --config cluster.conf`
2. Check out the new release (refreshing the whole `scripts/` directory) and run the [build step](#1-build-on-gb10) on rank 0 (four Sparks in a ring: rebuild with `SPARKNET_DIR`, see the [ring guide](switchless-ring.md#build)).
3. Copy `ds41-serve` and `libds41_fast.so` to the configured `DS41_SERVE_BIN` and `DS41_LIB` paths on every worker (default `~/ds41-run/`), then relaunch:

```bash
for host in spark-02 spark-03 spark-04; do   # your workers: all hosts except rank 0
  rsync -a "$HOME/ds41-run/"{ds41-serve,libds41_fast.so} "$host:ds41-run/"
done
scripts/cluster_start.sh --config cluster.conf
```

**Launcher scripts:** always refresh the whole `scripts/` directory before restarting. `cluster_4x_start.sh`, `cluster_4x_stop.sh`, `cluster_3x_start.sh` and `cluster_3x_stop.sh` still work and call `cluster_start.sh` and `cluster_stop.sh`. The first start after the update reads both Engram tables of each node once to check them ([`DS41_VERIFY_ENGRAM`](tuning.md#1-operational-settings-scriptsclusterconfexample)).

Native Vision (on by default since v0.10.1) binds the 266 vision tensors zero-copy from the `rank0.ds41` you already have; no repacking is needed. When upgrading from v0.10.0 to v0.10.1, update the launcher and `ds41-serve` together on all nodes (`libds41_fast.so` is unchanged).

### Upgrading to v0.22.1

The same steps as for v0.22.0 below. Both `ds41-serve` and `libds41_fast.so` are updated, and v0.22.1 refuses to start with a rank running v0.22.0 or older (prefix-resume protocol 9). Packs and settings stay as they are.

### Upgrading to v0.22.0

The same steps as for v0.20.3 below. Both files are new, and v0.22.0 refuses to run with a server, a library or another Spark of v0.21.0 or older. Packs and settings stay as they are.

**New defaults on four Sparks:** `DS41_MAX_SLOTS` defaults to `128` (up from `64`), and wide-step copy verification (`DS41_WIDE_VERIFY_MAX_M=2048`) is active for long copied edits/rewrites. If your existing `cluster.conf` sets `DS41_MAX_SLOTS=64` from the older example, update it to `128` to use the new default, or leave it at `64` to stay as before.

**New defaults across topologies:** exact prefix reuse (`DS41_L20_CKPT`) is enabled on one to four Sparks, and three Sparks enable wide-step copy verification (`DS41_WIDE_VERIFY_MAX_M=1024`).

### Upgrading to v0.21.0

The same steps as for v0.20.3 below. Both files are new, and v0.21.0 refuses to run with a server, a library or another Spark of an older version. Packs and settings stay as they are. Only `DS41_PROPCAL_ONLINE=1` no longer starts together with some values of `DS41_SPEC_VERIFY_MODE` ([changelog](../CHANGELOG.md), under "Fixed").

**New defaults with two and four Sparks:** pictures are encoded beside the running answers, and a request may have 128&nbsp;MiB. To go back, add `DS41_VISION_ASYNC=0 DS41_HTTP_BODY_MIB=32` inside the parentheses of `DS41_ENV=( ... )` ([more](vision.md#images-without-a-decode-pause-ds41_vision_async)).

### Upgrading to v0.20.4

The same steps as for v0.20.3 below. Both files are new, and v0.20.4 refuses to run with a server, a library or another Spark of an older version. Packs and settings stay as they are.

**Four Sparks:** the start now needs 512&nbsp;MiB more free memory on every Spark: the size of `rank{r}.ds41` + 3,000&nbsp;MiB + `DS41_MIN_FREE_MIB` + 512, so 6,584&nbsp;MiB above the pack with the default of 3,072. Until v0.20.3 it was 6,072. If it is refused with `MemAvailable ... is too little`, stop other programs on that Spark. If your `DS41_MIN_FREE_MIB` is above 3,072, you can also lower it by 512, but not below 3,072: then the start needs as much as before, and the watchdog acts 512&nbsp;MiB later.

### Upgrading to v0.20.3

1. Stop all Sparks: `scripts/cluster_stop.sh --config cluster.conf`
2. On every Spark, replace the server and the library at the paths that `DS41_SERVE_BIN` and `DS41_LIB` name in your `cluster.conf`, also if that is a library in `build-135/`. Without these two lines they are in `~/ds41-run/`.
3. Renew the whole `scripts/` directory.
4. Start: `scripts/cluster_start.sh --config cluster.conf`

The packs stay as they are. On one Spark, `ulimit -l` should say `unlimited` ([why](tp1.md#if-the-start-fails)). With thinking on, a valid `reasoning_effort` in `chat_template_kwargs` counts now, unless the field at the top level sets one: `low` goes from 75 to 50, `high` stays at 75.

### Upgrading to v0.20.1 and v0.20.2

From v0.20.0 or v0.20.1: replace `libds41_fast.so` on all Sparks and update `scripts/`. `ds41-serve` is the same file as in v0.20.0. Settings and packs stay as they are. From an older version, follow the steps below too.

### Upgrading to v0.20.0

- Update `ds41-serve` and `libds41_fast.so` together on all Sparks. v0.20.0 refuses older files (startup protocol 22 → **26**, C interface 3 → **4**).
- **With sparknet**, as on a ring of four Sparks: remove `SPARKNET_ROCE_QP_TIMEOUT=10` from your `cluster.conf` ([why](#two-to-four-sparks-set-a-longer-network-limit)).
- **Chat streams send the token counts only on request**, as OpenAI does. If your program reads `usage` from a stream, let it send `"stream_options": {"include_usage": true}`.
- **Chat answers keep their spaces and new lines at both ends.** The generated tokens are the same. If your program compares whole answers, let it trim them.
- **With `DS41_JSON_SCHEMA=1`:** a schema can no longer continue a text (`"wo_eos": true`) or answer a `task`. Such requests get HTTP `400`; before, the JSON could be broken.
- **`/v1/messages` with `top_p` or `top_k` but no `temperature`** is now drawn at temperature 1, the default of that API. Before, the answer was the one of temperature 0. Send `"temperature": 0` to keep it.
- **`top_p` and `top_k`** now take effect. The previous server rejected requests with active filters, so a program that used the error to detect support gets a sampled answer.
- A positive temperature below 2<sup>−20</sup> (about 0.00000095) is rounded up to that value, so the seed can still break ties.
- A `min_p` outside the range 0 to 1 or of the wrong type gets HTTP `400`. The previous server ignored `min_p`.
- Programs that use the C interface with grammars: [what changes](tuning.md#ds41_json_schema).

## From Hugging Face to the first request

Clone the repository on **rank 0**, then run the build and deployment blocks in order in one Bash session at the repository root:

```bash
git clone https://github.com/knapcio/ds41-fast.git
cd ds41-fast
```

**One or two Sparks:** do step 1 here, then follow [TP=1](tp1.md#pack-the-model) or [TP=2](tp2.md#pack-the-model), which have all other steps.

Then name your Sparks in rank order. The number of hosts, `WORLD`, decides how the model is packed. The later blocks use both variables:

```bash
hosts=(spark-01 spark-02 spark-03 spark-04)   # three Sparks: hosts=(spark-01 spark-02 spark-03)
WORLD=${#hosts[@]}
```

Start with empty model and pack directories for a new revision. Use the same software stack on all nodes. Set up noninteractive SSH from rank 0 to every host, including itself.

Budget about **510 GB** for 48 source shards. Allow another **600 GB** for all packs and auxiliary tables on rank 0, plus **150 GB** on each worker for its share (**200 GB** with three Sparks). These are planning allowances. Check actual disk use before distributing.

### 1. Build on GB10

Install the CUDA toolkit and Rust toolchain from the table first. Install `rsync`, `curl`, `util-linux`, `rdma-core` and `ibverbs-utils` on every node. The host tests use Clang by default.

This block makes the default CUDA 13.0.88 build. The published benchmark numbers also need the [CUDA 13.5.79 build](#optional-side-by-side-cuda-13579-build-ptx-9192) below and the [fast profile](#fast-profile-the-published-numbers) in step 4.

```bash
set -euo pipefail
umask 077
sudo apt-get update
sudo apt-get install -y build-essential clang libibverbs-dev python3-venv \
  rsync curl util-linux rdma-core ibverbs-utils
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install huggingface_hub numpy torch safetensors 'tokenizers<1'
mkdir -p receipts "$HOME/ds41-run"
python3 -m pip freeze > receipts/python.txt
if [[ -e .git ]]; then git rev-parse HEAD > receipts/source-revision.txt; fi
make test-all
python3 -B scripts/test_cluster_4x.py
make cuda-check
make -B lib-cuda
cargo build --locked --release --manifest-path front/Cargo.toml
install -m 755 front/target/release/ds41-serve "$HOME/ds41-run/"
install -m 644 build/libds41_fast.so "$HOME/ds41-run/"
(cd "$HOME/ds41-run" && sha256sum ds41-serve libds41_fast.so) > receipts/runtime.sha256
```

#### Optional side-by-side CUDA 13.5.79 build (PTX 9.1/9.2)

CUDA 13.0.88 (`/usr/local/cuda`) remains the supported default baseline. To enable the PTX 9.1/9.2 Blackwell quant/dequant/reduction fast paths on GB10 (`sm_121a`) while staying compatible with driver R595 (`595.91.07`), extract the `nvcc 13.5.79` toolchain side-by-side without replacing `/usr/local/cuda`.

Two runtime `libcublasLt` versions are qualified: `13.1.1.3` (CUDA 13.0, `/usr/local/cuda-13.0/lib64`) and `13.11.0.59` (CUDA 13.5, from the extracted `libcublas-13-5` package below). Select one with `DS41_CUDA_LIB_DIR`. The library reads the version at startup and uses the GEMM split policy calibrated for it. The published numbers use `13.11.0.59`. Do not install `libcublas-13-5` system-wide or put the extracted 13.5 library directory onto `LD_LIBRARY_PATH`.

```bash
# Ubuntu 24.04 ARM64 builder with NVIDIA ubuntu2404/sbsa repository configured
set -euo pipefail
test "$(dpkg --print-architecture)" = arm64
ROOT="$HOME/toolchains/ds41-cuda135"
mkdir -p "$ROOT/debs" "$ROOT/root"
(
  cd "$ROOT/debs"
  apt-get download \
    cuda-nvcc-13-5=13.5.79-1 \
    cuda-crt-13-5=13.5.79-1 \
    libnvvm-13-5=13.5.79-1 \
    libnvptxcompiler-13-5=13.5.79-1 \
    cuda-cudart-13-5=13.5.76-1 \
    cuda-cudart-dev-13-5=13.5.76-1 \
    cuda-culibos-dev-13-5=13.5.76-1 \
    cuda-driver-dev-13-5=13.5.76-1 \
    cccl-13-5=13.3.5.0.6-1 \
    cuda-cuobjdump-13-5=13.5.76-1 \
    cuda-nvdisasm-13-5=13.5.76-1 \
    cuda-nvtx-13-5=13.5.76-1 \
    libcublas-13-5=13.11.0.59-1 \
    libcublas-dev-13-5=13.11.0.59-1
  sha256sum ./*.deb > packages.sha256
  for pkg in ./*.deb; do dpkg-deb -x "$pkg" "$ROOT/root"; done
)

CUDA135="$ROOT/root/usr/local/cuda-13.5"
make cuda-toolchain-check CUDA_HOME="$CUDA135" EXPECTED_NVCC="V13.5.79"
make -B -j1 lib-cuda \
  BUILD=build-135 \
  CUDA_HOME="$CUDA135" \
  NVCC_FLAGS='-std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a -I. -Iinclude --ftz=false --prec-div=true --prec-sqrt=true --fmad=true -Xptxas=-v,--warn-on-spills'
```

**Four Sparks in a ring:** append `SPARKNET_DIR=/path/to/dgx-spark-networking` to that `make` line and deploy `build-135/libds41_fast.so`. A 13.5 build without it has no ring transport, and the rebuild hint in the startup error makes a CUDA 13.0 library in `build/`.

**Deploy:** either install `build-135/libds41_fast.so` over `~/ds41-run/libds41_fast.so` on all nodes, or point `DS41_LIB` in `cluster.conf` at it.

The `lib-cuda` rule links `libcudart` statically (`--cudart=static`) and emits native `sm_121a` cubins with no embedded PTX so the resulting library runs directly on R595 drivers. At runtime, set `DS41_CUDA_LIB_DIR` in `cluster.conf` to the directory whose `libcublasLt.so.13` you want `dlopen` to resolve. For pictures, put the `libcublas.so.13` of the same version beside it: with two different versions the server can end during a picture or when the picture part is unloaded. One and two Sparks unload it 60&nbsp;s after the last picture by default (`DS41_VISION_IDLE_UNLOAD_SEC`), three and four keep it loaded. The log warns when file names or versions show a difference. A warning does not prevent a crash, so use both files of one version. For copies without version numbers in their names it cannot tell: in one folder they give no warning, in separate folders they may give one although they fit. These folders hold both: `"$CUDA135/targets/sbsa-linux/lib"` (copied to the same path on all nodes) for `13.11.0.59`, or `/usr/local/cuda-13.0/lib64` for `13.1.1.3`. Ensure neither `libcublasLt.so.13` nor `libcublas.so.13` sits beside `libds41_fast.so`. To roll back to the CUDA 13.0 baseline, rebuild into `BUILD=build-130` with the default `CUDA_HOME=/usr/local/cuda` and redeploy `libds41_fast.so`.

<a id="2-pin-the-checkpoint-and-pack-all-four-ranks"></a>

### 2. Pin the checkpoint and pack all ranks

The first run records the resolved Hugging Face commit. Reuse that file to repeat the run. To select a specific snapshot, set `HF_REVISION` to its full commit hash before this step. Keep embedding weights replicated.

```bash
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1214
MODEL="$HOME/models/${REPO##*/}"
PACK="$HOME/models/ds41-pack-tp$WORLD"
if [[ -z ${HF_REVISION:-} && -s receipts/hf-revision.txt ]]; then
  HF_REVISION=$(cat receipts/hf-revision.txt)
fi
if [[ -z ${HF_REVISION:-} ]]; then
  HF_REVISION=$(python3 -c 'from huggingface_hub import model_info; import sys; print(model_info(sys.argv[1]).sha)' "$REPO")
fi
[[ $HF_REVISION =~ ^[0-9a-f]{40}$ ]] || exit 1
printf '%s\n' "$HF_REVISION" > receipts/hf-revision.txt
hf download "$REPO" --revision "$HF_REVISION" --local-dir "$MODEL"
test "$(find "$MODEL" -maxdepth 1 -name 'model-*-of-00048.safetensors' | wc -l)" -eq 48
python3 pack/pack_model_1214.py --model-dir "$MODEL" \
  --all-ranks --world-size "$WORLD" --out-dir "$PACK"
python3 pack/export_aux_tables_1214.py --model-dir "$MODEL" \
  --world-size "$WORLD" --out-dir "$PACK" --split-engram --cert-int8
cp "$MODEL/tokenizer.json" "$PACK/tokenizer.json"
python3 -B pack/export_engram_hash_1214.py --tokenizer "$PACK/tokenizer.json" --out-dir "$PACK"
du -sh "$MODEL" "$PACK"
```

### 3. Distribute and verify each rank

Rank 0 keeps the full pack. Each worker receives the same executable, shared library, tokenizer, Engram hash metadata and manifests, plus its own weights, both Engram tables and certified INT8 head. With one or two Sparks, every rank also needs its `rank<r>.experts.bin`, the file with the routed experts. A single Spark has nothing to copy. Use a fresh destination for each release.

```bash
for ((r = 0; r < WORLD; r++)); do
  host=${hosts[r]}
  files=(pack_manifest.json tokenizer.json engram_manifest.json cert_int8_manifest.json
         engram_hash_meta_1214.bin "rank$r.ds41" "engram_L1_rank$r.bin" "engram_L14_rank$r.bin"
         "ds41_cert_int8_head_rank$r.bin")
  if (( WORLD <= 2 )); then files+=("rank$r.experts.bin"); fi   # one and two Sparks only
  (cd "$PACK" && sha256sum "${files[@]}") > "receipts/rank$r.sha256"
  if (( r > 0 )); then
    ssh "$host" "mkdir -p ds41-run models/ds41-pack-tp$WORLD"
    rsync -a "$HOME/ds41-run/"{ds41-serve,libds41_fast.so} "$host:ds41-run/"
    (cd "$PACK" && rsync -a "${files[@]}" "$host:models/ds41-pack-tp$WORLD/")
  fi
  ssh "$host" "cd models/ds41-pack-tp$WORLD && sha256sum -c -" < "receipts/rank$r.sha256"
done
```

### 4. Configure RoCE and launch

Copy the template once and set `DS41_HOSTS`, `DS41_PEERS` and `DS41_VERBS`. What belongs in them depends on your cables:

| Topology | `DS41_PEERS` | `DS41_VERBS` | Also needed |
| :--- | :--- | :--- | :--- |
| [Four, switched](tp4.md#network-settings) | RoCE addresses | Two devices | |
| [Four in a ring](switchless-ring.md#configure-and-launch) | Management-LAN addresses | Leave as it is | `DS41_SPARKNET_MAP` in `DS41_ENV` |
| [Three in a ring](tp3.md#settings) | [Tailscale](tp3.md#control-traffic-over-the-cables) or management-LAN addresses | Four devices | |
| [Three, switched](tp3.md#behind-a-switch) | RoCE addresses | Two devices | `DS41_TP3_SWITCHED=1` |
| [Two, one cable](tp2.md#configure-and-start) | Cable or management-LAN addresses | Two devices, four with a second cable | |
| [One](tp1.md#configure-and-start) | None | None | |

For TP=2 and TP=4, each `<dev>:<gid>` entry in `DS41_VERBS` sets its own device's RoCEv2 GID index (TP=3 uses one GID index per cable). Each rank binds its RoCE handshake listeners to its own address in `DS41_PEERS`, and rank 0 also its control listeners. The number of `DS41_HOSTS` selects the number of ranks.

```bash
example=scripts/cluster.conf.example
if (( WORLD < 4 )); then example=scripts/cluster$WORLD.conf.example; fi
if [[ ! -e cluster.conf ]]; then cp "$example" cluster.conf; fi
"${EDITOR:-vi}" cluster.conf
scripts/cluster_start.sh --config cluster.conf --check-fw
scripts/cluster_start.sh --config cluster.conf --dry-run
scripts/cluster_start.sh --config cluster.conf
curl -fsS http://127.0.0.1:8199/health_generate
curl -fsS http://127.0.0.1:8199/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214","messages":[{"role":"user","content":"Say hello."}],"reasoning_effort":"none","temperature":0,"max_tokens":64}'
```

<a id="fast-profile-the-readme-numbers"></a>

#### Fast profile (the published numbers)

The [published TP=4 numbers](tp4.md#results) use the [CUDA 13.5.79 build](#optional-side-by-side-cuda-13579-build-ptx-9192), runtime `libcublasLt` `13.11.0.59`, vision on, and the built-in engine defaults (`DS41_KV_VMM=1`, `DS41_CONC_UNIFY=1`, `DS41_PREFILL_SLICE_ADAPTIVE=1`, `DS41_C1_TREE_COST_V2=1`, `DS41_C1_DUAL_CONF_CUTOFF=1`, `DS41_GRAPH_NODE_PRIO=0`, plus the v0.10.0 fast decode and prefill flags `DS41_C1_MOE_PDL_REDASYNC`, `DS41_DSPARK_MOE_M3_PDL`, `DS41_PF_SCRATCH`, `DS41_PREFILL_SWA_BOUNDARY_AG`, `DS41_W2_DECOUPLED_TX=2`, `DS41_PREFILL_PAIRED_32K_W1W3`, `DS41_PREFILL_28B_UNBLOCKED_C1`). Override any flag explicitly in `DS41_ENV` if needed. In `cluster.conf`:

```bash
# Keep the array on one line. Fast-stack flags are now built-in C++/Rust defaults.
DS41_ENV=(DS41_SPEC_K=5 DS41_ENGRAM_CACHE_MIB=8192 DS41_DRIVER_BURST_CAP_US=12000 DS41_ROCE_QP_TIMEOUT=14)
# With the CUDA 13.5.79 build, also set these two (same paths on all nodes).
# DS41_CUDA_LIB_DIR holds libcublasLt and libcublas, both 13.11.0.59 or both 13.1.1.3 (/usr/local/cuda-13.0/lib64).
DS41_CUDA_LIB_DIR=/path/to/cuda-13.5/lib64
DS41_LIB=/path/to/ds41-fast/build-135/libds41_fast.so
# Benchmarks only: add DS41_PREFIX_PARK=0 so every prompt is cold.
```

Both the C++/Rust engine and the cluster launcher (`scripts/cluster_start.sh`) enable the full fast profile automatically (the launcher keeps the explicit defaults for compatibility; override any flag inside `DS41_ENV`):

- `DS41_KV_VMM=1` maps KV memory on demand instead of at boot. With the full 1M context, about 23.5&nbsp;GiB stay free per node at boot instead of about 5.8&nbsp;GiB. Set `DS41_KV_VMM=0` to fall back to static `cudaMalloc`.
- `DS41_CONC_UNIFY=1` tunes scheduling for 2 to 64 concurrent streams (CertINT8 `M<=96` wide-fused, profiled verify budget `C<=64`/`M<=192`, short DSpark block `3`, draft depth from recent acceptance up to 16 streams, DSpark M3 `M<=16`).
- `DS41_PREFILL_SLICE_ADAPTIVE=1` lets running streams decode between the layers of a long prefill (and enables `DS41_STREAM_PACE=1` unless overridden).
- `DS41_C1_TREE_COST_V2=1`, `DS41_C1_DUAL_CONF_CUTOFF=1` and `DS41_GRAPH_NODE_PRIO=0` match the measured setup; see [tuning.md](tuning.md).

The default flags also run on the CUDA 13.0 build without the PTX 9.x kernels (fallback kernels switch silently, though `scripts/cluster_start.sh` prints a compatibility warning if `DS41_LIB` or `DS41_CUDA_LIB_DIR` contains a CUDA 13.0 path marker), so check the build before comparing numbers. [tuning.md](tuning.md) describes each flag.

## Vision and opt-in features

Since **v0.10.1**, Native Vision is **on by default** (`0.00 MiB` extra weight RAM, `211.30 MiB` workspace, `0-ULP` invariance on text-only requests). Pass `--no-vision` or set `DS41_VISION=0` to disable it. GLP steering remains off by default (`0 B` extra VRAM, `0` extra kernels) and can be combined with Vision.

| Feature | Launcher flag | `cluster.conf` setting | Guide |
| :--- | :--- | :--- | :--- |
| Native Vision (default ON) | `--vision` / `--no-vision` | `DS41_VISION=1` (default) or `0` | [vision.md](vision.md) |
| External vision pack (rarely needed) | `--vision-pack FILE` | `DS41_VISION_PACK` | [vision.md](vision.md#external-vision-pack) |
| GLP vector file | `--glp FILE` | `DS41_GLP_FILE` | [glp.md](glp.md) |
| GLP strength, `0.0` to `8.0` | `--glp-alpha A` | `DS41_GLP_ALPHA` | [glp.md](glp.md) |
| Serve stock + GLP together | `--glp-dual-model` | `DS41_GLP_DUAL_MODEL=1` | [glp.md](glp.md#serving-stock-and-weightless-glp-simultaneously---glp-dual-model) |
| Custom GLP model ID (implies dual) | `--glp-model-name NAME` | `DS41_GLP_MODEL_NAME` | [glp.md](glp.md#serving-stock-and-weightless-glp-simultaneously---glp-dual-model) |

```bash
# Disable Vision (text-only)
scripts/cluster_start.sh --config cluster.conf --no-vision

# Steering, starting with the alpha 0 identity control
scripts/cluster_start.sh --config cluster.conf --glp /path/to/vector.gguf --glp-alpha 0

# Serve stock (deepseek-v4.1-flash-1214) and Weightless GLP (deepseek-v4.1-flash-1214-weightless) at once
scripts/cluster_start.sh --config cluster.conf --glp /path/to/vector.gguf --glp-alpha 1.0 --glp-dual-model
```

- Vision reserves a 211.30&nbsp;MiB workspace and adds 0.00&nbsp;MiB of weight RAM.
- The GLP file must exist at the same path on all nodes. The launcher compares its SHA-256.
- With `--no-vision` / `DS41_VISION=0`, image requests get HTTP `400`.
- To change either feature, stop the cluster and launch again.

## Multi-turn prefix caching

A follow-up turn reuses the KV state of the conversation so far instead of prefilling it again. Prefix caching (`DS41_PREFIX_PARK`) and prefix resume (`DS41_PREFIX_RESUME=2`) are on by default since v0.7.6. Keep `DS41_BATCH_INVARIANT_EXACT=1`, the setting they were verified with.

**Tool lists.** If the same tools are available on the next turn, send their definitions in the same order. Swapping two definitions can change the start of the rendered prompt, so even a long, unchanged message after them has to be processed again. Check `usage.prompt_tokens_details.cached_tokens` on the follow-up. Keep intentional priority order and apply permission changes immediately. Leave tool calls and results in conversation order.

If your client treats the tools as an unordered set, the [Python example](../tools/stable_tool_order.py) shows how to sort ordinary function definitions by name. Call `stable_tool_order(tools)` on the current authorized list on **every** turn, including the first. Skip this step if you use position to indicate priority or set cache boundaries.

**Tool call arguments.** When a client sends back an earlier tool call, the frontend can restore the order and spelling of the arguments the model wrote. `/metrics` counts lookups across all requests in the server process. A single request can replay several calls. Calls with an empty ID, name or parameter list skip the lookup.

- `ds41_tool_recall_hits_total` counts matches on call ID, qualified tool name and equivalent argument values. `ds41_tool_recall_restores_total` counts the **subset** of hits where the parsed parameters differed, for example reordered keys or `42` in place of `42.0`.
- `ds41_tool_recall_misses_total` counts lookups with no match, including calls with a changed value or an evicted ID.
- `ds41_tool_recall_entries` and `ds41_tool_recall_bytes` show the current entry count and the estimated host bytes charged to the cache limit.

A match preserves this part of the prompt. Check `usage.prompt_tokens_details.cached_tokens` for actual KV reuse.

Cached state is shared across requests, so turn caching off for multi-tenant serving: the time to the first token and `cached_tokens` show whether someone else has sent the same beginning. `DS41_PREFIX_SPLIT=1` extends this to beginnings from 512 tokens on. To measure cold prefill, add `DS41_PREFIX_PARK=0` to the `DS41_ENV` array of your `cluster.conf` and relaunch:

```bash
scripts/cluster_stop.sh --config cluster.conf
# Edit cluster.conf to include DS41_PREFIX_PARK=0 inside DS41_ENV=(...)
grep -o 'DS41_PREFIX_PARK=[01]' cluster.conf
scripts/cluster_start.sh --config cluster.conf
```

Verified on four Sparks with prefix caching on and `BINV=1`:

| Check | Result |
| :--- | :--- |
| Exactness | Identical output in all 242 comparisons for each of two cache settings (the defaults, and `DS41_PREFIX_SHARE=0`), with a GLP vector loaded: cancel, retry, side request, edit, resume, concurrent and random cases, and prompts at the chunk sizes of the Engram fix, under the [exactness rule](#exactness-rule). The reference is the same build with prefix caching and Engram deduplication off (`DS41_PREFIX_PARK=0`, `DS41_ENGRAM_DEDUP_P24D=0`), so every prompt is a cold prefill. Measured on a release candidate with the same prefix-cache code. Without a GLP vector: identical output in all 158 comparisons of a smaller set (no random or resume cases), against the same kind of reference. Both were measured for v0.7.9 |
| Speedup | See the [timings](benchmarks.md#prefix-caching) |
| `qualify` | PASS: 8/8 at T=0, 8/8 and solo=C8 at T=1.0 |
| Needle retrieval | PASS at 118K and 460K |
| C64 isolation | 64/64, 0 cross-leaks |
| Free RAM per node | 5.05–6.17&nbsp;GiB |
| RDMA counters | `packet_seq_err` `delta=0` on 16/16 |

Prefix resume is the part of caching that handles a prompt which diverges from a cached one before its checkpoints, such as an edited tail of a long document or a new question after a shared document. It recomputes only the rows whose state depends on the change. `DS41_PREFIX_RESUME=1` is the conservative variant: it replays whole prefill chunks, so it is slower.

### Exactness rule

A cached prefix is reused only where every recomputed row runs in the same kernel class as in a cold prefill:

- **The identical prompt again** reuses the checkpoint at the end of that prompt. Nothing is recomputed. Requests that finish immediately after prefill (for example `max_tokens=1`, immediate EOS, or a grammar stop on token 1) also certify their zero-copy resident prompt-end checkpoint for exact hits and follow-up continuations.
- **A text turn of 1 to 1,024 new tokens** continues from its checkpoint (`DS41_PREFIX_MICRO_CONT`, on by default since v0.13.0, with three nodes since v0.20.0), also when the cold run's final chunk has at most 1,024 rows or when the prior turn was prefilled inside a packed multi-request text batch (`<= 2,048` rows). Its rows run in the kernel class of the cold chunk that covers them.
- **A thinking chat without tools** leaves the cached prompt at its last token, because `<think>` becomes `</think>`. It continues from right before that token (`DS41_PRE_THINK_CKPT`, on by default across one to four nodes). The new tokens follow the rules above and below.
- **A longer continuation after a checkpoint** needs at least 1,025 rows in every chunk (`DS41_PREFIX_CLASS_MIN_M`, 4,096 before v0.12.0). When micro-continuations are enabled on a text prompt whose cold final chunk has at most 1,024 rows, the lead-in chunk aligns to the cold chunk boundary so the tail still runs in the exact cold final chunk class instead of falling back to prefix resume. The chunks that wrote the cached rows below the hit must match that class as well.
- **A text prompt that leaves the cached one in its last 2,176 tokens** can continue from a layer-20 checkpoint below that point (`DS41_L20_CKPT=1`, on by default across one to four Sparks). The rows below it run layers 20 to 39 again in the prefill kernel class, and the rows after it follow the two rules above.
- **Anything else**, for example a short follow-up turn in a prompt with images, goes to prefix resume (at least about 5.1K rows recomputed) or to a cold prefill. Prefix resume needs `DS41_BATCH_INVARIANT_EXACT=1` (default); with `0`, short follow-up turns are prefilled cold.

Until v0.7.8, a continuation of at most 1,024 rows ran the small-batch kernels and could differ from a cold prefill. Since v0.12.0 text chunks of up to 1,024 rows run the prefill kernels, which is what makes short text turns exact. `DS41_PREFIX_MICRO_CONT=0` sends them to prefix resume again, as before v0.13.0.

With the default `DS41_PREFILL_CUBLASLT=1`, 78 of 78 such runs matched a cold prefill byte for byte on one GPU (`libcublasLt` 13.11.0.59), without and with GLP. On four nodes with GLP, 8 of 8 cached turns gave the cold output; 7 of them added 87 to 758 tokens, one 1,307. These targets repeat the one-GPU comparison (rings of all 40 layers, compressed KV, index keys and logits):

```bash
make test-prefix-micro-cont-cublaslt-gpu   # DS41_PREFILL_CUBLASLT=1, the default
make test-followup-shared-gpu              # DS41_FOLLOWUP_SHARED=1, several cached chats in one pass
make test-prefix-micro-cont-gpu            # DS41_PREFILL_CUBLASLT=0
```

`DS41_L20_CKPT=1` against the replay it replaces, on one GB10 (best of 3 or 4 runs). Four ranks share one GPU there and the network is emulated, so only the ratios mean something. On four nodes there is one measurement: an edited 54K prompt took 0.503 instead of 0.878 s. "Append only" is a turn that adds the same number of tokens to the cached prompt end, which never uses these checkpoints.

| Context | New tokens | Replay | Layer-20 checkpoint | Speedup | Append only |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20,000 | 100 | 5,132&nbsp;ms | 2,313&nbsp;ms | 2.2× | 973&nbsp;ms |
| 20,000 | 280 | 5,265&nbsp;ms | 2,595&nbsp;ms | 2.0× | 1,405&nbsp;ms |
| 20,000 | 512 | 5,196&nbsp;ms | 2,736&nbsp;ms | 1.9× | 1,693&nbsp;ms |
| 20,000 | 1,024 | 5,995&nbsp;ms | 2,578&nbsp;ms | 2.3× | 2,029&nbsp;ms |
| 64,000 | 100 | 4,900&nbsp;ms | 2,636&nbsp;ms | 1.9× | 1,009&nbsp;ms |
| 64,000 | 280 | 4,851&nbsp;ms | 2,816&nbsp;ms | 1.7× | 1,414&nbsp;ms |
| 64,000 | 512 | 4,520&nbsp;ms | 2,446&nbsp;ms | 1.8× | 1,694&nbsp;ms |
| 64,000 | 1,024 | 4,536&nbsp;ms | 2,782&nbsp;ms | 1.6× | 1,907&nbsp;ms |
| 128,000 | 100 | 4,927&nbsp;ms | 2,585&nbsp;ms | 1.9× | 972&nbsp;ms |
| 128,000 | 280 | 4,787&nbsp;ms | 2,773&nbsp;ms | 1.7× | 1,438&nbsp;ms |
| 128,000 | 512 | 4,569&nbsp;ms | 2,398&nbsp;ms | 1.9× | 1,729&nbsp;ms |
| 128,000 | 1,024 | 4,583&nbsp;ms | 2,760&nbsp;ms | 1.7× | 1,949&nbsp;ms |

To check reuse on your own nodes, start all ranks with `DS41_PREFIX_DIGEST=1` and the settings you want to test, and run the tool before any other traffic:

```bash
python3 tools/check_prefix_parity.py --url http://127.0.0.1:8199          # answers after reuse against cold prefills
python3 tools/check_prefix_parity.py --compare-logs rank0.log rank1.log rank2.log   # slot state on every rank, bit for bit
```

The engine logs each redirect as `prefix_gate req=... reason=...` (`exact_hit_not_prompt_end`, `provenance_below_hit`, `small_continuation`, `cold_final_chunk_class`, and with images `image_mismatch`, `vision_chunk_class`) and counts it in `ds41_prefix_gate_redirects_total{reason=...}`, where the two reasons with images are one row, `other`. With `DS41_PREFIX_MICRO_CONT=0`, a conversation that grows in short turns pays about 0.3–0.6 s more time to first token per turn at 30–100K context.

Before v0.12.0 the minimum was 4,096 rows. It was set after a 4,077-row continuation differed from a cold prefill on four nodes. The cause was an Engram deduplication bug that depended on the chunk size and is fixed, not one of the kernels below. With the minimum at 1,025, 22 of 22 cached runs matched a cold prefill on four nodes with GLP. `DS41_PREFIX_CLASS_MIN_M=0` restores 4,096. Kernels change at these sizes:

| Chunk rows | What changes |
| ---: | :--- |
| 129 | Wider tiles for `wq_a` + `wkv`, `wo_a` and shared W1/W3. Same output (`make test-prefill-narrow-gpu`) |
| 640 | Sequence-parallel prefill (1,025 before v0.13.0; `DS41_SP_MIN_M=1025` brings that back). Smaller text chunks run the same kernels on every rank, with the same output. Chunks with images below 640 rows run the small-batch kernels. `DS41_FORCE_PREFILL_FAST=31` lowers both limits to 256, which is the default with three nodes |
| 1,025 | Smallest chunk of the full class (`DS41_PREFIX_CLASS_MIN_M`). No kernel changes here for text since v0.12.0 |
| 2,049 | `cuBLASLt` may run the shared-expert projection (`DS41_PREFILL_CUBLASLT`) |
| 4,096 | W1/W3 MoE GEMM (P24D/P43A), packed MoE AllGather, FFN norm fused into the router (P43B) |
| 4,609 | W2 band count; end of the compact queues |
| 7,168 | Ping-pong Mode 1 with asymmetric A/B split on four ranks (`Ma % 512 == 0`, `Mb >= 2,560`, e.g. `5,632 + 2,560` at 8,192); half A's per-rank share exceeds 1,024 rows (`1,152..1,408`) so its dense GEMMs, including `engram.wkv`, use cuBLASLt (`DS41_H16_ASYM_SPLIT=0` restores the symmetric split) |
| 8,192 / 8,193 | GEMM row split; ping-pong Mode 4 at 8,704 rows on four ranks (8,193 on three). When a rank's half-batch share exceeds 1,024 rows, dense GEMMs including `engram.wkv` use cuBLASLt |
| 9,729 | W2 band count |
| 10,240 | Pipelined W1/W3 kernel for a single chunk, up to 16,384 rows. Same output (`DS41_PREFILL_W1W3_PIPE_SINGLE`, `make test-w1w3-pipe-single-gpu`) |
| 12,000 | P24D warp-specialized variant |
| 12,288 | Mode 4 asymmetric A/B split (`DS41_H16_ASYM_SPLIT`) |
| 16,384 | L2 pinning |

`tests/prefill_thresholds.txt` lists every row-count comparison in the prefill sources. `test_prefill_thresholds_host` fails when one changes.

### What the cache reports and where it stops

- Usage: OpenAI responses report the reused prompt tokens in `usage.prompt_tokens_details.cached_tokens`; Anthropic responses move them from `input_tokens` to `cache_read_input_tokens` (`cache_creation_input_tokens` is 0) and count the thinking in `usage.output_tokens_details.thinking_tokens`. All routes count the first thinking section of an answer, up to and including `</think>`. `/v1/chat/completions` also reports `usage.completion_tokens_details.reasoning_tokens`: the part of `completion_tokens` up to and including `</think>`, the same count as in the [Responses API](#input-and-output). `/v1/messages` reports it as `usage.output_tokens_details.thinking_tokens`, the name in Anthropic's API; a stream has it in the last `message_delta`. `/v1/completions` does not separate reasoning and leaves the field out. `/metrics` counts `ds41_prefix_requests_total{outcome="exact|checkpoint|resume|miss"}`, the reused and prefilled tokens, cancel parks and shared adoptions.
- Streams send a keepalive when they have sent nothing for `DS41_SSE_KEEPALIVE_SECS` (default 10, `0` = off): an Anthropic `ping` event or an SSE comment line for OpenAI clients. So a long cold prefill does not look idle to client or proxy timeouts, and neither does a long list or object as a tool argument, which is sent in one piece.
- A cancelled request (Esc, disconnect, timeout) keeps its cached prefix (`DS41_PREFIX_CANCEL_PARK`), and a checkpoint hit no longer takes the parked conversation away from other requests (`DS41_PREFIX_SHARE`).
- Requests that arrive together with a shared uncached prefix of at least 8,192 tokens prefill it once (`DS41_PREFIX_INFLIGHT_SHARE`): the first one computes it, the others wait and resume from it while it keeps running.

  The engine logs `prefix_inflight hold` for a waiting request, then `prefix_resume ... live=1 held_ms=...` when it resumes, or `prefix_inflight release` when it has to prefill cold. `/metrics` counts the final outcome, but the usage fields of a request that waited report 0 reused tokens, because they are filled in at admission. The same holds for the conversations that wait for a shared beginning with `DS41_PREFIX_SPLIT=1`.
- Any change at the head of the prompt is a full miss: another reasoning-effort bucket, thinking on/off, or a changed tool list (tools render into the system block). The prompt text decides the model's output, so the server does not rewrite it to improve caching.
- Images (Native Vision, on by default): text and image requests reuse each other's prefix, up to the first image that differs. See [vision.md](vision.md#prefix-reuse-and-feature-cache).
- The previous answer is normally prefilled again on the next turn: clients send back trimmed or re-rendered text that does not tokenize to the generated tokens, so the match ends at the previous prompt end.
- Prefix resume (an edit before the last prompt end) reuses KV only up to the end of the last contiguous run of prefill chunks in the class of a full chunk, starting at position 0 (`resume_end=` in the `prefix_park_hit` log line). Those are chunks of at least 1,025 rows and, with `DS41_PREFIX_MICRO_CONT=1` (default), single text prompts' chunks of any size.

  Small chunks with images, short prompts prefilled in a batch, and decode do not extend it: every later row depends on that KV. With `DS41_PREFIX_MICRO_CONT=0` small text turns do not extend it either, so a long conversation that grew in them replays most of the prompt after such an edit. Checkpoint hits (appending to the conversation) are not affected.

## Prompt format

Prompts are byte-identical, control tokens included, to the official DeepSeek-V4.1 encoder (`encoding/encoding.py` in the checkpoint). Some client input has no official equivalent. The server handles it as follows:

| Input | What the server does |
| :--- | :--- |
| `developer` role | Same as `system` at that position |
| `tool_choice: "none"` | Tools are left out. Reasoning of earlier turns is then dropped, as for any request without tools |
| No tools, or `tool_choice: "none"`, and the model still writes a tool call | The call is dropped: it is neither a tool call nor text in the reply, so a reply that was only a call has empty content |
| `user` message with tool results and `<system-reminder>` text only | Treated as a tool-loop continuation rather than a new user turn, so active reasoning and KV prefix continuity are preserved even when tools are omitted; blank text or any non-reminder user text still starts a new user turn |
| `tool_choice` `required` / `any` / a named tool | One instruction line after the tool schemas; a named tool also hides the other schemas. This guides the model and is not enforced: no token mask is built for tools, with any `tool_choice` and with any value of `DS41_JSON_SCHEMA`. So a reply can come without a call, or with arguments that do not fit the tool's schema, and the client has to check them. The engine decodes such a request like any other |
| Conversation ends with an assistant message (or holds only a system message) | A new assistant turn is opened after it. To continue the message instead, set `"wo_eos": true` on it (OpenAI endpoint) |
| OpenAI `response_format` at the top level | With `DS41_JSON_SCHEMA=0` (default): ignored on `/v1/chat/completions`, and a `text.format` other than `text` is rejected with HTTP `400` on `/v1/responses`. With `DS41_JSON_SCHEMA=1`: `json_schema` and `json_object` are enforced during decoding, at nearly the speed of an answer without a schema ([details](tuning.md#server-api)). The schema covers a whole answer: if the prompt ends with a `task`, or with a text to continue (`"wo_eos": true`), the request gets HTTP `400`. The official format also takes `response_format` as a field of a system message, which is supported |
| Anthropic `input_schema` tools | Written as an OpenAI function: `name`, `description`, `parameters`. Other tool fields are dropped |
| Anthropic text after a `tool_use` block | All text first, then the calls |
| Anthropic `redacted_thinking`, `is_error` | Dropped |
| Anthropic `cache_control` | Not part of the prompt, and not needed: shared prefixes are found by comparing tokens ([why the markers place no checkpoints](design-notes.md#5-evaluated-not-built-checkpoints-at-cache_control-markers)). With `DS41_PROFILE_STEP=1` the `[ds41_prof] Anthropic SSE` line counts the markers (`cache_control=tools:1,system:1,messages:2`) |
| Several `thinking` blocks in one message | Joined with a blank line |
| Image in a system or assistant message | HTTP 400 |
| Image placeholder text typed by a user | Encoded as ordinary text. The official encoder refuses it |
| `x-anthropic-billing-header` lines | Removed, so that they do not break prefix caching |

## Completions, tokenizer and request options

| Endpoint or field | What it does |
| :--- | :--- |
| `POST /v1/completions` | OpenAI text completion of a raw `prompt` (string or token IDs), streaming and not. `n` and `best_of` must be `1` |
| `echo: true, logprobs: 1` | Prompt scoring on `/v1/completions`: returns the log probability of every prompt token. Non-streaming, `max_tokens` `0` or `1`. A scoring request waits until running generations finish, and new requests queue behind it until it has run |
| `logprobs` on `/v1/chat/completions` | Not supported: the field is ignored, and the answer has no log probabilities |
| Turn thinking off | On `/v1/chat/completions`, any of: `reasoning_effort: "none"`, `enable_thinking: false`, `thinking: false`, `thinking: {"type": "disabled"}`. `chat_template_kwargs` takes the last three too, and `thinking_mode: "chat"` |
| `reasoning_effort` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max` or a whole number from 0 to 100. On `/v1/chat/completions` also in `chat_template_kwargs`; the field at the top level wins if both are there. It only counts with thinking on |
| `thinking_token_budget` | At most so many tokens of thinking, then the answer ([more](#a-budget-for-the-thinking)). Not on `/v1/completions` |
| `temperature` | Zero selects the most likely token. Positive values below 2<sup>−20</sup> are rounded up to 2<sup>−20</sup>. |
| `top_p`, `top_k`, `min_p` | Served exactly, also together ([order and speed](tuning.md#top_p-top_k-and-min_p)). `/v1/responses` takes only `top_p`. Without `temperature`, it is 1. At `temperature: 0` and for prompt scoring they change nothing. |
| `frequency_penalty`, `presence_penalty`, `repetition_penalty` on `/v1/chat/completions` | Not supported: the fields are ignored |
| `stream_options: {"include_usage": true}` | On `/v1/chat/completions` and `/v1/completions`: a stream ends with one more chunk that has the token usage and an empty `choices` list, as in the OpenAI API. Without it a stream has no usage |
| `GET /v1/models` | Lists each model with `max_model_len`, `max_output_tokens` (the most that `max_tokens` can ask for), `default_output_tokens` (used without `max_tokens`) and `reasoning_effort_presets` (suggested values `[0,25,50,75,100]`, with `0` for thinking off) |
| `POST /tokenize` | `{"prompt": "...", "add_special_tokens": false}` returns `tokens`, `count` and `max_model_len` |
| `POST /detokenize` | `{"tokens": [...]}` returns the text as `prompt` |
| `cache_salt` | String up to 4,096 bytes. Requests with different salts never share a cached prefix. Only for `/v1/chat/completions` and `/v1/completions` without images; HTTP `400` elsewhere |
| `ignore_eos` | `true` keeps generating after the end-of-sequence token until `max_tokens` or a stop sequence. Only for `/v1/chat/completions` and `/v1/completions` without images; HTTP `400` elsewhere |

## When all slots are busy

The server runs up to `DS41_MAX_SLOTS` (up to 128) requests at once by default; set `DS41_MAX_ACTIVE_REQUESTS=64` with `DS41_MAX_SLOTS=128` to cap running requests at 64 and reserve the remaining slots for parked prefix reuse. One more running request gets HTTP 503 (`engine busy or admission rejected`), or 529 on `/v1/messages`, and the client has to try again. With a waiting list it waits for a free slot instead:

Add `DS41_WAITLIST=64` inside your existing `DS41_ENV=(...)` array in `cluster.conf` (only rank 0 uses it; keep existing entries such as `DS41_ENGRAM_CACHE_MIB=384` on 1–2 Sparks or `DS41_ROCE_QP_TIMEOUT=14` / `DS41_SPARKNET_MAP=...` on 4 Sparks rather than adding a second `DS41_ENV=(...)` line). If `cluster.conf` does not define `DS41_ENV` yet, add:

```bash
DS41_ENV=(DS41_WAITLIST=64)
```

| Setting | Default | Meaning |
| :--- | :--- | :--- |
| `DS41_WAITLIST` | `0` (off) | How many requests may wait. `64` is a good start. At most 128 up to 64 slots |
| `DS41_WAITLIST_SECS` | `45` | Longest wait. Many proxies give up after 60&nbsp;s of silence |
| `DS41_WAITLIST_MIB` | `128` | Memory for all that wait: the request as it came, its tokens, its pictures and, for `/v1/responses`, its input as it is kept for the store. 64 prompts of 262,144 tokens need about 128&nbsp;MiB |

- An eligible request can wait for a running slot or for other requests to release their logical KV reservations. Count the prompt plus the full output limit for each active request, even if it has generated very little so far. A request that exceeds the pool or the context limit on its own cannot wait.
- Requests normally start in arrival order. If the oldest request is blocked on KV, up to two smaller requests that fit can pass it. The next ones wait for the oldest request to get its turn or leave the list.
- The engine still checks memory at admission. A full list or an expired wait gives the usual 503 or 529. Invalid input, shutdown and hard memory limits keep their usual error handling.
- Until a request starts, the server sends nothing, not even the header of a stream. So a refusal is always a real error, never a broken stream. The client must allow that much silence.
- A client that hangs up leaves the list within about a quarter of a second and never starts. Only if it had sent more on the same connection behind its request, the server cannot see that, as without a list.
- Requests with `echo` or an enforced JSON schema never wait and get the 503 at once, because the list cannot count their memory.
- Prompt logprob scoring can run while generation slots are empty. Check `ds41_scoring_active` and `ds41_scoring_queued` alongside `ds41_active_slots`, `ds41_queue_depth` and the optional waitlist before maintenance. A scrape cannot prevent new arrivals.
- `/metrics` shows `ds41_waitlist_requests`, `ds41_waitlist_bytes` and `ds41_waitlist_total` with `started`, `full`, `expired` and `left`. The time to the first token includes the wait.

What the list does not do:

- **Protect a stored chat.** When all slots are busy, a waiting follow-up may have to read its text again.
- **Hold the place of a picture that must be read again.** Such a request can go back to the list when its turn comes, and is refused if there is no room for it or its time is over.
- **Interrupt a prompt scoring** (`echo` with `logprobs`). It runs alone. While one runs, nobody starts and a refusal can come later than `DS41_WAITLIST_SECS`. Requests that arrive while a scoring waits for its turn are not in the list yet.
- **Reserve a connection for `/health`.** The server takes 256 connections at once (four per slot above 64 slots). When waiting, running and unfinished requests use them all, `/health` gets a 503, too.

## Numerical faults

If NaN or Inf appears in a request's hidden state, logits or KV state, or its last hidden state is all zeros, the engine stops that request instead of sampling from it. The same happens if a draft contains a token that does not exist. Other requests continue.

- **OpenAI:** HTTP 500 with `error.code = "numerical_fault"`. In a stream: an `error` event and no `[DONE]`.
- **Anthropic:** HTTP 500 or an `error` event of type `api_error` whose message starts with `numerical fault`.
- The slot is reset on all ranks and never enters the prefix cache, so a retry starts from clean state. Exception: with `DS41_NVME_KV=1`, a prefix that was restored from the SSD stays there and can be restored again. If a retry fails too, change the beginning of the prompt or restart with `DS41_NVME_KV=0`.
- `/metrics` counts these requests in `ds41_numerical_faults_total`. Rank 0 logs `numerical fault rank=0 req=...`.
- Every rank logs what it saw: `numerical fault rank=R` with the slot or row and the check (`kv-latent`, `head`, `router`). Lines marked `log-only` never end a request. At startup each rank prints `fault reporting on rank=R`.

KV state is checked when it is stored, not when it is read. A value that goes bad in memory afterwards (for example in the sliding window) is not reported: attention turns NaN into a large finite value, so that request gets wrong tokens. Other requests are not affected.

One event can be a transient memory error. Repeated events point to a damaged pack or a failing node: stop serving, then compare the pack checksums and run hardware diagnostics.

## A budget for the thinking

`max_tokens` counts the thinking and the answer together, so long thinking can use it up before a tool call starts. `"thinking_token_budget": 6144` ends the thinking after 6,144 tokens at the latest. The model then goes on with the answer or the tool call. It works on `/v1/chat/completions`, `/v1/messages` and `/v1/responses`, also with streams, tools, stop words and a JSON schema.

- **It counts inside `max_tokens`.** Leave room for the answer. A budget as large as `max_tokens` changes nothing. `0` starts the answer at once.
- **Until the budget is used up the text is the same** as without one, always at temperature 0, and with a seed and a higher temperature in the default verify mode. With `DS41_SPEC_VERIFY_MODE` set to `token`, `block` or `c1_block`, seeded text can differ near the cut, and a chat next to it can change its verify mode and with it its text.
- **Then only `</think>` is allowed,** in the middle of a sentence if need be, but not inside a character: up to three more tokens finish it, or it is left out if `max_tokens` leaves no room for them, and only that character can differ from the text without a budget. `reasoning_tokens` counts all of these tokens, `</think>` included.
- **The answer says if it happened:** `"thinking_budget_reached": true` or `false`, only for requests with a budget. It is also true if the model ended its thinking by itself exactly there. It is next to `finish_reason`, next to `stop_reason`, or in the `ds41` object of `/v1/responses`. In a stream it comes in the last chunk with a choice, in `message_delta` or in the last event.
- **The answer can be worse or missing.** The model did not plan to stop there, and it can still run into `max_tokens`.
- **Speed:** as without a budget, up to the last few tokens before it and again behind `</think>`. Other chats are not slowed down. Not measured yet.
- **`thinking.budget_tokens` of `/v1/messages` is something else:** as before, it only picks the reasoning effort.

## Responses API

| Endpoint | What it does |
| :--- | :--- |
| `POST /v1/responses` | Create a response, as JSON or as named SSE events with `"stream":true` |
| `GET /v1/responses/{id}` | Read a stored response |
| `DELETE /v1/responses/{id}` | Delete a stored response |

```bash
curl -fsSN http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' -d '{
  "input": "What is the weather in Paris?",
  "reasoning": {"effort": "low"},
  "tools": [{"type": "function", "name": "get_weather", "description": "Current weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}],
  "stream": true
}'
# Send the tool result with the IDs from the response
curl -fsS http://127.0.0.1:8199/v1/responses -H 'Content-Type: application/json' -d '{
  "previous_response_id": "resp_...",
  "input": [{"type": "function_call_output", "call_id": "call_...", "output": "18 C, sunny"}],
  "tools": [{"type": "function", "name": "get_weather", "description": "Current weather",
             "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
}'
```

As in the OpenAI API, `instructions`, `tools` and `reasoning` apply to one request only. Repeat them on every turn; a change also costs the [cached prefix](#what-the-cache-reports-and-where-it-stops).

### Input and output

- **Input items:** messages with text and (unless `--no-vision` is set) `input_image` data URLs; `reasoning`; `function_call` and `custom_tool_call` with their `*_output` items, whose output may hold text and images. Outputs of parallel calls are put in call order. An output without a matching call is rejected.
- **Reasoning** is the full trace, as `reasoning_text` content. The server does not write summaries. Reasoning in the history is kept in the prompt on every later turn; a client that drops `content` from the `reasoning` items it sends back loses it, while `previous_response_id` keeps it.
- **Effort:** `none` turns thinking off; `minimal` and `low` map to 50, `medium`, `high` and `xhigh` to 75, `max` to 100. An integer from 0 to 100 also works. The default is 75.
- **Tool calls** stream as they are generated. A call cut off by the token limit or by an engine failure gets no `done` event, is left out of `output` and is not stored. A malformed call ends the response with `response.failed`. Run a tool only after its `response.output_item.done`.
- **Tool namespaces**, in which some coding agents declare most of their tools: a tool of type `namespace` holds `function` and `custom` tools. The model sees them as `namespace::name`, as on `/v1/chat/completions`, and a call has the two in its fields `namespace` and `name`. Send both back with the call. The name of a tool in a namespace has no `::`. The model reads the description of a namespace with each of its tools; with the names, these copies may take 4 MiB per request.
- **`parallel_tool_calls: false`** is enforced: generation stops after the first complete call.
- **Usage** reports `input_tokens_details.cached_tokens` and `output_tokens_details.reasoning_tokens` (tokens up to and including `</think>`).
- **`seed`** is accepted as an extension.

### Unsupported parameters

| Handling | Parameters |
| :--- | :--- |
| Rejected with HTTP `400` and the parameter name | `background`, `conversation`, `prompt`, `max_tool_calls`, `context_management`, `truncation: "auto"`, `text.format` other than `text` (allowed with `DS41_JSON_SCHEMA=1`), `text.verbosity` other than `medium`, log probabilities, `service_tier` other than `auto` or `default`, hosted tools such as `web_search`, `allowed_tools`, `item_reference` and file inputs, `file_id`, and any unknown parameter |
| No effect; listed in `ds41.ignored_parameters` | `user`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `client_metadata`, `reasoning.summary`, `include: ["reasoning.encrypted_content"]`, a tool's `strict`, image `detail` |
| Given to the model as an instruction, not enforced; listed in `ds41.advisory_parameters` | `tool_choice` `required` or a named tool, a custom tool's grammar |

The `ds41` object in every response also has the effective `reasoning_effort`, and `thinking_budget_reached` for a request with a [budget](#a-budget-for-the-thinking). `POST /v1/responses/{id}/cancel` returns an error because there is no background mode; close the connection to cancel.

### Stored history

`previous_response_id` continues from any stored response, and several requests can branch from the same one. Each turn stores only its own items and shares the earlier ones, so evicting or deleting a parent does not break its descendants.

An ID only finds the stored items. Every request renders and tokenizes the whole conversation under its current settings, and the engine reuses cached KV only where the token IDs match under the [exactness rule](#exactness-rule). The prompt is the same as when the client sends the whole conversation.

| Variable | Default | Effect |
| :--- | ---: | :--- |
| `DS41_RESPONSES_STORE_MAX` | `512` | Stored responses; the least recently used goes first. `0` disables storage |
| `DS41_RESPONSES_STORE_MIB` | `256` | Memory for stored items and responses on rank 0, shared history counted once. While `MemAvailable` is below `DS41_MIN_FREE_MIB` + 512, a store above a quarter of this keeps its size: a new response is always stored, and the oldest ones make room |
| `DS41_RESPONSES_TTL_SECS` | `3600` | Idle time before a response is dropped. `0` disables expiry |

**Privacy:** the server has no authentication, and clients are not isolated from each other. Any client that can reach the port and has a response ID can read, continue or delete that conversation. IDs are 128-bit random values, so treat them as secrets and keep them out of shared logs.

`store` defaults to `true`, as in the OpenAI API. Send `"store": false` to keep a single response out of the store, or set `DS41_RESPONSES_STORE_MAX=0` to turn storage off. Deleting a response leaves its items in memory while a stored descendant still uses them; delete the descendants too. The store is never written to disk and is lost on restart.

### NVMe tier (optional)

`DS41_NVME_KV=1` (default off, experimental) stores conversations that have been idle for a minute in one preallocated file per node. A conversation that was evicted from memory, or whose engine was restarted cleanly, is then read back instead of prefilled again.

- **Privacy: token ids and KV state of conversations are written to disk, unencrypted.** The file is `rank<r>.kv`, mode 0600, in a 0700 directory. Leave the tier off if conversations must not reach the disk.
  - **Lifetime:** a conversation is erased 7 days after its last use (`DS41_NVME_KV_TTL_HOURS`). Every restore or cache hit restarts the time. An expired conversation is never restored, also right after a start.
  - **Size cap:** 32 GiB per node (`DS41_NVME_KV_GIB`). The least recently used conversations go first. The tier stays off if less than 64 GiB would remain free.
  - **Erasing** overwrites the blocks with zeros in the background, at the same limited rate as storing. It also covers conversations that were evicted, replaced by a longer turn or left by a crash, within about an hour. It only happens while the engine runs: after stopping for good, or turning the tier off, use `wipe`.
  - **Wipe now:** run `python3 scripts/nvme_kv_ctl.py wipe` on every node, with the engine running or stopped. `status` shows the number of entries, bytes, the oldest and newest last use, the TTL and what still waits to be erased, without content.
  - An SSD may keep old cells internally after both. Use disk encryption if that matters.
- **Exactness:** a restored conversation becomes an ordinary parked one, under the same [exactness rule](#exactness-rule). Every byte is checked against the checksum taken when it left the GPU, and all ranks must agree; otherwise the request prefills cold.
- **Restarts:** the file is used only by the same library, weights, GLP file and alpha, vision setting and `DS41_*` settings. Any difference empties it. A clean stop stores what is still missing; a crash loses conversations used in the last minute.
- **Not stored:** image conversations, prompts under 8,192 tokens, and state with a [numerical fault](#numerical-faults).

Settings are in [tuning.md](tuning.md).

## What to check before measuring

The launcher compares SHA-256 digests of the executable, library, pack manifest and tokenizer across all ranks. Each rank must have a readable, nonempty `engram_hash_meta_1214.bin` and both L1 and L14 tables.

The launcher compares the two tables with the SHA-256 in `engram_manifest.json`, but it skips this check with `DS41_VERIFY_ENGRAM=0`, without a manifest in the pack directory, and for tables from `scripts/rebalance_engram_shards.py`. For those tables the engine checks only the header (layer, rank, world size) and the file size, not the data.

A table that has not changed since its last check is not read again. All other rank-specific files, and tables whose check was skipped, are only verified by the per-rank checksums above. Keep those checksum lists and the revision files with the run.

Inspect the logs of all ranks before collecting results.

```bash
hosts=(spark-01 spark-02 spark-03 spark-04)   # as in cluster.conf
for r in "${!hosts[@]}"; do
  ssh "${hosts[r]}" "grep -E 'attached Engram|Engram runtime ready|max_prefill_chunk|READY engine' .cache/ds41-fast-cluster/rank$r.log"
done
```

- Require both `attached Engram L1 ` and `attached Engram L14 ` on **each** rank. A single active table can produce a positive Engram summary. Stop on any missing attachment.
- Check for `READY engine='ds41-fast-sm121a-v0.6-tp4'` (`-tp3`, `-tp2` or `-tp1` with fewer Sparks). The current engine still logs this v0.6 name, so it does not mean an old build is running.
- Check for the `kv_tokens` and `slots` of your config (`20971520` and `64` in the four-Spark example), `kv_packed_only=1`, `cert_int8=0ulp-g16` (`0ulp-on` with `DS41_LMHEAD_G16=0`) and the intended speculative depth. Compare the startup agreement values of all ranks. The agreement record covers a subset of runtime settings.
- Check the effective cache size and prefill chunk. Memory pressure can reduce the requested 8192 MiB cache or 16384-token prefill chunk. Record the effective settings and investigate discrepancies before using the results.
- If startup fails, inspect the rank logs under `~/.cache/ds41-fast-cluster/` and check `MemAvailable`, pack paths, device names, GIDs and peer reachability. The launcher attempts to roll back the failed generation. Use the same config to stop any remaining ranks.

## Configuration reference

Start from the example for [four](../scripts/cluster.conf.example) or [three](../scripts/cluster3.conf.example) Sparks. The [tuning reference](tuning.md#1-operational-settings-scriptsclusterconfexample) describes every setting, its range and its default.

- One assignment per line, and each array on a single line.
- Use absolute paths such as `/path/to/ds41-pack-tp4` for custom locations. The built-in paths resolve under each remote account's home directory.
- Put engine options in `DS41_ENV`. Variables exported on the launch host do not reach the workers.
- Set Vision and GLP through the [launcher flags or settings](#vision-and-opt-in-features). The launcher rejects them inside `DS41_ENV` and `DS41_EXTRA_ARGS`.

All ranks process the same sequences, so count the aggregate KV pool once. Use the launcher rather than the Rust binary: started directly, it defaults to 128 slots on four Sparks (64 on three, 16 on one or two), 2,097,152 KV tokens and port 18899. The launcher reserves the HTTP bind address and the worker roles.

Use `ibv_devinfo` to check the devices and port state. Match the GID index to the RoCEv2 interface on every node. The engine reads the ordered `DS41_PEERS` list. The legacy `DS41_PEERS_RAIL1` list does not configure a second set of engine peers. Every address in `DS41_PEERS` must be reachable from every node.

The launcher defaults to a preflight and watchdog floor of 3072 MiB available RAM. It also attempts optional cache dropping (`drop_caches=3`) and memory compaction (`compact_memory=1`) before launch so more contiguous 2 MiB GPU blocks are available on long-uptime nodes. Set `DS41_PREBOOT_COMPACT=0` to skip that step.

### Swap

When free memory gets low, Linux moves memory of quiet programs to the SSD. With `vm.swappiness=0` it drops its copies of files first and hardly ever swaps. If memory really runs out, it may then end a program sooner. I recommend this for every number of Sparks, but it is not required:

```bash
sudo sysctl vm.swappiness=0                                                  # until the next restart of the machine
echo 'vm.swappiness = 0' | sudo tee /etc/sysctl.d/90-ds41-swappiness.conf    # also after a restart
```

It saves writes to the SSD. In one test that filled the memory on purpose, two Sparks with the value 60 wrote 1.7&nbsp;GB each, and two with 0 wrote 0.02&nbsp;GB each. Expect less in a normal start. I have not measured that answers get faster. The launcher never changes this setting. To go back, delete the file and set the old value (often 60).

### Long pauses

The GPU driver asks Linux for memory in pages of 2&nbsp;MiB. After days of use, free memory can be cut into smaller pieces. Linux then has to compact memory for every such page, which takes from a tenth of a second to several seconds, and answers and prompts pause meanwhile. `MemAvailable` looks normal. Two signs show it: `sudo journalctl -k | grep NV_ERR_NO_MEMORY` lists many lines from the time of the pause, and lines with `grow +` in the log of the engine end with thousands of `ms` instead of a few.

The server sets aside the pages that it needs later (`DS41_TP2_HOLD_MIB` in [tuning.md](tuning.md)), so on one or two Sparks with little of such memory the start takes a few seconds longer instead of the first long prompts.

When a prompt needs more context memory and a Spark cannot get it within 5&nbsp;s, all Sparks take the step back, and the server tries once more, now only for what the prompt needs. Other answers wait during these two tries, about 10&nbsp;s together and at worst about 17 to 20&nbsp;s (calculated, with the slowest page seen so far at the end of each), and a client that disconnects meanwhile is only noticed afterwards.

If the second try fails too, the context memory does not grow for 30&nbsp;s. Running answers go on in that time, and prompts that fit into the memory that is already there are served as usual. For a longer one the server drops idle conversations from its prefix cache. If that is not enough, this one request gets HTTP 503 (529 on `/v1/messages`) with the text `try again in a minute`. After the 30&nbsp;s the server tries to grow again; it does not need a restart for that.

An image can need the two tries twice. In the log these tries have the word `REJECTED` and 5000&nbsp;`ms` or more, followed by a line with `free memory may be in small pieces`. If they come back often, restart as described below. Three and four Sparks have much more free memory, so this should be rare there.

If pauses remain, stop the server and run this on every node before the next start:

```bash
sync; echo 3 | sudo tee /proc/sys/vm/drop_caches; echo 1 | sudo tee /proc/sys/vm/compact_memory
```

The launcher does the same before each start if `sudo` works without a password for the user on that node, and otherwise skips it. Compaction cannot move every piece. If it does not help, restart the node. Three and four Sparks have much more free memory and rarely need this.

### A client that reads too slowly

The server keeps up to 256 steps of a stream for a client that does not read, on top of what the network holds. Then it stops this request, so that it does not hold up the others. The stream ends with the error `the client did not read the answer fast enough` (with the code `client_too_slow` on `/v1/chat/completions` and `/v1/completions`), the log usually names the request, and `/metrics` counts it in `ds41_slow_clients_total`. This is not a fault of the engine: `/health` stays at 200. Answers without a stream are not affected.

### After an error that stops the engine

If a drive, the network between the Sparks or the GPU fails during a step, the engine does not guess: the running requests get HTTP 500 (`engine step failed`), and from then on every request is refused at once (`engine submit failed`). `GET /health` answers 503 with `{"status":"faulted"}`. The server process on the first node stays, so that its log and `/health` can be read, but it does not recover by itself. The first line with `FATAL` in the log of each node names the cause.

Stop the server on all nodes and start it again:

```bash
scripts/cluster_stop.sh --config cluster.conf
scripts/cluster_start.sh --config cluster.conf
```

A program that watches the server has to do the same: when `/health` answers 503 with `faulted`, stop all nodes and start them together. Restarting one node does not help. `cluster_start.sh` alone refuses with `already running`. If the error comes back, check the drive or the cable that the log names before you go on.

#### Two to four Sparks: set a longer network limit

From v0.6.0 to v0.19.0, a short pause of the network between the Sparks could stop the engine, even with good cables. Requests then get an error, and `/health` answers 503 until you start the server again. The log of v0.19.0 has, for example, `first fault: timeout (5)` on some nodes and `first fault: transport failed (3)` on another. The network card gave up too soon. With a limit of `14` it keeps trying several times longer.

Add `DS41_ROCE_QP_TIMEOUT=14` to the `DS41_ENV=(...)` line of your `cluster.conf` and start the server again. The example files already have it. With sparknet, as on a [ring of four Sparks](switchless-ring.md), remove `SPARKNET_ROCE_QP_TIMEOUT=10` from that line instead.

## Qualify and measure

Run on rank 0 with profiling disabled and no other clients. Keep all SSH targets in the command so the suite checks RDMA counters. Use the fixed-seed harness for C1. The full suite measures C2, C4, C8, C16, C32 and C64 decode, cold prefill and long-context decode. Use `--concurrencies 32,64` to limit the concurrent decode sweep to those two levels.

```bash
hosts=(spark-01 spark-02 spark-03 spark-04)   # as in cluster.conf
mkdir -p receipts
rdma_hosts=$(IFS=,; echo "${hosts[*]}")
python3 tools/bench_full_suite.py --mode qualify --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/qualify.json
python3 tools/bench_c1_fixed_seed.py --out receipts/c1.json
python3 tools/bench_full_suite.py --mode full --check-rdma-hosts "$rdma_hosts" \
  --output-json receipts/full.json
```

Stop the cluster from rank 0 when finished, including after a failed benchmark.

```bash
scripts/cluster_stop.sh --config cluster.conf
```

### Reading results

Compare with the [published results](tp4.md#results) only after qualification passes. Require all requests to succeed and zero `packet_seq_err` deltas. Without the host list, the RDMA check is skipped. The full suite includes the long-context cases. To rerun those alone, use `--mode longctx` with a separate output file.

The C1 harness uses T=1, thinking enabled, a 256-token limit and seeds 42–49 for prose and 142–145 for code. The full suite salts cold prompts on each run. `--mode qualify` compares eight answers at once with each other at temperature 0, and with the same answer alone at temperature 1.

Neither tool compares two starts, for example with and without `DS41_SPEC_K=0`: the full suite changes its prompts on every run, and the C1 harness does not save the answers. Send your own fixed prompts and seeds to both starts and compare the text.

Keep configs, logs and raw receipts private. They may contain paths, SSH aliases, URLs and prompt data. Review and sanitize any excerpts before sharing.

## Offline checks and mock server

Run `make test-host`, `make test-pack`, `make test-sim` and `make test-front` separately to isolate failures. Confirm that the pack round-trip fixture was generated. The C++ pack reader test can skip a missing fixture. For a local HTTP smoke test on Linux, run the following command and query `http://127.0.0.1:18899/health` from another terminal. On macOS use the `.dylib` extension.

```bash
make all
cargo run --manifest-path front/Cargo.toml -- --allow-scaffold \
  --lib build/libds41_mock.so --bind 127.0.0.1:18899
```

Use the mock only for frontend checks. It provides no model performance results.

## Fixes in v0.20.1

- **Two to four Sparks, a late command could stop the engine.** Commands for pictures and for the log probabilities of a prompt go over the network of `DS41_PEERS`. When such a command reached some of the Sparks more than 5&nbsp;s after the others, for example over Wi-Fi, the engine stopped and had to be started again. Now all Sparks first wait for each other over the cables. A command that is late by less than 15&nbsp;s (pictures: mostly 30&nbsp;s) only costs that time. Later than that, the engine still stops. Also in v0.19.0 and older.

Checked with commands that came 8&nbsp;s late on two of four Sparks: v0.20.0 stops, v0.20.1 answers all requests. Load tests: 486 requests on two Sparks and 854 on four, no errors. On three Sparks only the tests without hardware ran.

## Fixes in v0.20.0

- **Stopping the server** gives it up to half a second to send the last replies, including HTTP 503 for a prompt it stopped scoring. Queued requests also get an error if the engine thread crashes during shutdown.
- **HEAD replies** have no body. A wrong method on a known address still gets the same plain 404. Unknown API addresses get a JSON error.
- **On one or two Sparks**, raising `DS41_MIN_FREE_MIB` now leaves more RAM free when the server chooses how many experts to keep. With the default the choice is the same as before.
- **Temperatures below 0.000001** could give the wrong token. The answer of a seed can change there.
- **Spaces and new lines at both ends of an answer** arrive now. Before, the server cut them, so pasted code lost the indentation of its first line.
- **Many large requests with new pictures at once:** a request that waits for the picture decoder no longer keeps the decoded file of that picture, and such requests have a common memory limit. Above it a request gets HTTP 503 or 529 and can be sent again. Before, 80 of them with 15&nbsp;MiB each could take more than 4&nbsp;GiB on the first Spark. Requests that are still arriving do not count yet.
- **Long lists and objects as tool arguments** are sent in one piece. While the model wrote them, a stream was silent, so a program or proxy could give up. Now it gets a sign of life every 10&nbsp;s by default.
- **Two to four Sparks, a short pause of the network** could stop the engine. The network card now keeps trying several times longer. Since v0.6.0.
- **Three Sparks, long pauses with `DS41_PEERS` on Wi-Fi:** running chats no longer wait for that network when a conversation leaves the memory, the context memory grows or a picture is shared. With four long prompts 7 of 8 rounds had a pause above 1.6&nbsp;s, now none ([table](tp3.md#control-traffic-over-the-cables)).
- **Three and four Sparks, a long prompt that never started:** from about 17,000 tokens on (25,000 on three) it could wait without end while short prompts kept coming next to running answers. Now at most three rounds of short prompts go first. In v0.12.0 to v0.19.0, on three Sparks since v0.16.0.
- **A full drive** could stop the engine while `/health` still said `ok`, because the log could not be written. Now the server goes on without that line. If its engine thread ends for another reason, `/health` turns to `503` and all requests get an error at once. A server can now also be stopped while the drive is full. Also in v0.19.0.
- **Three Sparks, many long chats:** the context memory could grow until the watchdog stopped the server. It now stops growing 512&nbsp;MiB earlier, as on one and two Sparks.
- **Three and four Sparks, too little free memory:** if the pack cannot fit, the start says so before it loads the model. If only the larger prompt chunks do not fit, it uses smaller ones and logs a warning.
- **An interrupted start** no longer blocks the next one while it reads new Engram files.
- **A drive that hangs** while the server stops can no longer write into memory that was already freed. Very unlikely, and also in v0.19.0.
- **One Spark, memory runs out while a draft is prepared:** the engine now always stops with a final error, as the server already did. Before, a program that calls the library itself could try the step again and get other tokens.
- **A [numerical fault](#numerical-faults)** during an answer ends the request at once also with `DS41_END_EARLY=0`. If the cleanup after a fault fails halfway, the engine stops instead of going on.
- **A [numerical fault](#numerical-faults)** also removes the cached prompt it may have come from. A second chat that had started from the same prompt and was still running could bring it back into the cache. Very unlikely, and also in v0.19.0. A copy on the SSD (`DS41_NVME_KV=1`, off by default) is not removed yet.
- **Turning thinking off:** `"thinking": {"type": "disabled"}` and `chat_template_kwargs: {"thinking_mode": "chat"}` were ignored in chat completions and now work.
