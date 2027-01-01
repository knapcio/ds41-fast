# Reference Tools

Offline verification, benchmarking, calibration, and training utilities for `ds41-fast`.

| Tool | Purpose |
| :--- | :--- |
| `tools/audit_first_rejection_oracle.py` | Re-scores recorded `DS41TRC2` traces and evaluates prompt-held-out speculation tree plans via the native host bridge. |
| `tools/audit_first_rejection_oracle.cpp` | C++17 native bridge compiled by `audit_first_rejection_oracle.py` to match host scorer rounding and tie-breaks. |
| `tools/bench_c1_fixed_seed.py` | Runs a deterministic 12-prompt fixed-seed single-stream (`T=1.0`) A/B benchmark for lossless speculation settings. |
| `tools/bench_full_suite.py` | Stdlib-only benchmark and lossless qualification suite (`quick`, `full`, `longctx`, `qualify`) for a running server. |
| `tools/bench_pd_retention.py` | Stdlib-only paired Prefill/Decode coexistence retention and Issue #90 no-writer arrival benchmark (`P`, `D`, `P+D`, and long+short without active decoders) with strict `cached == 0` and answer-parity checks. |
| `tools/build_corpus_suffix.py` | Builds and cross-validates read-only corpus suffix trees (`DS41CSUF` v1) from `.trc2` traces or `.jsonl` token streams. |
| `tools/calibrate_dspark_proposal.py` | Stdlib-only sweep and live-evaluation harness for DSpark block-verify proposal parameters. |
| `tools/check_prefix_parity.py` | Compares answers after prefix reuse (edited tails for `DS41_L20_CKPT`, short follow-up turns for `DS41_PREFIX_MICRO_CONT`) with cold prefills on a running server, and with `--compare-logs` the `DS41_PREFIX_DIGEST=1` hashes of every rank. |
| `tools/fit_draft_sibling.py` | Fits the four numbers of `DS41_SAMPLED_SIBLING` from `DS41_SPEC_TRACE` recordings or a table, and shows how well they predict. Needs `numpy`. |
| `tools/fit_layer_budgets.cpp` | Derives the table of `DS41_TP2_CAP_PROFILE=routed` again from `tools/layer_budgets/miss_curves.csv`: missing experts per decode step and layer for each number of places in RAM, from recorded decode steps of 14 own prompts. Counts only, no text. |
| `tools/golden_teacher_1214.py` | Single-Spark out-of-core PyTorch 40-layer reference forward pass (`golden-forward`) and router `U(M)` profiler (`profile-routing`) against the official checkpoint (`capture-traces` additionally requires an external `train/eagle3/extract_teacher_traces.py` module). |
| `tools/make_encoding_golden.py` | Generates `front/testdata/encoding1214_golden.jsonl` from the official DeepSeek-V4.1 checkpoint encoder and tokenizer. |
| `tools/scan_sm121_binary.py` | Build-time guard verifying `sm_121` cubin/PTX loadability and reviewed SASS memory-op manifests with `cuobjdump`. |
| `tools/spinwfe/` | Opt-in `LD_PRELOAD` shim for ARM64 `FEAT_WFxT` hosts that lets the two sparknet polling threads wait in `WFET` instead of spinning, with a stand-in test that needs no engine. See its [README](spinwfe/README.md). |
| `tools/test_tools_offline.py` | Offline mock-server unit test suite for `bench_full_suite.py`, `bench_pd_retention.py`, `calibrate_dspark_proposal.py` and `check_prefix_parity.py`. |
| `tools/train_dspark_conf_and_markov.py` | Trains, evaluates, and exports lossless DSpark confidence-head and Markov drafter weights. |
| `tools/train_res16_adapter.py` | Trains, evaluates, and exports frozen-DSpark residual logit calibrators (`DS41R16A` / `DS41R16B`) from traces. |
| `tools/train_b2_adapter.py` | Trains and calibrates `DS41C16B` draft adapters and renewal tree parameters from recorded `T=1.0` `DS41TRC2` traces. |

## Common Usage

```bash
# Run offline unit tests for the stdlib benchmark and calibration CLIs
python3 tools/test_tools_offline.py

# Derive the table of DS41_TP2_CAP_PROFILE=routed again and compare it with the one in the code
c++ -std=c++20 -O3 -Iinclude tools/fit_layer_budgets.cpp -o /tmp/fit_layer_budgets && /tmp/fit_layer_budgets fit tools/layer_budgets/miss_curves.csv

# Run the live qualification suite against rank 0
python3 tools/bench_full_suite.py --url http://127.0.0.1:8199 --mode qualify

# Run the single-Spark out-of-core 40-layer PyTorch reference against a local checkpoint
python3 tools/golden_teacher_1214.py --model-dir /path/to/DeepSeek-V4.1-Flash-1214 --mode golden-forward --seq-len 136
```
