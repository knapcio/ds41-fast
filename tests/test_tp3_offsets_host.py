#!/usr/bin/env python3
"""Source scan: tensor offsets and shard sizes must come from ds41_tp_layout.hpp.

At world_size 3 the attention, vocabulary and hidden shards are uneven (24, 24 and 16 heads), so
`rank * local_size` and `total / world_size` are wrong. This test rejects both forms in src/runtime,
src/engine and the sharded-read header unless ALLOWED names them with a reason, and rejects ALLOWED entries that no longer
match anything. It also checks that src/runtime/26_moe.cuh takes its width rules from
ds41_moe_w2_geom.hpp, that the LPT and wormhole launchers refuse other widths, and that the pack is
checked with ds41_tp_weight_check.hpp when it is bound. ClusterMesh must use the cabling helpers of
ds41_mesh3.hpp and tell the other ranks which links it uses. ds41_tp_policy.hpp decides which features
run at which world size, so a comparison of the world size with 3 or 4 is rejected unless WORLD_ALLOWED
names it, and the peer order of ds41_tp_layout.hpp must not be written out again.

It reads one expression at a time: an offset built from a renamed rank variable gets past it.
"""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCANNED = ("src/runtime", "src/engine")
SCANNED_HEADERS = ("include/ds41_sharded_reads.cuh",)

CAST = r"(?:(?:static_cast<[\w:]+>|size_t|int|uint64_t)\s*\(\s*)?"
RANK = r"(?:\b(?:[A-Za-z_]\w*(?:\.|->))?(?:rank|rank_|my_rank)\b(?:\(\))?|\bR\b)"
OPERAND = r"(?<![\w.])[A-Za-z_][\w:.]*(?:->\w+)*"
WORLD = r"(?:\b(?:[A-Za-z_]\w*(?:\.|->))?(?:world_size|world_size_|world_|world)\b(?:\(\))?|\bW\b|\bkWorldSize\b)"
PATTERNS = (
    re.compile(CAST + RANK + r"\s*\)?\s*\*\s*\(*\s*" + CAST + r"(?P<x>" + OPERAND + r")"),
    re.compile(r"(?P<x>" + OPERAND + r")\s*\)*\s*\*\s*" + CAST + RANK),
    re.compile(r"(?P<x>" + OPERAND + r")(?P<div>\s*\)*\s*/\s*)" + CAST + WORLD),
    # A tensor dimension over a literal 4 is the same mistake.
    re.compile(r"\b(?P<x>k(?:NumHeads|OGroups|QLoraRank|HeadDim|VocabSize|HiddenSize|MoeInterSize))(?P<div>\s*/\s*)4\b"),
)

SP = "sequence-parallel rows or all-gather slots: every rank has the same stride, four ranks only"
LOW_RANK = "R is the low rank of a factored embedding, not the TP rank"

# (file, operand, reason). File and operand are full-match regular expressions. An operand that ends in `/`
# is a division by the rank count, any other is a product with the rank.
ALLOWED = (
    (r"2[4-9]b?_\w+\.cuh", r"[\w.]+_sp(_q)?_stride", SP),
    (r"2[4-9]b?_\w+\.cuh", r"(\w+_)?q_bytes(_p15k)?|(kv|qkv|moe)_q(_[ab])?", SP),
    (r"24_engram_kv_write\.cuh", r"(any_plan\.)?(pairs_stride|q_bytes)", SP),
    (r"29_decode_forward\.cuh", r"new_stride|stride", SP),
    (r"35b_l20_ckpt\.cuh", r"l20::kWindowBytes|qb|cfg_\.max_batch_tokens/", SP),
    (r"07_engram_store\.cuh", r"est_k/", "how many entries to pre-touch for one peer; the vectors grow when more are needed"),
    (r"06_cluster_mesh\.cuh", r"quarter_bytes", SP),
    (r"06_cluster_mesh\.cuh", r"bytes_per_rank", "host all-gather: every rank sends the same number of bytes"),
    (r"ds41_sharded_reads\.cuh", r"payload", "all-gather payload: every rank publishes the same number of elements"),
    (r"ds41_sharded_reads\.cuh", r"base|blocks/", "row_shard adds the spare blocks; compared with tp::split_blocks on the host"),
    (r"06_cluster_mesh\.cuh", r"total_elems/|q_elems", "reduce-scatter of padded rows: equal parts"),
    (r"07_engram_store\.cuh", r"part", "equal parts, the last one is cut at the total"),
    (r"23_cqsp_comm\.cuh", r"prefill_cqsp64::kCqsp64O(Flat|Mid)AllDim/|kNumHeads/|bytes", "CQSP-64 gather, four ranks only"),
    (r"05_embed_mhc\.cuh", r"kHiddenSize/", "four CTAs of one kernel, not ranks"),
    (r"22_init_lifecycle\.cuh", r"kMoeInterSize/", "2304 divides by 3 and 4, and the pack can override it"),
    (r"17_eagle3_kernels\.cuh", r"bi|row|tok", LOW_RANK),
    (r"20_weights\.cuh", r"H|V_local|vocab_off|hdr\.vocab_size", LOW_RANK),
    (r"02_env_flags\.cuh", r"bi|dst_row", "R is a template parameter, the lanes of one key row"),
)


# A comparison of the world size with 1, 2, 3, or 4 (or k*WorldSize), and the three-rank peer order by hand.
WORLD_LITERAL = re.compile(r"(?<![\w.])(?:[A-Za-z_]\w*(?:\.|->))*(?:world_size\(\)|world_size_?|world_?|W)\s*(?:==|!=|<|>=)\s*"
                           r"(?:static_cast<\w+>\(\s*)?(?:[1234]u?\b|(?:\w+::)*k\w*WorldSize\b)")
PEER_ORDER = re.compile(r"\brank_?\s*\+\s*[12]\w*\s*\)\s*%\s*3\b")
ONE_ROW = "one row of equal shards is already contiguous, uneven shards have padding"
UNEVEN_SLOT = "a slot is longer than the shard of ranks 1 and 2, so the sender passes its size"
SINGLE_RANK = "single-rank local fast path (no cross-rank exchange needed)"
# (file, code on the same line, how often, reason)
WORLD_ALLOWED = (
    ("22_init_lifecycle.cuh", "if (weights_->world_size() == 3) {", 1, "prints the policy"),
    ("22_init_lifecycle.cuh", "if (W != kWorldSize || V_local * W != ds41::b2::V) {", 1, "adapter file of four vocabulary shards"),
    ("06_cluster_mesh.cuh", "if (world_size != 1 || rank != 0) return false;", 1, "fail-closed LocalNoOpComm validation"),
    ("06_cluster_mesh.cuh", "world_size_ != 4", 16, "precondition of a four-rank algorithm"),
    ("06_cluster_mesh.cuh", "const int hops = (world_size_ == 4) ? 2 : 1;", 3, "rounds of the host hypercube"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 4 && num_elems >= 16u) {", 1, "split of the host all-reduce"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 4) {", 1, "second round of the host all-gather"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 3)", 8, "host collectives of the triangle"),
    ("06_cluster_mesh.cuh", "world_size_ == 3 ? nullptr : link(2)", 1, "the third link of four ranks"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 4 || (tp_policy_.gpu_ring &&", 1, "four ranks also have the host BF16 all-gather"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 4 && ring_direct_active())", 1, "all-to-all of the four-rank ring"),
    ("06_cluster_mesh.cuh", "if (world_size == 2", 4, "quad-rail 400G setup of two ranks"),
    ("06_cluster_mesh.cuh", "world_size_ == 2 && aux_peer_link_", 3, "quad-rail aux link registration of two ranks"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 2 && ring_direct_active())", 1, "direct-ring all-to-all of two ranks"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 2 &&", 1, "quad-rail aux link slab check of two ranks"),
    ("06_cluster_mesh.cuh", "ring_prefill_rs_enabled_ && world_size_ == 2", 1, "work behind the reduce-scatter, tested on two ranks only"),
    ("06_cluster_mesh.cuh", "const size_t tx_part_cap = (world_size_ == 2)", 1, "even-world all-to-all slot division"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 2) return tp2_host_reducescatter_f32_to_bf16(", 1, "pairwise host reduce-scatter of two ranks"),
    ("06_cluster_mesh.cuh", "if (world_size_ == 2) {", 1, "pairwise host all-gather of two ranks"),
    ("03_device_mem_mma.cuh", "if constexpr (W == 4)", 2, "sum order inside a kernel"),
    ("03_device_mem_mma.cuh", "else if constexpr (W == 2)", 1, "sum order inside a kernel"),
    ("03_device_mem_mma.cuh", "if (world == 2)      rt_sp_wo_a2a_reduce4_to_bf16_kernel<2>", 1, "picks the kernel instance"),
    ("03_device_mem_mma.cuh", "else if (world == 3) rt_sp_wo_a2a_reduce4_to_bf16_kernel<3>", 1, "picks the kernel instance"),
    ("22_init_lifecycle.cuh", "if (W == 3 && comm_.sp_prefill_enabled) {", 1, "prints which prefill runs"),
    ("23_cqsp_comm.cuh", "if (M == 1 && W == kWorldSize) {", 1, ONE_ROW),
    ("30_dspark_window.cuh", "if (count == 1 && W == kWorldSize) {", 1, ONE_ROW),
    ("37_early_work.cuh", "} else if (M == 1 && W == kWorldSize) {", 1, ONE_ROW),
    ("25_attention.cuh", "if (W != kWorldSize) qkv_dmr_sink.elem_count_override", 1, UNEVEN_SLOT),
    ("31_dspark_body.cuh", "if (W != kWorldSize) qkv_dmr_sink.elem_count_override", 1, UNEVEN_SLOT),
    ("31_dspark_body.cuh", "p17f_on && (W == 1) && (s_aux_ != nullptr) &&", 1, SINGLE_RANK),
    ("32_dspark_draft.cuh", "weights_->world_size() == 1", 3, SINGLE_RANK),
    ("33_verify.cuh", "weights_->world_size() != 1", 1, SINGLE_RANK),
    ("33_verify.cuh", "(W == 1 ||", 2, SINGLE_RANK),
    ("37_early_work.cuh", "(weights_->world_size() == 1 || comm_.is_graph_capturable);", 1, SINGLE_RANK),
    ("06_cluster_mesh.cuh", "if (world_size == 3", 5, "cabling and handshake of the triangle"),
    ("07_engram_store.cuh", "world_size == 3", 1, "log line: heads per rank in a balanced Engram table"),
    ("12_step_tp4.cuh", "engine->cfg.world_size == 1u", 3, SINGLE_RANK),
    ("14_c_api.cuh", "cfg->world_size == 3u", 2, "experimental notice and ring3 revision in the digest"),
    ("14_c_api.cuh", "cfg->world_size == 2u", 1, "ring2 wire revision and quad-rail flag in the digest"),
    ("14_c_api.cuh", "if (pack_is_sharded && cfg->world_size != ds41::vision_tp::kVisionTpWorldSize) {", 1, "vision pack cut for four ranks"),
)


def strip_comments(text):
    """Blank out comments and string literals but keep the line numbers."""
    pat = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', re.S)
    return pat.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


def scan(text):
    """Yield (line, operand) for every rank product and every division by the rank count."""
    text = strip_comments(text)
    found = set()
    for pat in PATTERNS:
        for m in pat.finditer(text):
            found.add((text.count("\n", 0, m.start("x")) + 1, m.group("x") + ("/" if m.groupdict().get("div") else "")))
    return sorted(found)


def check_offsets():
    errors, used = [], set()
    files = sorted(p for d in SCANNED for p in (ROOT / d).iterdir() if p.is_file())
    files += [ROOT / h for h in SCANNED_HEADERS]
    if len(files) < 40:
        errors.append(f"only {len(files)} files in {', '.join(SCANNED)}: wrong directory?")
    for path in files:
        for line, x in scan(path.read_text(encoding="utf-8")):
            hits = {i for i, (f, op, _) in enumerate(ALLOWED) if re.fullmatch(f, path.name) and re.fullmatch(op, x)}
            used |= hits
            if not hits:
                what = f"{x[:-1]} / world_size" if x.endswith("/") else f"rank * {x}"
                errors.append(f"{path.relative_to(ROOT)}:{line}: `{what}` is wrong for uneven shards. Use "
                              "ds41_tp_layout.hpp, or add it to ALLOWED with the reason it is safe")
    errors += [f"ALLOWED entry matches nothing, remove it: {ALLOWED[i][:2]}" for i in range(len(ALLOWED)) if i not in used]
    return errors


def check_world_literals():
    """Every other comparison belongs in ds41_tp_policy.hpp, where the boot log sees it."""
    errors, used = [], [0] * len(WORLD_ALLOWED)
    for path in sorted(p for d in SCANNED for p in (ROOT / d).iterdir() if p.is_file()):
        where = path.relative_to(ROOT)
        for n, line in enumerate(strip_comments(path.read_text(encoding="utf-8")).split("\n"), 1):
            if PEER_ORDER.search(line):
                errors.append(f"{where}:{n}: use ds41::tp::peer_rank() for the peer order")
            if not WORLD_LITERAL.search(line):
                continue
            hit = next((i for i, (f, code, _, _) in enumerate(WORLD_ALLOWED) if f == path.name and code in line), None)
            if hit is None:
                errors.append(f"{where}:{n}: `{line.strip()[:90]}` compares the world size with a number. "
                              "Add the feature to ds41_tp_policy.hpp and use its field")
            else:
                used[hit] += 1
    errors += [f"WORLD_ALLOWED {f}: `{code}` matches {got} lines, expected {want}"
               for (f, code, want, _), got in zip(WORLD_ALLOWED, used) if got != want]
    return errors


def statement(text, name):
    """The initializer of `const <type> name = ...;`."""
    m = re.search(r"\b(?:bool|auto)\s+" + name + r"\s*=([^;]*);", text)
    return m.group(1) if m else ""


def body_start(text, name):
    """The first statement of the function `name`."""
    m = re.search(r"^inline \w+ " + name + r"\(.*?^\) \{\s*([^;]*;)", text, re.S | re.M)
    return m.group(1) if m else ""


ROUTING = {
    "lpt_shape_ok": "moe_w2::lpt_pass(",
    "use_p13c_decode_moe_pre": "moe_w2::p13c_pass(",
    "use_p13c_decode_moe": "moe_w2::p13c_pass(",
    "lpt_width_ok": "moe_w2::lpt_width(I_rank)",
    "extend_lpt": "lpt_width_ok",
    "two_wave_ready": "moe_w2::wormhole_width(I_rank)",
    "one_wave_rows64": "moe_w2::one_wave_only(I_rank)",
    "use_wormhole_w2": "moe_w2::wormhole_width(I_rank)",
    "c1_short": "lpt_width_ok",
    "w2_path": "moe_w2::w2_path(use_lpt_pair, use_wormhole_w2)",
}
# header -> (width rule, launchers)
LAUNCHERS = {
    "include/ds41_decode_moe_lpt.cuh":
        ("lpt_width", ("launch_decode_w1w3_lpt", "launch_decode_w2_lpt_lockfree", "launch_decode_moe_lpt_ordered")),
    "include/ds41_wormhole_roce.cuh": ("wormhole_width", ("launch_decode_w2_wormhole_p15o",)),
}
PINGPONG = "src/runtime/28_prefill_pingpong.cuh"


def check_moe_width_rules(moe, headers):
    """Width 768 has no wormhole kernel and only some of the LPT ones. A merge that drops one of these terms would go
    unnoticed."""
    errors = [f"src/runtime/26_moe.cuh: `{name}` no longer uses `{term}`"
              for name, term in ROUTING.items() if term not in statement(moe, name)]
    if "if (!ds41::moe_w2::has_w2_kernel(w2_path, I_rank))" not in moe:
        errors.append("src/runtime/26_moe.cuh: the chosen W2 path is not checked with has_w2_kernel()")
    for header, (rule, names) in LAUNCHERS.items():
        for name in names:
            if f"if (!ds41::moe_w2::{rule}(" not in body_start(headers[header], name):
                errors.append(f"{header}: {name}() does not start with the {rule}() check")
            calls = len(re.findall(r"wormhole::" + name + r"<|decode_moe_lpt::" + name + r"\(", moe))
            checked = len(re.findall(r"(?:launched\(|if \(!)ds41::\w+::" + name + r"\b", moe))
            if calls != checked:
                errors.append(f"src/runtime/26_moe.cuh: {calls - checked} call(s) of {name}() ignore its result")
    return errors


def check_p13c_results(sources):
    """W2 after a W1/W3 that was not launched would combine stale activations."""
    errors = []
    for path, text in sources.items():
        calls = len(re.findall(r"decode_moe_opt::launch_decode_w1w3_p13c\(", text))
        checked = len(re.findall(r"(?:launched|check_cuda)\(ds41::decode_moe_opt::launch_decode_w1w3_p13c\(", text))
        if not calls or calls != checked:
            errors.append(f"{path}: {calls - checked} of {calls} call(s) of launch_decode_w1w3_p13c() ignore the result")
    return errors


WEIGHTS = "src/runtime/20_weights.cuh"
Z2B = "include/ds41_z2b_runtime_bridge.cuh"
MESH = "src/engine/06_cluster_mesh.cuh"
ATTN = "src/runtime/25_attention.cuh"
DECODE = "src/runtime/29_decode_forward.cuh"
MOE = "src/runtime/26_moe.cuh"
INIT = "src/runtime/22_init_lifecycle.cuh"
PAIRED = "src/runtime/28b_prefill_paired_32k.cuh"
CQSP = "src/runtime/23_cqsp_comm.cuh"
# (file, code, how often). DSpark must take its shared-expert layout from its own weights. Sharded reads, the
# Direct-MR senders and the threshold exchange of the 4-bit head run at three ranks: a gate that goes back to
# four ranks would only make them slower, and no other test would notice.
WIRING = (
    (WEIGHTS, "lw.shared_replicated = ds41::tp::shared_is_replicated(lw.shared_w1.rows, world_size_);", 1),
    (WEIGHTS, "dw.shared_replicated = ds41::tp::shared_is_replicated(dw.shared_w1.rows, world_size_);", 1),
    (WEIGHTS, "shared_replicated =", 2),
    (WEIGHTS, "ds41::tp::check_layer_shards(layer_shard_dims(lw), rank_, world_size_);", 1),
    (WEIGHTS, "ds41::tp::check_layer_shards(layer_shard_dims(dw), rank_, world_size_);", 1),
    (WEIGHTS, "if (!why) why = ds41::tp::check_same_shared_layout(", 2),
    (Z2B, "shard.has_wo_b(lw.wo_b.cols)", 2),
    (Z2B, "const auto shard  = ds41::tp::attn_shard(R, W);", 2),
    (Z2B, "max_attn_shard", 0),
    (ATTN, "tp_policy_.direct_mr &&", 3),  # QKV, its prefetch and wo_b
    (MOE, "tp_policy_.direct_mr &&", 1),
    (INIT, "tp_policy_.sharded_reads() && comm_.allgather_bf16", 1),
    (MESH, "world_size_ == 4 || (tp_policy_.gpu_ring && ring_direct_active() && ring_decode_ag_enabled_)", 1),
    # DS41_TP3_VISION_ROCE: three ranks read their own switch, and rank 0 releases its slots itself.
    (MESH, "tp_policy_.vision_roce_bcast", 2),
    (MESH, "vision_roce_bcast_requested_ = ds41::vision_roce::env_vision_roce_mesh(world_size_);", 1),
    (MESH, "env_vision_roce_bcast()", 0),
    (MESH, "if (!ds41::comm::ring_world_supported(world_size_)) return false;", 1),
    (MESH, "ds41::comm::ds41_ring_root_release_kernel<decltype(w)::value><<<1, 1, 0, stream>>>(d_ctrl, d_ds);", 1),
    ("src/engine/14_c_api.cuh", "ds41::fold_tp3_vision_roce_startup_agreement(", 1),
    ("src/engine/14_c_api.cuh", "tp3_vision_roce_applies(static_cast<int>(cfg->world_size)) &&", 1),
    ("src/engine/14_c_api.cuh", "env_vision_roce_bcast()", 0),
    ("src/runtime/29_decode_forward.cuh", "env_vision_roce_bcast()", 0),
    # DS41_TP3_MOE_2WAVE_AR: the hook exists at three ranks on direct cables only, the pass needs the switch.
    (MESH, "if (ds41::tp3_moe_2wave::enabled(world_size_) && !ring_mesh_.shared_port()) {", 1),
    (MOE, "tp3_moe_2wave_ &&", 1),
    (INIT, "init_tp3_moe_2wave(err_out)", 1),
    # Code for four ranks only. A gate with the field of a feature that three ranks have would start it there.
    (ATTN, "tp_policy_.wormhole &&", 1),
    (MOE, "tp_policy_.wormhole &&", 2),
    (INIT, "c1_rdma_stripe_env() && tp_policy_.wormhole", 1),
    (MESH, "tp_policy_.wormhole &&", 2),
    (MESH, "tp_policy_.joint_w2 &&", 2),
    (ATTN, "tp_policy_.even_sp_a2a &&", 2),
    (PINGPONG, "tp_policy_.even_sp_a2a &&", 3),
    (PAIRED, "tp_policy_.even_sp_a2a &&", 1),
    (ATTN, "tp_policy_.prefill_indexer &&", 2),
    # Rank 2 has 16 heads like a rank of four. Without the policy it alone would plan the gather.
    (CQSP, "} else if (tp_policy_.cqsp64_gather && cqsp64_shard_eligible(lw)) {", 1),
    # Gathers behind a CED offset need more padding with three ranks.
    (INIT, "const int max_M = static_cast<int>(ds41::tp::sp_alloc_rows(cfg_.max_batch_tokens, W));", 1),
    (ATTN, "sp_cyclic4 && ced_cyclic4_on() &&", 1),
    # DS41_TP3_CYCLIC3_CED: only chunks whose block tail runs the same attention kernels, entered at an index source.
    ("src/runtime/29_decode_forward.cuh", "(ced_force_prefill && !kv_pool_.has_active_fork() &&", 1),
    ("src/runtime/29_decode_forward.cuh", "cyclic3_chunk_ok(M, static_cast<int>(prompt_total_len) - positions[M - 1] - 1, sp_min_m)", 1),
    ("src/runtime/29_decode_forward.cuh", "(cyclic_entry_layer(L) &&", 1),
    # Its W2 kernel needs 64 KB of dynamic shared memory, or every launch fails.
    (INIT, "if (ced_cyclic4_on()) setup_all(P24aCyclic3Tx{});", 1),
    ("src/runtime/26_moe.cuh", "if (sp_cyclic4) return run(P24aCyclic3Tx{}, std::false_type{});", 1),
    ("src/engine/12_step_tp4.cuh", "c1_bayes_tree_active && policy_ranks.c1_t1 &&", 1),
    # The mHC sums follow the QKV columns of their sender, not the slot, which is longer on ranks 1 and 2.
    (ATTN, "mhc_shard_payload_byte_off(M, qr_local + kv_local)", 1),
    (ATTN, "if (tp3_mhc_balance_ && mhc_shard_req_.taken && !mhc_shard_req_.task->join_if_forked(stream_))", 1),
    # DS41_TP3_ROUTER_RANK2: one more exchange per MoE layer. The test for it holds only what all ranks share, a rank
    # that cannot follow stops, and the ranks compare the switch at startup.
    (MOE, "rr::router_pass(tp3_router_rank2_rows_, M, sp_active, force_prefill_kernels, vl_bias_active) &&", 1),
    (MOE, "if (use_rank2_router && !binv_cosched_sh_router_ok) {", 1),
    (MOE, "comm_.allgather_decode_bytes(", 1),
    (MOE, "const bool use_binv_cosched_sh_router = binv_cosched_sh_router_ok && !use_rank2_router && !doorbell_first;", 1),
    (MOE, "offload_doorbell_first_ && nvme_offload_active_ && binv_cosched_sh_router_ok && !use_rank2_router &&", 1),
    (ATTN, "rr::router_pass(tp3_router_rank2_rows_, M_q, sp_active, force_prefill_kernels, vis_chunk_active_)", 1),
    ("src/engine/14_c_api.cuh", "eng->tp4_runtime.tp3_router_rank2_startup_tag(); rr_tag != 0ULL", 1),
    (DECODE, "const bool exchange = use_ring_argmax && static_cast<bool>(comm_.allgather_decode_bytes);", 1),
    (DECODE, "p.ranks      = weights_->world_size();", 1),
    (MESH, "ds41::comm::ring3_parse_switched(std::getenv(ds41::comm::kTp3SwitchedEnv), tp3_switched, verbs_err)", 1),
    (MESH, "ds41::comm::ring3_parse_verbs(verbs_csv, tp3_switched, ring3_cabling, verbs_err)", 1),
    (MESH, "ds41::comm::ring3_cable(ring3_cabling, rank, peer_r)", 1),
    (MESH, ": tp3_switched       ? CtrlTransport::Tp3Switched : CtrlTransport::Roce;", 1),
    (MESH, "expected_magic = ctrl_handshake_magic(transport);", 1),
    (MESH, "same_settings(", 2),  # the greeting of a worker, and the answer of rank 0
)


def check_wiring(read):
    return [f"{path}: expected {want} x `{code}`, found {got}"
            for path, code, want in WIRING if (got := read(path).count(code)) != want]


def self_test():
    """The scan must see the forms it is for, and nothing else."""
    for code, want in (
        ("int off = weights_->rank() * tp_heads;", ["tp_heads"]),
        ("p + static_cast<size_t>(rank_) * static_cast<size_t>(rows)", ["rows"]),
        ("p + static_cast<size_t>(R * q_rows) * cols", ["q_rows"]),
        ("int off = heads_local\n    * cfg.rank;", ["heads_local"]),
        ("int off = rank *\n    (n_local + 1);", ["n_local"]),
        ("cap * (kNumHeads / weights_->world_size()) * kHeadDim", ["kNumHeads/"]),
        ("int v = kVocabSize / W;", ["kVocabSize/"]),
        ("int h = kNumHeads / 4;", ["kNumHeads/"]),
        ("// rank * n_local\n/* R * n_local */ log(\"rank * n_local\");", []),
        ("int off = ds41::tp::attn_shard(rank, W).q_first;", []),
        ("int peer = rank_ ^ 1; float f = 0.5f * x; int n = kNumHeads / 8;", []),
    ):
        got = [x for _, x in scan(code)]
        assert got == want, (code, got, want)
    for code, want in (
        ("if (weights_->world_size() == 4) {", True), ("(W == kWorldSize) &&", True), ("cfg->world_size == 4u", True),
        ("world_size_ != static_cast<int>(ds41::comm::kGpuDirectRingWorldSize)", True), ("rt.weights_->world_size() != 4", True),
        ("engine->cfg.world_size == 4 &&", True), ("if (world_size == 2)", True), ("W == 1", True),
        ("if (W > 1)", False), ("world_size_ <= 1", False),
        ("TOTAL_W == 4", False),
    ):
        assert bool(WORLD_LITERAL.search(code)) == want, code


def main():
    self_test()
    moe = strip_comments((ROOT / "src/runtime/26_moe.cuh").read_text(encoding="utf-8"))
    headers = {h: strip_comments((ROOT / h).read_text(encoding="utf-8")) for h in LAUNCHERS}
    errors = check_offsets() + check_moe_width_rules(moe, headers)
    errors += check_p13c_results({
        "src/runtime/26_moe.cuh": moe,
        PINGPONG: strip_comments((ROOT / PINGPONG).read_text(encoding="utf-8"))})
    errors += check_world_literals()
    errors += check_wiring(lambda path: strip_comments((ROOT / path).read_text(encoding="utf-8")))
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    if errors:
        return 1
    print(f"[ALL PASS] test_tp3_offsets_host ({len(ALLOWED)} allowed forms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
