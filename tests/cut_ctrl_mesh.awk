# Cuts the control-channel code out of src/engine/06_cluster_mesh.cuh, which needs CUDA as a whole, so that
# tests/test_prefill_ctrl_host.cpp runs the code that ships and not a copy.
#   -v part=methods   members of ClusterMesh: channel state, send, CMD_FORWARD encoder, validation, worker poll loop
#   -v part=forward   the CMD_FORWARD branch of parse_ctrl_cmd_body()
# Fails if a piece is missing, for example after a rename.
part == "methods" && /^    bool rdma_ctrl_links_ready\(\) const/   { on = 1; ++cuts }
part == "methods" && /^    \/\/ Largest command that fits one RDMA/ { on = 0 }
part == "methods" && /^    void log_ctrl_send_failure\(/          { on = 1; ++cuts }
part == "methods" && /^    int num_workers\(\)/                    { on = 0 }
part == "methods" && /^    bool broadcast_ctrl_packet\(/           { on = 1; ++cuts }
part == "methods" && /^    \/\/ Pass 27D: Control-Plane Coalescing/ { on = 0 }
part == "methods" && /^    bool broadcast_forward\(/               { on = 1; ++cuts }
part == "methods" && /^    bool broadcast_draft_dspark\(/          { on = 0 }
part == "methods" && /^    static bool valid_ctrl_slot_id\(/       { on = 1; ++cuts }
part == "methods" && /^    \/\/ Shared command deserializer/       { on = 0 }
part == "methods" && /^    WorkerPollStatus worker_poll_cmd\(/     { on = 1; ++cuts }
part == "methods" && /^    bool shutdown_and_close\(/              { on = 0 }
part == "forward" && /^        if \(hdr\.op == CMD_FORWARD\) \{/    { on = 1; ++cuts }
part == "forward" && /^        if \(hdr\.op == CMD_BLOCK_VERIFY\) \{/ { on = 0 }
on { print }
END { if (on || cuts != (part == "methods" ? 6 : 1)) { print "cut_ctrl_mesh.awk: piece missing" > "/dev/stderr"; exit 1 } }
