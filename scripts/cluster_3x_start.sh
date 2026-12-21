#!/usr/bin/env bash
# cluster_3x_start.sh — start ds41-fast on the EXPERIMENTAL switchless 3-node ring (world_size 3).
#
# Same options, checks and --config format as cluster_4x_start.sh, with three hosts and peers and four
# RDMA devices per node. Sets DS41_ENABLE_TP3=1 on every rank. See docs/switchless-ring.md.
#
#   bash scripts/cluster_3x_start.sh --config cluster3.conf --dry-run
#   bash scripts/cluster_3x_start.sh --config cluster3.conf

set -euo pipefail
exec bash "$(cd "$(dirname "$0")" && pwd -P)/cluster_4x_start.sh" --world-size 3 "$@"
