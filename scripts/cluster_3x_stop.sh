#!/usr/bin/env bash
# cluster_3x_stop.sh — stop a cluster started with cluster_3x_start.sh. Same options as cluster_4x_stop.sh.

set -euo pipefail
exec bash "$(cd "$(dirname "$0")" && pwd -P)/cluster_4x_stop.sh" --world-size 3 "$@"
