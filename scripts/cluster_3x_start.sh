#!/usr/bin/env bash
# cluster_start.sh for 3 nodes, kept for existing setups. Takes the same options.
exec bash "$(dirname "$(readlink -f "$0")")/cluster_start.sh" --world-size 3 "$@"
