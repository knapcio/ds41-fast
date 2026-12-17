#!/bin/sh
# Build-isolation check for the DS41_PREFIX_RESUME negative control (dry runs only, no compiler):
#   - production (unset / 0): no -DDS41_PREFIX_RESUME_VALIDATION, objects in build/
#   - validation (literal 1): the define, objects and library in build/prefix-resume-validation/
#   - anything else: make refuses
set -eu
cd "$(dirname "$0")/.."
unset MAKEFLAGS MFLAGS MAKELEVEL || true
dry() { make -s -n -B lib-cuda NVCC=nvcc "$@" 2>&1; }
fail() { echo "FAIL test_prefix_resume_build: $*" >&2; exit 1; }

out=$(dry) || fail "default dry run failed"
echo "$out" | grep -q -- "-DDS41_PREFIX_RESUME_VALIDATION" && fail "default build defines validation"
echo "$out" | grep -q -- "-o build/ds41_engine.o" || fail "default objects not in build/"
echo "$out" | grep -q "prefix-resume-validation" && fail "default build touches validation dir"

out=$(dry PREFIX_RESUME_VALIDATION=0) || fail "=0 dry run failed"
echo "$out" | grep -q -- "-DDS41_PREFIX_RESUME_VALIDATION" && fail "=0 defines validation"
echo "$out" | grep -q -- "-o build/ds41_engine.o" || fail "=0 objects not in build/"

out=$(dry PREFIX_RESUME_VALIDATION=1) || fail "=1 dry run failed"
echo "$out" | grep -q -- "-DDS41_PREFIX_RESUME_VALIDATION=1" || fail "=1 lacks the define"
echo "$out" | grep -q -- "-o build/prefix-resume-validation/ds41_engine.o" || fail "=1 objects not isolated"
echo "$out" | grep -q -- "-o build/prefix-resume-validation/libds41_fast.so" || fail "=1 library not isolated"
echo "$out" | grep -q -- "-o build/ds41_engine.o" && fail "=1 writes production objects"

for bad in yes 2 true; do
  if dry PREFIX_RESUME_VALIDATION=$bad >/dev/null; then fail "PREFIX_RESUME_VALIDATION=$bad accepted"; fi
done
echo "PASS: test_prefix_resume_build (production/validation object isolation, literal 1 only)"
