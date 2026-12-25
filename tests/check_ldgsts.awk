# cuobjdump -sass <binary> | awk -f tests/check_ldgsts.awk
# cuobjdump -sass <standalone_test> | awk -v allow_zero=1 -f tests/check_ldgsts.awk
#
# Fails if any global access uses an odd uniform register as descriptor (desc[UR1], desc[UR3], ...): a
# descriptor is a register pair, and CUDA 13.0 can emit such an illegal instruction for a hinted
# cp.async. Also fails if a kernel of DS41_DECODE_EVICT_FIRST or DS41_TP2_PREFILL_W2_HINTS uses the stack, or builds
# no evict_first policy (0x120 in the upper half of the descriptor), so that the hint got lost.
function finish() {
    if (!hinted) return
    kernels++
    if (stack) { print "FAIL stack use in " name; bad++ }
    if (!policy) { print "FAIL no evict_first policy in " name; bad++ }
}
/Function :/ {
    finish()
    name = $NF
    functions++
    stack = policy = 0
    hinted = name ~ /DenseLoadE3/ || name ~ /k64_opt_kernelILb0ELi2ELb0ELb1E/ ||
             name ~ /w2_p24a_kernelI.*Li1152ELb1EE/
    next
}
/desc\[UR[0-9]*\]/ {
    accesses++
    if ($0 ~ /desc\[UR[0-9]*[13579]\]/) { print "FAIL odd descriptor in " name ": " $0; bad++ }
}
/[ \t](STL|LDL)[. ]/ { stack = 1 }
/UMOV UR[0-9]+, 0x120 / { policy = 1 }
END {
    finish()
    printf "%d functions, %d global accesses, %d hinted kernels, %d problems\n", functions, accesses, kernels, bad
    if (bad || !accesses || (!kernels && !allow_zero)) exit 1
    if (!kernels && allow_zero) {
        print "PASS SASS: no odd descriptor across all functions (0 hinted decode_evict_first kernels; allow_zero=1)"
    } else {
        print "PASS SASS: no odd descriptor, no stack use and the evict_first policy in every hinted kernel"
    }
}
