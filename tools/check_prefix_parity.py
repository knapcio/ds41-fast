#!/usr/bin/env python3
"""Compare reused prefixes with cold prefills on a running server.

For each case the tool sends a long prompt, then the same prompt with another ending (the "edited
tail"), and then that second prompt again under a fresh cache_salt, which shares nothing and is
prefilled cold. The two answers to the edited prompt must be equal, the first one must have reused
cached tokens and the second one none. The last cases are short follow-up turns of a chat instead of
edited tails (DS41_PREFIX_MICRO_CONT). Requests run one at a time at temperature 0.

Equal answers are weak evidence, because greedy text hides small differences. Start the server with
DS41_PREFIX_DIGEST=1 on all ranks for the strong check: every rank then logs hashes of the slot state
at each prompt end. Collect the logs and run the tool again with --compare-logs: the resumed and the
cold run of a prompt must have the same hashes on every rank.

    python3 tools/check_prefix_parity.py --url http://127.0.0.1:8199
    python3 tools/check_prefix_parity.py --compare-logs rank0.log rank1.log rank2.log

Run it on a fresh start without other traffic, since the logs are matched by prompt length.
Standard library only. Exit code 0: all equal, 1: a difference or a missing comparison.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import uuid
from typing import Dict, List, Tuple

from bench_full_suite import OpenAIClient, RequestResult

WORDS = ("amber basin cedar delta ember fjord grove harbor island jasper kernel lagoon meadow nectar "
         "orchard pebble quartz ridge summit timber umber valley willow zephyr").split()

# (words of shared text, words of the old ending, words of the new ending)
CASES = ((9000, 30, 40), (9000, 500, 25), (24000, 45, 420), (24000, 900, 60), (24000, 60, 700))
# (words of the first message, words of the second one): the second prompt extends the first one
TURNS = ((9000, 20), (24000, 300))

DIGEST = re.compile(r"prefix_digest rank=(\d+) seq=(\d+) ok=(\d) last,taps,dspark=(\S+) (dwin=\S+) "
                    r"carry_pos=(\S+) rings=(\S+) comp=(\S+) idx=(\S*)")
RESUME = re.compile(r"prefix_resume req=\d+ .*?level=(\d+) P=(\d+) lcp=\d+ keep=(\d+) .*?rows=(\d+)")


def words(rng: random.Random, n: int) -> str:
    return " ".join(f"{rng.choice(WORDS)}{rng.randrange(100)}" if i % 5 == 0 else rng.choice(WORDS) for i in range(n))


def prompts(case: int) -> Tuple[str, str]:
    shared, old, new = CASES[case]
    rng = random.Random(1000 + case)
    head = f"Field notes, volume {case}.\n" + words(rng, shared)
    ask = "\nList the last ten words of these notes, then describe the notes in three sentences."
    return head + "\nOld part: " + words(rng, old) + ask, head + "\nNew part: " + words(rng, new) + ask


def run(args: argparse.Namespace) -> int:
    client = OpenAIClient(args.url)
    model = args.model or client.detect_model()
    tag = uuid.uuid4().hex[:12]
    bad = 0

    def send(messages: List[Dict[str, str]], salt: str) -> RequestResult:
        # Without thinking, the next turn repeats the end of this prompt token by token.
        return client.chat_completion_stream(model, "", args.max_tokens, temperature=0.0, seed=1, extra_fields={
            "messages": messages, "cache_salt": f"{tag}-{salt}", "chat_template_kwargs": {"thinking": False}})

    def user(text: str) -> Dict[str, str]:
        return {"role": "user", "content": text}

    total = len(CASES) + len(TURNS)
    print(f"{'case':>4} {'kind':>6} {'prompt':>7} {'cached':>7} {'TTFT cold':>10} {'TTFT reused':>12}  result")
    for i in range(total):
        if i < len(CASES):
            old, new = prompts(i)
            kind, first = "edit", send([user(old)], f"{i}-a")
            second = [user(new)]
        else:
            size, more = TURNS[i - len(CASES)]
            rng = random.Random(1000 + i)
            old = f"Field notes, volume {i}.\n" + words(rng, size) + "\nDescribe these notes in three sentences."
            kind, first = "turn", send([user(old)], f"{i}-a")
            second = [user(old), {"role": "assistant", "content": first.content},
                      user("More notes: " + words(rng, more) + "\nWhat changed?")]
        reused, cold = send(second, f"{i}-a"), send(second, f"{i}-b")
        errors = [r.error for r in (first, reused, cold) if not r.ok]
        if errors:
            result = f"FAIL: {errors[0]}"
        elif cold.cached_tokens != 0:
            result = f"FAIL: the cold run reused {cold.cached_tokens} tokens"
        elif reused.cached_tokens == 0:
            result = "FAIL: nothing was reused, so nothing was compared"
        elif reused.canonical_digest() != cold.canonical_digest():
            result = "FAIL: the answers differ"
        else:
            result = "equal"
        bad += result != "equal"
        print(f"{i:>4} {kind:>6} {cold.prompt_tokens:>7} {reused.cached_tokens:>7} {cold.ttft_s:>9.3f}s {reused.ttft_s:>11.3f}s  {result}",
              flush=True)
    print(f"{total - bad} of {total} cases equal")
    return 1 if bad else 0


def compare_logs(paths: List[str]) -> int:
    seen: Dict[Tuple[int, int], List[Tuple[str, ...]]] = {}
    levels: Dict[int, Tuple[int, int, int]] = {}
    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                m = DIGEST.search(line)
                if m:
                    seen.setdefault((int(m[1]), int(m[2])), []).append(m.groups()[2:])
                m = RESUME.search(line)
                if m:
                    levels[int(m[2])] = (int(m[1]), int(m[3]), int(m[4]))
    compared, bad = 0, 0
    for (rank, seq), rows in sorted(seen.items()):
        if len(rows) < 2:
            continue
        compared += 1
        parts = []
        for name, values in (("read", [r[0] for r in rows]), ("last", [r[1].split(",")[0] for r in rows]),
                             ("carry", [r[3] for r in rows]), ("rings", [r[4] for r in rows]),
                             ("comp", [r[5] for r in rows]), ("idx", [r[6] for r in rows])):
            if len(set(values)) > 1 or (name == "read" and values[0] != "1"):
                where = ""
                if name == "rings":
                    split = [v.split(",") for v in values]
                    where = " at layer %d" % next((k for k, c in enumerate(zip(*split)) if len(set(c)) > 1), -1)
                parts.append(name + where)
        # The drafter's state changes how many drafts are accepted, never which tokens come out.
        drafts = len({(r[1].split(",", 1)[1], r[2]) for r in rows}) > 1
        level = levels.get(seq)
        how = f"level {level[0]}, kept {level[1]}, ran {level[2]} rows" if level else "no resume logged"
        bad += bool(parts)
        print(f"rank {rank} prompt {seq:>6} ({how}): " + ("DIFFERENT: " + ", ".join(parts) if parts else "equal")
              + (", drafter state differs" if drafts else ""))
    ranks = {rank for rank, _ in seen}
    print(f"{compared - bad} of {compared} prompts equal, ranks {sorted(ranks)}")
    if compared == 0:
        print("Nothing to compare. Was the server started with DS41_PREFIX_DIGEST=1 on all ranks?")
    elif not any(v[0] == 3 for v in levels.values()):
        print("No layer-20 resume (level=3) in these logs. DS41_L20_CKPT=1 was off or did not apply.")
    return 1 if bad or compared == 0 else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=os.environ.get("DS41_URL", "http://127.0.0.1:8199"))
    ap.add_argument("--model", default="")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--compare-logs", nargs="+", metavar="LOG", help="compare prefix_digest lines instead of sending requests")
    args = ap.parse_args()
    return compare_logs(args.compare_logs) if args.compare_logs else run(args)


if __name__ == "__main__":
    sys.exit(main())
