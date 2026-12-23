#!/usr/bin/env python3
"""Copy methods out of an engine source file, so that a host test can compile the code that ships.

ClusterMesh needs CUDA and verbs as a whole, but single methods do not. Usage:
    extract_methods.py [--launches] SOURCE OUTPUT 'signature start' ['signature start' ...]
Each signature start must match exactly one place in SOURCE. The copy ends at the closing brace of the body and
starts at the `template <...>` line right above the signature, if there is one.
--launches turns `kernel<<<grid, block, shmem, stream>>>(args)` into `launch(grid, block, shmem, stream), kernel(args)`.
"""
import re
import sys

TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[{}]', re.S)


LAUNCH = re.compile(r"([\w:]+(?:<[\w:()]+>)?)<<<([^;{}]*?)>>>\(")


def method(text: str, start: str) -> str:
    if text.count(start) != 1:
        raise SystemExit(f"{start!r} matches {text.count(start)} places, want 1")
    begin = text.index(start)
    head = re.search(r"^[ \t]*template <[^\n]*>\n[ \t]*\Z", text[:begin], re.M)
    if head:
        begin = head.start()
    depth = 0
    for token in TOKEN.finditer(text, begin):
        if token.group() == "{":
            depth += 1
        elif token.group() == "}":
            depth -= 1
            if depth == 0:
                return text[begin:token.end()]
    raise SystemExit(f"{start!r} has no end")


def main() -> None:
    args = sys.argv[1:]
    launches = args[0] == "--launches"
    source, output, *starts = args[launches:]
    with open(source, encoding="utf-8") as f:
        text = f.read()
    parts = [method(text, s) for s in starts]
    if launches:
        parts = [LAUNCH.sub(r"launch(\2), \1(", p) for p in parts]
        if any("<<<" in p or ">>>" in p for p in parts):
            raise SystemExit("a kernel launch was not converted")
    with open(output, "w", encoding="utf-8") as f:
        f.write(f"// Generated from {source} by tests/extract_methods.py\n\n" + "\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
