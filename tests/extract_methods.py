#!/usr/bin/env python3
"""Copy methods out of an engine source file, so that a host test can compile the code that ships.

ClusterMesh needs CUDA and verbs as a whole, but single methods do not. Usage:
    extract_methods.py SOURCE OUTPUT 'signature start' ['signature start' ...]
Each signature start must match exactly one place in SOURCE. The copy ends at the closing brace of the body.
"""
import re
import sys

TOKEN = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|[{}]', re.S)


def method(text: str, start: str) -> str:
    if text.count(start) != 1:
        raise SystemExit(f"{start!r} matches {text.count(start)} places, want 1")
    begin = text.index(start)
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
    source, output, *starts = sys.argv[1:]
    with open(source, encoding="utf-8") as f:
        text = f.read()
    parts = [method(text, s) for s in starts]
    with open(output, "w", encoding="utf-8") as f:
        f.write(f"// Generated from {source} by tests/extract_methods.py\n\n" + "\n\n".join(parts) + "\n")


if __name__ == "__main__":
    main()
