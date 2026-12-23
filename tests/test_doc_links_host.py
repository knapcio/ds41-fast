"""Every relative link in the Markdown pages must point to an existing file and, with #anchor, to a
heading or <a id> in it. External links are not opened.

Usage: python3 -B tests/test_doc_links_host.py [ROOT]
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
HTML_LINK = re.compile(r"<(?:a|img)\b[^>]*?\b(?:href|src)=\"([^\"]+)\"")
FENCE = re.compile(r"^\s*(```+|~~~+)")
# Must keep working even if no page here uses them: issues, posts and older releases link to them.
KEEP = [
    "docs/running.md#2-pin-the-checkpoint-and-pack-all-four-ranks",
    "docs/running.md#fast-profile-the-readme-numbers",
    "docs/running.md#upgrading-from-v060-or-v07x",
    "docs/switchless-ring.md#cable-and-address-plan",
    "docs/switchless-ring.md#three-nodes-experimental",
]


def prose(text):
    """Lines outside fenced code blocks, with their numbers."""
    fence = None
    for number, line in enumerate(text.splitlines(), 1):
        m = FENCE.match(line)
        if fence:
            if m and m[1].startswith(fence):
                fence = None
        elif m:
            fence = m[1]
        else:
            yield number, line


def slug(heading):
    """The anchor GitHub gives a heading."""
    heading = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    heading = re.sub(r"<[^>]+>", "", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", heading).replace(" ", "-")


def anchors(text):
    found, seen = set(), {}
    for _, line in prose(text):
        found.update(re.findall(r"<a\s+(?:id|name)=\"([^\"]+)\"", line))
        m = re.match(r"#{1,6}\s+(.*?)\s*#*$", line)
        if m:
            s = slug(m[1])
            n = seen.get(s, 0)
            seen[s] = n + 1
            found.add(f"{s}-{n}" if n else s)
    return found


def check(root):
    pages = sorted(root.glob("*.md")) + sorted((root / "docs").glob("**/*.md")) + sorted((root / "tools").glob("*.md"))
    cache, errors, count = {}, [], 0

    def problem(source, link):
        name, _, anchor = link.partition("#")
        path = (source.parent / unquote(name)).resolve() if name else source.resolve()
        if root not in (path, *path.parents):
            return "points outside the repository"
        if not path.exists():
            return "no such file"
        if anchor and path.suffix == ".md":
            if path not in cache:
                cache[path] = anchors(path.read_text(encoding="utf-8"))
            if unquote(anchor) not in cache[path]:
                return "no such heading"
        return None

    for page in pages:
        for number, line in prose(page.read_text(encoding="utf-8")):
            line = re.sub(r"(`+)(?!`).*?(?<!`)\1(?!`)", lambda m: "x" * len(m[0]), line)
            for link in LINK.findall(line) + HTML_LINK.findall(line):
                if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:|//", link):
                    continue
                count += 1
                why = problem(page, link)
                if why:
                    errors.append(f"{page.relative_to(root)}:{number}: {link}: {why}")
    for link in KEEP:
        count += 1
        why = problem(root / "KEEP", link)
        if why:
            errors.append(f"{link}: {why}, but links from outside need it")
    return len(pages), count, errors


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent).resolve()
    pages, count, errors = check(root)
    for e in errors:
        print(f"FAIL {e}")
    if not count or errors:
        print(f"[FAIL] test_doc_links_host: {len(errors)} broken of {count} links on {pages} pages")
        return 1
    print(f"[ALL PASS] test_doc_links_host: {count} links on {pages} pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
