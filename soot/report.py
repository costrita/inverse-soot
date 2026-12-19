"""Compile docs/report.typ into docs/report.pdf (python -m soot.report).

Uses the Typst compiler bundled in the `typst` PyPI package (a pinned dev dependency), so no
system install is needed. The report reads its numbers from results/metrics.json and
export/costs.json, and its figures from graphs/*.svg, so run `make evaluate export plots` first.
"""

import typst

from . import config as C


def main():
    src, out = C.ROOT / "docs" / "report.typ", C.ROOT / "docs" / "report.pdf"
    typst.compile(str(src), output=str(out), root=str(C.ROOT))
    print(f"wrote {out.relative_to(C.ROOT)} ({out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
