"""Language-neutral SVG export of the figures (make plots-svg).

One SVG per figure that serves every language: the text stays real `<text>` (svg.fonttype = none),
set in Inter, and every text that holds words carries a stable key in `data-i18n`, so a site can
swap in a translation at build time. Number-only texts (tick labels, cell values) carry
`data-num="<format>"` instead, so a site can localise the decimal separator. The colours are the
site's negative of the PNG (grey g on white becomes 0.039 + 0.961 (1 - g) on near-black, as
`magick -negate +level 3.9%,100%`), dense layers are rasterised inside the SVG, and the result is
minified with svgo. Captions marked with gid="caption" are left out: the site prints captions as HTML.

graphs/svg/texts.json lists, per figure, every key with its English text, the number formats, the
file sizes and the site image the SVG replaces.

Text conventions in texts.json:
  - "\\n" in a text is a line break: the SVG has one <text> per line, all with the same data-i18n
    and data-line="0", "1", ... A translation must keep the same number of lines.
  - "^{...}" and "_{...}" mark superscript and subscript; the SVG renders them as <tspan>s.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib import font_manager
from matplotlib.collections import Collection, LineCollection, PathCollection, PolyCollection, QuadMesh
from matplotlib.lines import Line2D
from matplotlib.text import Text
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
# Inter 4.1 Regular (SIL OFL, fonts/OFL.txt), subset with pyftsubset to Latin, Greek, Cyrillic, punctuation,
# scripts and math symbols: matplotlib measures the text with it; the page that shows the SVG serves Inter.
FONT = ROOT / "fonts" / "Inter-Regular-subset.ttf"  # metrics for the layout only; the site serves Inter
SVGO = "svgo@4.0.0"
RASTER_DPI = 200  # dense layers, at most; a figure's raster is also capped at MAX_RASTER_PX across
# The site shows every figure at most 832 CSS px wide (its text column): twice that covers 2x screens.
MAX_RASTER_PX = 1664
# Dense layers are greyscale points and fills: their grey and alpha are rounded to this many levels
# before the lossless WebP, which keeps edges crisp and roughly halves the bytes (8 bits would be 256).
GREY_LEVELS = 16
DENSE = 400  # an artist with more vertices / points / cells than this is rasterised
FONT_STACK = "var(--font-sans,'Inter Variable',Inter,system-ui,sans-serif)"

SVG_NS = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK)
Q = lambda tag: f"{{{SVG_NS}}}{tag}"  # noqa: E731

# ---- mathtext to plain text ---------------------------------------------------------------------

_SUP = dict(zip("0123456789-−+=()n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁻⁺⁼⁽⁾ⁿ"))
_SUB = dict(zip("0123456789-−+=()", "₀₁₂₃₄₅₆₇₈₉₋₋₊₌₍₎"))
_TEX = {r"\propto": " ∝ ", r"\lambda": "λ", r"\times": "×", r"\cdot": "·", r"\pm": "±", r"\sigma": "σ",
        r"\theta": "θ", r"\Delta": "Δ", r"\mu": "µ", r"\approx": " ≈ ", r"\,": " ", r"\mathdefault": ""}


def _script(body: str, table: dict, mark: str) -> str:
    return "".join(table[c] for c in body) if all(c in table for c in body) else f"{mark}{{{body}}}"


def plain(s: str) -> str:
    """Mathtext ($...$) as plain Unicode; scripts Unicode cannot write stay as ^{...} / _{...}."""
    if s.count("$") < 2:
        return s

    def math(m: re.Match) -> str:
        b = m.group(1).replace(" ", "")
        for k, v in _TEX.items():
            b = b.replace(k, v)
        b = b.replace("-", "−")
        prev = None
        while prev != b:  # innermost groups first
            prev = b
            b = re.sub(r"\^\{([^{}]*)\}", lambda g: _script(g.group(1), _SUP, "^"), b)
            b = re.sub(r"_\{([^{}]*)\}", lambda g: _script(g.group(1), _SUB, "_"), b)
            b = re.sub(r"\^([^{\s])", lambda g: _script(g.group(1), _SUP, "^"), b)
            b = re.sub(r"_([^{\s])", lambda g: _script(g.group(1), _SUB, "_"), b)
            b = re.sub(r"(?<![\^_])\{([^{}]*)\}", r"\1", b)  # plain grouping braces
        return b.strip()

    return re.sub(r"\$(.+?)\$", math, s)


class PlainFormatter(matplotlib.ticker.Formatter):
    """Wraps a tick formatter and turns its mathtext (10^-4 on log axes) into plain Unicode."""

    def __init__(self, inner):
        self.inner = inner

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def __call__(self, x, pos=None):
        return plain(self.inner(x, pos))

    def format_ticks(self, values):
        return [plain(s) for s in self.inner.format_ticks(values)]

    def get_offset(self):
        return plain(self.inner.get_offset())


# ---- colours --------------------------------------------------------------------------------------


def _grey(r: float, g: float, b: float) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


class Palette:
    """The site's negative: magick -colorspace Gray [-negate] +level 3.9%,100%."""

    def __init__(self, negate: bool):
        self.negate = negate

    def level(self, v):
        return 0.039 + 0.961 * ((1 - v) if self.negate else v)

    def hex(self, m: re.Match) -> str:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        r, g, b = (int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))
        v = round(self.level(_grey(r, g, b)) * 255)
        return f"#{v:02x}{v:02x}{v:02x}"

    def css(self, s: str) -> str:
        return re.sub(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})\b", self.hex, s)

    def image(self, im: Image.Image) -> Image.Image:
        rgba = np.asarray(im.convert("RGBA")).astype(np.float64) / 255
        g = self.level(_grey(rgba[..., 0], rgba[..., 1], rgba[..., 2]))
        v = np.clip(np.round(g * 255), 0, 255).astype(np.uint8)
        a = (rgba[..., 3] * 255).round().astype(np.uint8)
        return Image.fromarray(np.dstack([v, v, v, a]), "RGBA")


def _levels(im: Image.Image, n: int = GREY_LEVELS) -> Image.Image:
    """Grey and alpha rounded to n evenly spaced levels (the layers are grey: R = G = B)."""
    lut = [round(round(x / 255 * (n - 1)) * 255 / (n - 1)) for x in range(256)]
    v, a = im.getchannel("R").point(lut), im.getchannel("A").point(lut)
    return Image.merge("RGBA", (v, v, v, a))


def _encode(im: Image.Image) -> str:
    """Smallest of lossless WebP (GREY_LEVELS levels) and lossy WebP (q 90, lossless alpha), as a data URI."""
    best = None
    for img, kw in ((_levels(im), dict(lossless=True, quality=100, method=6)), (im, dict(quality=90, method=6, alpha_quality=100))):
        b = io.BytesIO()
        img.save(b, "WEBP", **kw)
        if best is None or b.tell() < len(best):
            best = b.getvalue()
    return "data:image/webp;base64," + base64.b64encode(best).decode()


# ---- text keys --------------------------------------------------------------------------------------


def _all_axes(fig):
    for i, ax in enumerate(fig.axes):
        yield f"a{i}", ax
        for j, ch in enumerate(getattr(ax, "child_axes", [])):
            yield f"a{i}.c{j}", ch


def _roles(fig) -> list[tuple[Text, str]]:
    seen: dict[int, tuple[Text, str]] = {}

    def add(t, role):
        if isinstance(t, Text) and id(t) not in seen:
            seen[id(t)] = (t, role)

    for attr, role in (("_suptitle", "title"), ("_supxlabel", "xlabel"), ("_supylabel", "ylabel")):
        add(getattr(fig, attr, None), role)
    for i, leg in enumerate(fig.legends):
        add(leg.get_title(), f"legend{i}.title")
        for k, t in enumerate(leg.get_texts()):
            add(t, f"legend{i}.{k}")
    for k, t in enumerate(fig.texts):
        add(t, f"text.{k}")
    for n, ax in _all_axes(fig):
        add(ax.title, f"{n}.title")
        add(getattr(ax, "_left_title", None), f"{n}.title_left")
        add(getattr(ax, "_right_title", None), f"{n}.title_right")
        for a, axis in (("x", ax.xaxis), ("y", ax.yaxis)):
            add(axis.label, f"{n}.{a}label")
            add(axis.offsetText, f"{n}.{a}offset")
            for which, ticks in (("tick", axis.get_major_ticks()), ("minor", axis.get_minor_ticks())):
                for k, tk in enumerate(ticks):
                    add(tk.label1, f"{n}.{a}{which}.{k}")
                    add(tk.label2, f"{n}.{a}{which}2.{k}")
        leg = ax.get_legend()
        if leg is not None:
            add(leg.get_title(), f"{n}.legend.title")
            for k, t in enumerate(leg.get_texts()):
                add(t, f"{n}.legend.{k}")
        for k, t in enumerate(ax.texts):
            add(t, f"{n}.text.{k}")
    for k, t in enumerate(fig.findobj(Text)):
        add(t, f"other.{k}")
    return list(seen.values())


_NUM = re.compile(r"^[\s\d.,−\-+×·%⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]*$")


def number_format(s: str) -> str | None:
    """None if the text holds words; else how its number is written."""
    if not s.strip() or not _NUM.match(s) or not re.search(r"\d", s):
        return None
    if re.search(r"[⁰¹²³⁴⁵⁶⁷⁸⁹]", s):
        return "power"  # 10⁻⁴, 2×10⁻¹: no decimal separator to localise
    if "." in s:
        return "decimal"  # the decimal separator is "."
    return "integer"


# ---- export ---------------------------------------------------------------------------------------


class Exporter:
    def __init__(self, prefix: str, out_dir: Path, site: dict[str, tuple[str, int]], negate_except=()):
        """site: figure name -> (site image it replaces, that image's size in bytes = the budget)."""
        self.prefix, self.out, self.site, self.negate_except = prefix, Path(out_dir), site, set(negate_except)
        self.out.mkdir(parents=True, exist_ok=True)
        font_manager.fontManager.addfont(str(FONT))
        plt.rcParams.update({
            "svg.fonttype": "none",
            "font.family": "Inter",
            "svg.hashsalt": prefix,
            "path.simplify_threshold": 0.3,  # in points of the 72-dpi SVG canvas; invisible at 2x
        })
        self.manifest: dict[str, dict] = {}
        self.pending: dict[str, dict] = {}

    # -- per figure
    def save(self, fig, name: str):
        for t in fig.findobj(lambda a: isinstance(a, Text) and a.get_gid() == "caption"):
            t.remove()
        for t in fig.findobj(Text):
            t.set_text(plain(t.get_text()))
        for _, ax in _all_axes(fig):
            for axis in (ax.xaxis, ax.yaxis):
                for get, setf in ((axis.get_major_formatter, axis.set_major_formatter),
                                  (axis.get_minor_formatter, axis.set_minor_formatter)):
                    f = get()
                    if not isinstance(f, PlainFormatter):
                        setf(PlainFormatter(f))
        fig.canvas.draw()  # lay out, so that the tick labels exist
        for t, role in _roles(fig):
            t.set_gid(f"i18n:{self.prefix}.{name}.{role}")
        # Two variants, the smaller after svgo is kept: dense lines as vectors, or rasterised.
        # Dense collections (scatter clouds, filled bands, meshes) are rasterised in both.
        variants = {}
        for lines in ("vector", "raster"):
            nr = self._rasterise(fig, lines == "raster")
            buf = io.StringIO()
            dpi = min(RASTER_DPI, MAX_RASTER_PX / fig.get_figwidth())
            fig.savefig(buf, format="svg", dpi=dpi, metadata={"Date": None, "Creator": None})
            variants[lines] = (nr, *self._post(buf.getvalue(), name))
        plt.close(fig)
        replaces, budget = self.site.get(name, (None, None))
        self.pending[name] = variants
        self.manifest[name] = {"file": f"{name}.svg", "replaces": replaces, "budget_bytes": budget, "fallback": False}

    def _rasterise(self, fig, lines: bool) -> int:
        n = 0
        for a in fig.findobj(lambda a: isinstance(a, (Line2D, Collection))):
            if isinstance(a, Line2D):
                size = len(a.get_xydata()) if lines else 0
            elif isinstance(a, QuadMesh):
                size = a.get_coordinates().shape[0] * a.get_coordinates().shape[1]
            elif isinstance(a, PathCollection):
                size = len(a.get_offsets())
            elif isinstance(a, (PolyCollection, LineCollection)):
                size = sum(len(p.vertices) for p in a.get_paths())
            else:
                continue
            dense = size > DENSE and a.get_visible()
            a.set_rasterized(dense)
            n += dense
        return n

    def _post(self, raw: str, name: str):
        pal = Palette(negate=name not in self.negate_except)
        root = ET.fromstring(raw.encode())
        for el in root.iter():
            for k in ("style", "fill", "stroke", "stop-color"):
                if k in el.attrib:
                    el.set(k, pal.css(el.get(k)))
            if el.tag == Q("image"):
                href = el.get(f"{{{XLINK}}}href") or el.get("href")
                if href and href.startswith("data:image/png;base64,"):
                    im = Image.open(io.BytesIO(base64.b64decode(href.split(",", 1)[1])))
                    el.attrib.pop("href", None)
                    el.set(f"{{{XLINK}}}href", _encode(pal.image(im)))
        # No <style>: an SVG inlined in a page would leak it to the whole page. matplotlib's
        # *{stroke-linejoin:round;stroke-linecap:butt} becomes inherited attributes on the root.
        for st in list(root.iter(Q("style"))):
            for p in root.iter():
                if st in list(p):
                    p.remove(st)
        root.set("stroke-linejoin", "round")
        root.set("stroke-linecap", "butt")
        root.set("fill", pal.css("#000000"))  # SVG's default fill is black; matplotlib omits fill on black text
        root.set("style", f"font-family:{FONT_STACK}")

        texts: dict[str, str] = {}
        numbers: dict[str, str] = {}
        keyed = set()
        for g in list(root.iter(Q("g"))):
            gid = g.get("id", "")
            if not gid.startswith("i18n:"):
                continue
            key = gid[5:]
            del g.attrib["id"]
            lines = [t for t in g.iter(Q("text"))]
            content = [self._text_of(t) for t in lines]
            full = "\n".join(content)
            fmt = number_format(full)
            for i, t in enumerate(lines):
                keyed.add(t)
                st = t.get("style", "")
                st = re.sub(r"\s*font-family:[^;]*;?", "", st)
                t.set("style", st.strip().rstrip(";"))
                tr = t.get("transform", "")
                if re.fullmatch(r"rotate\(-?0 [^)]*\)", tr):
                    del t.attrib["transform"]
                if fmt:
                    t.set("data-num", fmt)
                else:
                    t.set("data-i18n", key)
                    if len(lines) > 1:
                        t.set("data-line", str(i))
                    self._scripts(t)
            if fmt:
                numbers.setdefault(full, fmt)
            elif full:
                texts[key] = full
        loose = [t for t in root.iter(Q("text")) if t not in keyed]
        if loose:
            raise RuntimeError(f"{name}: {len(loose)} <text> without a key: {[self._text_of(t) for t in loose][:5]}")
        if any(len(list(t)) and t.find(Q("tspan")) is None for t in keyed):
            raise RuntimeError(f"{name}: unexpected children in <text>")
        for g in root.iter(Q("g")):  # matplotlib's own ids (text_1, line2d_3, ...) are noise
            if g.get("id", "").startswith(("text_", "line2d_", "patch_", "PathCollection_", "LineCollection_",
                                           "PolyCollection_", "QuadMesh_", "figure_", "axes_", "matplotlib.axis_",
                                           "xtick_", "ytick_", "legend_", "image_", "FillBetweenPolyCollection_",
                                           "errorbar_", "Errorbar_", "BarContainer_")):
                del g.attrib["id"]
        return ET.tostring(root, encoding="unicode"), texts, [{"text": k, "format": v} for k, v in numbers.items()]

    @staticmethod
    def _text_of(t) -> str:
        return "".join(t.itertext())

    @staticmethod
    def _scripts(t):
        """^{...} / _{...} in the text become baseline-shifted <tspan>s."""
        s = t.text or ""
        if not re.search(r"[\^_]\{", s):
            return
        parts = re.split(r"([\^_])\{([^{}]*)\}", s)
        t.text = parts[0]
        for i in range(1, len(parts), 3):
            ts = ET.SubElement(t, Q("tspan"), {"baseline-shift": "super" if parts[i] == "^" else "sub", "font-size": "70%"})
            ts.text = parts[i + 1]
            ts.tail = parts[i + 2] or None

    # -- all figures
    def finish(self, project: str):
        cand = self.out / ".candidates"
        shutil.rmtree(cand, ignore_errors=True)
        cand.mkdir()
        for name, variants in self.pending.items():
            for lines, (_, svg, _, _) in variants.items():
                (cand / f"{self.prefix}-{name}.{lines}.svg").write_text(svg)
        runner = ["bunx", SVGO] if shutil.which("bunx") else ["npx", "--yes", SVGO]
        subprocess.run([*runner, "--quiet", "--config", str(ROOT / "svgo.config.mjs"), "-f", str(cand)], check=True)
        over = []
        for name, entry in self.manifest.items():
            gz = {lines: len(gzip.compress((cand / f"{self.prefix}-{name}.{lines}.svg").read_bytes(), 9, mtime=0))
                  for lines in self.pending[name]}
            pick = min(gz, key=lambda k: (gz[k], k != "vector"))
            data = (cand / f"{self.prefix}-{name}.{pick}.svg").read_bytes()
            self._check(name, data)
            (self.out / entry["file"]).write_bytes(data)
            nr, _, texts, numbers = self.pending[name][pick]
            entry.update(dense_lines=pick, raster_layers=nr, bytes=len(data), gzip_bytes=gz[pick],
                         texts=texts, numbers=numbers)
            if entry["budget_bytes"] and entry["gzip_bytes"] > entry["budget_bytes"]:
                over.append(name)
        shutil.rmtree(cand)
        doc = {
            "project": project,
            "generated_by": "make plots-svg",
            "conventions": {
                "keys": "data-i18n on each <text>; the same key on every line of a multi-line text, with data-line",
                "line_breaks": "\\n in a text is a line break; keep the number of lines",
                "scripts": "^{...} superscript, _{...} subscript (rendered as <tspan>s)",
                "numbers": "number-only texts have data-num: integer, decimal (separator '.') or power (10⁻⁴)",
                "colours": "site negative of the PNG: 0.039 + 0.961 (1 - grey) on #0a0a0a",
                "font": FONT_STACK,
                "budget": "budget_bytes is the size of the site image it replaces; gzip_bytes must not exceed it",
            },
            "figures": self.manifest,
        }
        (self.out / "texts.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
        for name, e in self.manifest.items():
            flag = "  OVER BUDGET" if name in over else ""
            print(f"{name:22s} {e['bytes'] / 1e3:7.1f} kB  gzip {e['gzip_bytes'] / 1e3:6.1f} kB  "
                  f"budget {(e['budget_bytes'] or 0) / 1e3:6.1f} kB  {len(e['texts'])} keys  lines {e['dense_lines']}{flag}")
        if over:
            raise SystemExit(f"over budget: {', '.join(over)}")

    @staticmethod
    def _check(name: str, data: bytes):
        root = ET.fromstring(data)
        for t in root.iter(Q("text")):
            if not (t.get("data-i18n") or t.get("data-num")):
                raise RuntimeError(f"{name}: svgo dropped a key")
        if root.find(f".//{Q('path')}[@data-glyph]") is not None:
            raise RuntimeError(f"{name}: text outlined")
