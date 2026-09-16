#!/usr/bin/env python3
"""Build an editable 16:9 Chinese meeting deck without python-pptx.

The runtime emits a small Office Open XML presentation directly.  Text, bars,
cards, rules, and timeline nodes remain native PowerPoint objects.  LibreOffice
is used only for PDF conversion and preview rendering.

Usage:
    python build_deck.py --content content.json --out-dir .
    python build_deck.py --content /tmp/specembedding_meeting_content.md --out-dir .

The JSON schema is documented in ``content.schema.json``.  Markdown input can
contain a fenced JSON deck or, as a fallback, one slide per ``##`` heading.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import html
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree

EMU_PER_IN = 914400
SLIDE_W = 13.333
SLIDE_H = 7.5
FONT = "Noto Sans CJK SC"

NAVY = "123B5D"
BLUE = "216C8C"
CYAN = "00A7B5"
TEAL = "00B8A9"
INK = "243746"
MUTED = "607687"
GRID = "C9DDE4"
PALE = "EAF5F7"
PALE_BLUE = "EAF1F8"
PALE_GOLD = "FFF6DF"
PALE_RED = "FCECEC"
GOLD = "D89B24"
RED = "D35F5F"
WHITE = "FFFFFF"

NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
NS_P = "http://schemas.openxmlformats.org/presentationml/2006/main"
NS_R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def esc(value: Any) -> str:
    """Escape text for XML while preserving ordinary Unicode."""

    return html.escape(str(value), quote=False)


def color(value: Any, fallback: str = INK) -> str:
    raw = str(value or fallback).strip().lstrip("#").upper()
    return raw if re.fullmatch(r"[0-9A-F]{6}", raw) else fallback


def emu(value: float) -> int:
    return int(round(float(value) * EMU_PER_IN))


def bool_attr(value: bool) -> str:
    return "1" if value else "0"


def _font_attrs() -> str:
    return (
        f'<a:latin typeface="{esc(FONT)}"/><a:ea typeface="{esc(FONT)}"/>'
        f'<a:cs typeface="{esc(FONT)}"/>'
    )


def run_xml(text: Any, size: int, fill: str, bold: bool = False, italic: bool = False) -> str:
    attrs = ['lang="zh-CN"', f'sz="{int(size * 100)}"']
    if bold:
        attrs.append('b="1"')
    if italic:
        attrs.append('i="1"')
    return (
        f'<a:r><a:rPr {" ".join(attrs)} dirty="0">'
        f'<a:solidFill><a:srgbClr val="{color(fill)}"/></a:solidFill>'
        f'{_font_attrs()}</a:rPr><a:t>{esc(text)}</a:t></a:r>'
    )


def para_xml(
    value: Any,
    size: int,
    fill: str,
    *,
    bold: bool = False,
    align: str = "l",
    bullet: bool = False,
    level: int = 0,
    space_before: int = 0,
    line_spacing: int = 112000,
) -> str:
    """Render a paragraph; ``value`` may be a string or a list of run dicts."""

    ppr_attrs = [f'algn="{align}"', f'lvl="{int(level)}"']
    ppr_children: list[str] = []
    if bullet:
        ppr_attrs.append('marL="228600"')
        ppr_attrs.append('indent="-228600"')
    ppr_children.append(f'<a:lnSpc><a:spcPct val="{int(line_spacing)}"/></a:lnSpc>')
    if space_before:
        ppr_children.append(f'<a:spcBef><a:spcPts val="{int(space_before)}"/></a:spcBef>')
    ppr_children.append('<a:buChar char="•"/>' if bullet else "<a:buNone/>")
    runs: list[str] = []
    if isinstance(value, list):
        for run in value:
            if isinstance(run, dict):
                runs.append(
                    run_xml(
                        run.get("text", ""),
                        int(run.get("size", size)),
                        color(run.get("color", fill)),
                        bool(run.get("bold", bold)),
                        bool(run.get("italic", False)),
                    )
                )
            else:
                runs.append(run_xml(run, size, fill, bold))
    else:
        runs.append(run_xml(value, size, fill, bold))
    return (
        f'<a:p><a:pPr {" ".join(ppr_attrs)}>{"".join(ppr_children)}<a:defRPr sz="{int(size * 100)}">'
        f'<a:solidFill><a:srgbClr val="{color(fill)}"/></a:solidFill>{_font_attrs()}'
        f'</a:defRPr></a:pPr>{"".join(runs)}'
        f'<a:endParaRPr lang="zh-CN" sz="{int(size * 100)}"/></a:p>'
    )


def tx_body(
    paragraphs: Iterable[Any],
    size: int,
    fill: str,
    *,
    bold: bool = False,
    align: str = "l",
    margin: float = 0.08,
    valign: str = "t",
    bullet: bool = False,
    line_spacing: int = 112000,
) -> str:
    values = list(paragraphs)
    if not values:
        values = [""]
    pxml: list[str] = []
    for value in values:
        # Newlines are represented as separate paragraphs so LO and PowerPoint
        # keep them editable and wrap them consistently.
        parts = str(value).split("\n") if not isinstance(value, list) else [value]
        for part in parts:
            pxml.append(
                para_xml(
                    part,
                    size,
                    fill,
                    bold=bold,
                    align=align,
                    bullet=bullet,
                    line_spacing=line_spacing,
                )
            )
    m = emu(margin)
    return (
        f'<p:txBody><a:bodyPr lIns="{m}" tIns="{m}" rIns="{m}" bIns="{m}" '
        f'anchor="{valign}"><a:noAutofit/></a:bodyPr><a:lstStyle />{"".join(pxml)}</p:txBody>'
    )


def xfrm(x: float, y: float, w: float, h: float) -> str:
    return (
        f'<a:xfrm><a:off x="{emu(x)}" y="{emu(y)}"/>'
        f'<a:ext cx="{emu(w)}" cy="{emu(h)}"/></a:xfrm>'
    )


def fill_xml(fill: str | None) -> str:
    return "<a:noFill/>" if not fill or str(fill).lower() in {"none", "transparent"} else (
        f'<a:solidFill><a:srgbClr val="{color(fill)}"/></a:solidFill>'
    )


def line_xml(line: str | None, width: int = 1) -> str:
    if not line or str(line).lower() in {"none", "transparent"}:
        return "<a:ln><a:noFill/></a:ln>"
    return (
        f'<a:ln w="{int(width * 12700)}"><a:solidFill>'
        f'<a:srgbClr val="{color(line)}"/></a:solidFill><a:prstDash val="solid"/></a:ln>'
    )


def shape_xml(
    shape_id: int,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    geom: str = "rect",
    fill: str | None = None,
    line: str | None = None,
    line_width: int = 1,
    paragraphs: Iterable[Any] | None = None,
    size: int = 18,
    text_fill: str = INK,
    bold: bool = False,
    align: str = "l",
    margin: float = 0.08,
    valign: str = "t",
    bullet: bool = False,
    line_spacing: int = 112000,
    tx_box: bool = True,
) -> str:
    geom_xml = f'<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>'
    nv_lock = '<a:spLocks noGrp="1"/>' if tx_box else "<a:spLocks noGrp=\"1\"/>"
    tx = tx_body(
        paragraphs or [""],
        size,
        text_fill,
        bold=bold,
        align=align,
        margin=margin,
        valign=valign,
        bullet=bullet,
        line_spacing=line_spacing,
    )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{int(shape_id)}" name="{esc(name)}"/>'
        f'<p:cNvSpPr txBox="{bool_attr(tx_box)}">{nv_lock}</p:cNvSpPr><p:nvPr/></p:nvSpPr>'
        f'<p:spPr>{xfrm(x, y, w, h)}{geom_xml}{fill_xml(fill)}{line_xml(line, line_width)}</p:spPr>{tx}</p:sp>'
    )


def connector_xml(
    shape_id: int,
    name: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    line: str = GRID,
    line_width: int = 2,
) -> str:
    return (
        f'<p:cxnSp><p:nvCxnSpPr><p:cNvPr id="{int(shape_id)}" name="{esc(name)}"/>'
        f'<p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>{xfrm(x, y, w, h)}'
        f'<a:prstGeom prst="line"><a:avLst/></a:prstGeom>{line_xml(line, line_width)}'
        f'</p:spPr></p:cxnSp>'
    )


def notes_xml(notes: str, slide_num: int) -> str:
    body = notes.strip() or ""
    paras = [line for line in body.splitlines() if line.strip()] or [""]
    return (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:notes xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}">'
        f'<p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/>'
        f'<p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        f'<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        f'<p:sp><p:nvSpPr><p:cNvPr id="2" name="Notes Placeholder"/>'
        f'<p:cNvSpPr/><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr/>{tx_body(paras, 14, INK, margin=0.08)}</p:sp></p:spTree></p:cSld>'
        f'<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
    )


class SlideBuilder:
    """Build one slide and retain geometry for overflow validation."""

    def __init__(self, page_num: int, total: int, section: str = "组会汇报") -> None:
        self.page_num = page_num
        self.total = total
        self.section = section
        self.items: list[str] = []
        self.text_boxes: list[dict[str, Any]] = []
        self.next_id = 10

    def _id(self) -> int:
        value = self.next_id
        self.next_id += 1
        return value

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        fill: str | None = None,
        line: str | None = None,
        line_width: int = 1,
        geom: str = "rect",
        name: str = "Shape",
    ) -> None:
        self.items.append(
            shape_xml(
                self._id(), name, x, y, w, h, geom=geom, fill=fill, line=line, line_width=line_width,
                paragraphs=[""], tx_box=False,
            )
        )

    def line(self, x: float, y: float, w: float, h: float, *, line: str = GRID, width: int = 2) -> None:
        self.items.append(connector_xml(self._id(), "Connector", x, y, w, h, line=line, line_width=width))

    def text(
        self,
        value: Any,
        x: float,
        y: float,
        w: float,
        h: float,
        *,
        size: int = 18,
        fill: str = INK,
        bold: bool = False,
        align: str = "l",
        margin: float = 0.06,
        valign: str = "t",
        bullet: bool = False,
        line_spacing: int = 112000,
        name: str = "Text",
        geom: str = "rect",
        box_fill: str | None = None,
        box_line: str | None = None,
        box_line_width: int = 1,
    ) -> None:
        paragraphs = value if isinstance(value, list) else [value]
        self.items.append(
            shape_xml(
                self._id(), name, x, y, w, h, geom=geom, fill=box_fill, line=box_line,
                line_width=box_line_width, paragraphs=paragraphs, size=size, text_fill=fill,
                bold=bold, align=align, margin=margin, valign=valign, bullet=bullet,
                line_spacing=line_spacing, tx_box=True,
            )
        )
        self.text_boxes.append(
            {
                "name": name,
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "size_pt": size,
                "text": "\n".join(str(p) for p in paragraphs),
                "overflow": self.estimate_overflow(paragraphs, w, h, size),
            }
        )

    def circle(self, value: Any, x: float, y: float, d: float, *, fill: str = CYAN, size: int = 18) -> None:
        self.text(value, x, y, d, d, size=size, fill=WHITE, bold=True, align="ctr", valign="ctr",
                  margin=0.0, name="Node", geom="ellipse", box_fill=fill, box_line=fill)

    def estimate_overflow(self, paragraphs: Iterable[Any], width: float, height: float, size: int) -> bool:
        """Conservative wrap estimate used in the generated validation report."""

        # One ``unit`` is roughly half a Latin glyph; a CJK glyph counts as
        # two units.  This keeps the estimate conservative at presentation
        # sizes without requiring a heavyweight font-metrics dependency.
        unit_width = max(0.06, float(size) * 0.5 / 72.0)
        chars_per_line = max(4, int(width / unit_width))
        line_count = 0
        for paragraph in paragraphs:
            text = paragraph if isinstance(paragraph, str) else "".join(
                str(r.get("text", "")) if isinstance(r, dict) else str(r) for r in paragraph
            )
            units = sum(2 if ord(ch) > 127 else 1 for ch in str(text))
            line_count += max(1, math.ceil(units / chars_per_line))
        # The XML text box itself already carries a small inset.  Keep the
        # estimate focused on line height so compact labels (10–13 pt) do not
        # produce false positives while wrapped body text remains conservative.
        needed = line_count * float(size) / 72.0 * 1.14 + 0.01
        return needed > height + 0.04

    def chrome(self, title: str, *, kicker: str = "") -> None:
        self.rect(0, 0, SLIDE_W, 0.11, fill=CYAN, name="Top accent")
        if kicker:
            self.text(kicker.upper(), 0.62, 0.19, 6.0, 0.2, size=10, fill=BLUE, bold=True, margin=0,
                      name="Kicker")
        self.text(title, 0.62, 0.42, 12.05, 0.58, size=28, fill=NAVY, bold=True, margin=0,
                  name="Conclusion title")
        self.line(0.62, 7.08, 12.1, 0, line=GRID, width=1)
        self.text(f"{self.page_num:02d} / {self.total:02d}", 11.9, 7.15, 0.8, 0.18, size=10,
                  fill=MUTED, align="r", margin=0, name="Page number")

    def slide_xml(self, notes: str = "") -> str:
        tree = (
            '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
            '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            + "".join(self.items)
            + "</p:spTree>"
        )
        return (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<p:sld xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}">'
            f'<p:cSld name="Slide {self.page_num}"><p:bg><p:bgPr><a:solidFill>'
            f'<a:srgbClr val="{WHITE}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>{tree}</p:cSld>'
            '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
        )


def as_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, dict):
        return str(value.get("text", default))
    return str(value)


def card_color(index: int) -> str:
    return [PALE, PALE_BLUE, PALE_GOLD, "EEF6F0", PALE_RED][index % 5]


def parse_metric(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("%", "")
    try:
        return float(text)
    except ValueError:
        return None


def format_value(value: Any, fmt: str = "") -> str:
    n = parse_metric(value)
    if n is None:
        return as_text(value)
    if fmt in {"percent", "%"}:
        if abs(n) <= 1.0:
            n *= 100.0
        return f"{n:.2f}%"
    if fmt in {"decimal", "mrr"}:
        return f"{n:.4f}"
    if abs(n - round(n)) < 1e-7:
        return f"{int(round(n))}"
    return f"{n:.2f}"


def compact_table_text(value: Any, column_index: int, data: dict[str, Any]) -> str:
    """Keep dense appendix cells on one line while retaining full notes."""

    text = as_text(value)
    if "尝试登记" not in as_text(data.get("kicker", "")):
        return text
    limit = {1: 18, 4: 13}.get(column_index)
    if not limit:
        return text
    units = 0
    out: list[str] = []
    for char in text:
        units += 2 if ord(char) > 127 else 1
        if units > limit:
            break
        out.append(char)
    clipped = "".join(out)
    return clipped + ("…" if clipped != text else "")


def add_body_lines(slide: SlideBuilder, body: list[Any], x: float, y: float, w: float, h: float,
                   *, size: int = 18, color_fill: str = INK, bullet: bool = True) -> None:
    if not body:
        return
    if bullet:
        # Render each line separately so the colored marker stays editable.
        # The vertical step follows an estimated wrapped height; a fixed step
        # makes Chinese paragraphs overlap as soon as a bullet wraps.
        unit_width = max(0.06, float(size) * 0.5 / 72.0)
        chars_per_line = max(4, int((w - 0.22) / unit_width))
        heights: list[float] = []
        for item in body:
            raw = as_text(item)
            units = sum(2 if ord(ch) > 127 else 1 for ch in raw)
            lines = max(1, math.ceil(units / chars_per_line))
            heights.append(max(0.42, lines * float(size) / 72.0 * 1.22 + 0.08))
        total = sum(heights)
        if total > h and heights:
            # Keep body text legible while making the validation report expose
            # genuinely impossible layouts instead of hiding them in overlap.
            factor = max(0.78, h / total)
            heights = [v * factor for v in heights]
        cursor = y
        for idx, item in enumerate(body):
            step = heights[idx]
            slide.circle("", x, cursor + 0.11, 0.11, fill=CYAN, size=8)
            slide.text(as_text(item), x + 0.22, cursor, w - 0.22, step - 0.04,
                       size=size, fill=color_fill, margin=0, name="Body line")
            cursor += step
    else:
        slide.text(body, x, y, w, h, size=size, fill=color_fill, margin=0, name="Body")


def render_title(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.rect(0, 0, SLIDE_W, 0.11, fill=CYAN, name="Top accent")
    slide.text(data.get("eyebrow", "SPECEMBEDDING · 组会"), 0.78, 0.7, 8.5, 0.28, size=13,
               fill=BLUE, bold=True, margin=0, name="Eyebrow")
    cover_title = as_text(data.get("title", "SpecEmbedding 阶段复盘"))
    title_lines = [part.strip() + ("：" if idx == 0 else "") for idx, part in enumerate(cover_title.split("：", 1))] if "：" in cover_title else [cover_title]
    slide.text(title_lines, 0.76, 1.28, 11.8, 1.22, size=32,
               fill=NAVY, bold=True, margin=0, name="Title")
    slide.text(data.get("subtitle", "从数据泄露发现，到可信协议下的 A01–A32 优化"),
               0.8, 2.72, 10.9, 0.58, size=21, fill=INK, margin=0, name="Subtitle")
    slide.line(0.8, 3.55, 2.4, 0, line=CYAN, width=4)
    tags = data.get("tags", [])
    if tags:
        n = min(4, len(tags))
        gap = 0.18
        width = (11.7 - gap * (n - 1)) / n
        for idx, tag in enumerate(tags[:n]):
            tx = 0.8 + idx * (width + gap)
            if isinstance(tag, dict):
                label, detail = as_text(tag.get("label")), as_text(tag.get("detail"))
            else:
                label, detail = as_text(tag), ""
            slide.rect(tx, 4.2, width, 1.06, fill=card_color(idx), line=GRID, line_width=1,
                       geom="roundRect", name="Title tag")
            slide.text(label, tx + 0.16, 4.4, width - 0.32, 0.25, size=16, fill=BLUE, bold=True,
                       margin=0, name="Tag label")
            if detail:
                slide.text(detail, tx + 0.16, 4.73, width - 0.32, 0.33, size=13, fill=INK,
                           margin=0, name="Tag detail")
    slide.text(data.get("date", "2026-09-16"), 0.8, 6.52, 3.0, 0.2, size=11, fill=MUTED, margin=0,
               name="Date")
    slide.text(f"{slide.page_num:02d} / {slide.total:02d}", 11.9, 7.15, 0.8, 0.18, size=10,
               fill=MUTED, align="r", margin=0, name="Page number")


def render_takeaway(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "结论")), kicker=as_text(data.get("kicker", "结论")))
    slide.rect(0.7, 1.45, 6.18, 2.23, fill=PALE_BLUE, line=GRID, geom="roundRect", name="Takeaway panel")
    slide.text(data.get("statement", ""), 1.0, 1.83, 5.58, 1.48, size=24, fill=NAVY, bold=True,
               margin=0, name="Takeaway statement")
    body = data.get("body", [])
    add_body_lines(slide, [as_text(v) for v in body], 0.82, 4.18, 6.1, 1.9, size=18)
    cards = data.get("cards", [])
    if cards:
        n = min(3, len(cards))
        gap = 0.16
        cw = (5.55 - gap * (n - 1)) / n
        for idx, card in enumerate(cards[:n]):
            cx = 7.22 + idx * (cw + gap)
            slide.rect(cx, 1.55, cw, 1.42, fill=card_color(idx + 1), line=GRID, geom="roundRect",
                       name="Metric card")
            slide.text(as_text(card.get("value", "")), cx + 0.15, 1.77, cw - 0.3, 0.5, size=25,
                       fill=NAVY, bold=True, align="ctr", margin=0, name="Metric value")
            slide.text(as_text(card.get("label", "")), cx + 0.12, 2.38, cw - 0.24, 0.25, size=14,
                       fill=MUTED, align="ctr", margin=0, name="Metric label")
    side = data.get("side", [])
    if side:
        add_body_lines(slide, [as_text(v) for v in side], 7.25, 3.46, 5.2, 2.42, size=18)


def render_text(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "")), kicker=as_text(data.get("kicker", "")))
    body = data.get("body", [])
    if isinstance(body, str):
        body = [body]
    add_body_lines(slide, [as_text(v) for v in body], 0.9, 1.55, 11.3, 4.95, size=int(data.get("size", 20)),
                   bullet=bool(data.get("bullet", True)))
    if data.get("callout"):
        slide.rect(0.92, 5.85, 11.2, 0.62, fill=PALE_GOLD, line=GOLD, geom="roundRect", name="Callout")
        slide.text(data["callout"], 1.12, 6.01, 10.8, 0.27, size=16, fill=INK, bold=True, margin=0,
                   name="Callout text")


def render_flow(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "流程")), kicker=as_text(data.get("kicker", "方法")))
    steps = data.get("steps", [])
    steps = steps[:6]
    n = max(1, len(steps))
    gap = 0.18
    w = (11.65 - gap * (n - 1)) / n
    y = 1.86
    for idx, step in enumerate(steps):
        x = 0.84 + idx * (w + gap)
        slide.rect(x, y, w, 2.5, fill=card_color(idx), line=GRID, geom="roundRect", name="Flow step")
        slide.circle(str(idx + 1), x + 0.16, y + 0.18, 0.38, fill=CYAN if idx % 2 == 0 else BLUE, size=14)
        slide.text(as_text(step.get("title", "")), x + 0.63, y + 0.2, w - 0.78, 0.52, size=16,
                   fill=NAVY, bold=True, margin=0, name="Flow title")
        slide.text(as_text(step.get("body", "")), x + 0.2, y + 0.86, w - 0.4, 1.36, size=15,
                   fill=INK, margin=0, name="Flow body")
        if idx < n - 1:
            slide.rect(x + w + 0.01, y + 1.15, gap - 0.02, 0.07, fill=CYAN, name="Flow connector")
    if data.get("bottom"):
        slide.text(data["bottom"], 0.9, 5.18, 11.3, 0.7, size=20, fill=NAVY, bold=True, align="ctr",
                   margin=0, name="Flow conclusion")


def render_timeline(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "时间线")), kicker=as_text(data.get("kicker", "过程")))
    events = data.get("events", [])[:6]
    n = max(1, len(events))
    left, right = 1.70, 11.63
    if n > 1:
        step = (right - left) / (n - 1)
    else:
        step = 0
    slide.rect(left, 2.62, right - left, 0.06, fill=GRID, name="Timeline rule")
    event_w = min(2.55, max(1.6, step * 0.82)) if n > 1 else 2.25
    for idx, event in enumerate(events):
        x = left + idx * step
        slide.circle(str(idx + 1), x - 0.2, 2.42, 0.4, fill=CYAN if idx % 2 == 0 else BLUE, size=13)
        slide.text(as_text(event.get("when", event.get("label", ""))), x - event_w / 2, 1.7, event_w, 0.35,
                   size=14, fill=BLUE, bold=True, align="ctr", margin=0, name="Timeline label")
        slide.text(as_text(event.get("title", "")), x - event_w / 2, 3.12, event_w, 0.7, size=15,
                   fill=NAVY, bold=True, align="ctr", margin=0, name="Timeline title")
        slide.text(as_text(event.get("body", "")), x - event_w / 2, 3.86, event_w, 1.45, size=14,
                   fill=INK, align="ctr", margin=0, name="Timeline body")
    if data.get("conclusion"):
        slide.rect(2.0, 5.62, 9.33, 0.55, fill=PALE, line=GRID, geom="roundRect", name="Timeline conclusion")
        slide.text(data["conclusion"], 2.22, 5.77, 8.9, 0.28, size=16, fill=NAVY, bold=True, align="ctr",
                   margin=0, name="Timeline conclusion text")


def render_chart(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "指标比较")), kicker=as_text(data.get("kicker", "结果")))
    categories = [as_text(v) for v in data.get("categories", [])]
    series = data.get("series", [])
    series = [s for s in series if isinstance(s, dict)]
    if not categories or not series:
        render_text(slide, {"title": data.get("title", "图表"), "body": ["内容未提供可绘制的类别或序列。"]})
        return
    values: list[float] = []
    for ser in series:
        values.extend(v for v in (parse_metric(x) for x in ser.get("values", [])) if v is not None)
    if not values:
        return
    scale = float(data.get("scale", 100 if data.get("value_format") in {"percent", "%"} and max(values) <= 1 else 1))
    scaled = [[(parse_metric(v) or 0) * scale for v in ser.get("values", [])] for ser in series]
    max_val = float(data.get("max", max(values) * scale * 1.16 if max(values) else 1))
    if max_val <= 0:
        max_val = 1
    x0, y0, cw, ch = 1.58, 1.7, 10.08, 4.55
    # Grid and axis labels are native lines/text, allowing later edits.
    tick_count = 4
    for t in range(tick_count + 1):
        gx = x0 + cw * t / tick_count
        slide.rect(gx, y0, 0.01, ch, fill=GRID, name="Chart grid")
        slide.text(f"{max_val * t / tick_count:.0f}", gx - 0.22, y0 + ch + 0.08, 0.44, 0.2,
                   size=10, fill=MUTED, align="ctr", margin=0, name="Chart tick")
    group_h = ch / len(categories)
    bar_h = min(0.23, group_h / max(2, len(series) + 1))
    for idx, category in enumerate(categories):
        gy = y0 + idx * group_h
        slide.text(category, 0.24, gy + group_h * 0.28, 1.25, 0.3, size=10, fill=INK, bold=True,
                   align="r", margin=0, name="Chart category")
        for sidx, ser in enumerate(series):
            vals = scaled[sidx]
            val = vals[idx] if idx < len(vals) else 0
            bw = cw * max(0, min(max_val, val)) / max_val
            by = gy + 0.12 + sidx * (bar_h + 0.05)
            slide.rect(x0, by, max(0.02, bw), bar_h, fill=ser.get("color", [BLUE, CYAN, GOLD, TEAL][sidx % 4]),
                       geom="roundRect", name="Chart bar")
            raw_value = parse_metric(ser.get("values", [0])[idx]) if idx < len(ser.get("values", [])) else 0
            if as_text(data.get("value_format", "")) in {"percent", "%"}:
                label = f"{(raw_value or 0) * scale:.2f}%"
            else:
                label = format_value(raw_value, as_text(data.get("value_format", "")))
            slide.text(label, x0 + max(0.03, bw) + 0.06, by + 0.01, 0.78, bar_h + 0.02, size=11,
                       fill=INK, margin=0, name="Chart value")
    legend_x = x0
    for idx, ser in enumerate(series):
        label = as_text(ser.get("name", f"系列 {idx + 1}"))
        slide.rect(legend_x, 6.5, 0.16, 0.16, fill=ser.get("color", [BLUE, CYAN, GOLD, TEAL][idx % 4]),
                   name="Legend swatch")
        slide.text(label, legend_x + 0.23, 6.48, 1.55, 0.21, size=12, fill=MUTED, margin=0,
                   name="Legend label")
        legend_x += 1.8
    if data.get("caption"):
        slide.text(data["caption"], 5.3, 6.45, 6.7, 0.26, size=11, fill=MUTED, align="r", margin=0,
                   name="Chart caption")


def render_compare(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "前后对照")), kicker=as_text(data.get("kicker", "对照")))
    panels = data.get("panels", [])[:3]
    n = max(1, len(panels))
    gap = 0.2
    pw = (11.6 - gap * (n - 1)) / n
    for idx, panel in enumerate(panels):
        x = 0.86 + idx * (pw + gap)
        slide.rect(x, 1.55, pw, 4.85, fill=card_color(idx), line=GRID, geom="roundRect", name="Compare panel")
        slide.text(as_text(panel.get("title", "")), x + 0.25, 1.86, pw - 0.5, 0.4, size=20,
                   fill=NAVY, bold=True, align="ctr", margin=0, name="Compare title")
        rows = panel.get("rows", [])
        y = 2.55
        for row in rows[:6]:
            label = as_text(row.get("label", ""))
            value = as_text(row.get("value", ""))
            slide.text(label, x + 0.26, y, pw * 0.49, 0.28, size=16, fill=INK, margin=0,
                       name="Compare label")
            slide.text(value, x + pw * 0.50, y, pw * 0.45, 0.28, size=15, fill=BLUE, bold=True,
                       align="r", margin=0, name="Compare value")
            slide.line(x + 0.25, y + 0.39, pw - 0.5, 0, line=GRID, width=1)
            y += 0.59
        if panel.get("note"):
            slide.text(panel["note"], x + 0.25, 5.8, pw - 0.5, 0.33, size=13, fill=MUTED,
                       align="ctr", margin=0, name="Compare note")


def render_cards(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "要点")), kicker=as_text(data.get("kicker", "要点")))
    cards = data.get("cards", [])
    cols = min(3, max(1, int(data.get("columns", 3))))
    rows = max(1, math.ceil(len(cards) / cols))
    gapx, gapy = 0.24, 0.24
    cw = (11.55 - gapx * (cols - 1)) / cols
    ch = min(2.1, (5.2 - gapy * (rows - 1)) / rows)
    for idx, card in enumerate(cards):
        col, row = idx % cols, idx // cols
        x, y = 0.9 + col * (cw + gapx), 1.48 + row * (ch + gapy)
        slide.rect(x, y, cw, ch, fill=card_color(idx), line=GRID, geom="roundRect", name="Point card")
        slide.text(as_text(card.get("title", card.get("label", ""))), x + 0.2, y + 0.23, cw - 0.4, 0.35,
                   size=18, fill=NAVY, bold=True, margin=0, name="Point title")
        slide.text(as_text(card.get("body", card.get("detail", ""))), x + 0.2, y + 0.78, cw - 0.4, ch - 1.0,
                   size=16, fill=INK, margin=0, name="Point body")
    if data.get("bottom"):
        slide.text(data["bottom"], 0.95, 6.4, 11.2, 0.28, size=16, fill=NAVY, bold=True, align="ctr",
                   margin=0, name="Cards conclusion")


def render_table(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "表格")), kicker=as_text(data.get("kicker", "结果")))
    columns = [as_text(c) for c in data.get("columns", [])]
    rows = data.get("rows", [])
    if not columns or not rows:
        render_text(slide, {"title": data.get("title", "表格"), "body": ["表格内容未提供。"]})
        return
    # Leave a dedicated caption strip above the footer; the old 5.42in cap
    # put the last appendix row behind that strip.
    x0, y0, tw, th = 0.68, 1.48, 11.98, min(4.90, 0.72 + 0.62 * len(rows))
    row_h = th / (len(rows) + 1)
    col_weights = data.get("column_weights", [1] * len(columns))
    if len(col_weights) != len(columns):
        col_weights = [1] * len(columns)
    total_weight = sum(float(v) for v in col_weights) or len(columns)
    widths = [tw * float(v) / total_weight for v in col_weights]
    cx = x0
    for cidx, label in enumerate(columns):
        slide.rect(cx, y0, widths[cidx], row_h, fill=NAVY, line=WHITE, name="Table header")
        slide.text(label, cx + 0.06, y0 + 0.06, widths[cidx] - 0.12, row_h - 0.12, size=16,
                   fill=WHITE, bold=True, align="ctr", valign="ctr", margin=0, name="Table header text")
        cx += widths[cidx]
    for ridx, row in enumerate(rows):
        values = row if isinstance(row, list) else [row.get(c, "") for c in columns]
        cx = x0
        for cidx, value in enumerate(values[: len(columns)]):
            bg = PALE if ridx % 2 == 0 else WHITE
            if isinstance(row, dict) and row.get("highlight") and cidx == 0:
                bg = PALE_GOLD
            slide.rect(cx, y0 + (ridx + 1) * row_h, widths[cidx], row_h, fill=bg, line=GRID, name="Table cell")
            text_value = format_value(value, as_text(data.get("value_format", ""))) if isinstance(value, (int, float)) else compact_table_text(value, cidx, data)
            slide.text(text_value, cx + 0.06, y0 + (ridx + 1) * row_h + 0.06, widths[cidx] - 0.12,
                       row_h - 0.12, size=15 if len(rows) > 6 else 17, fill=INK,
                       bold=bool(isinstance(row, dict) and row.get("highlight")), align="ctr", valign="ctr", margin=0,
                       name="Table cell text")
            cx += widths[cidx]
    if data.get("caption"):
        slide.text(data["caption"], 0.8, 6.55, 11.8, 0.24, size=11, fill=MUTED, margin=0,
                   name="Table caption")


def render_section(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "")), kicker=as_text(data.get("kicker", "阶段")))
    slide.text(as_text(data.get("number", "")), 0.88, 1.62, 2.25, 1.48, size=62, fill=CYAN, bold=True, margin=0,
               name="Section number")
    slide.text(as_text(data.get("statement", "")), 3.1, 1.78, 8.85, 1.2, size=30, fill=NAVY, bold=True,
               margin=0, name="Section statement")
    body = data.get("body", [])
    add_body_lines(slide, [as_text(v) for v in body], 3.12, 3.45, 8.8, 2.4, size=19)


def render_evidence(slide: SlideBuilder, data: dict[str, Any]) -> None:
    slide.chrome(as_text(data.get("title", "证据入口")), kicker="附录")
    intro = as_text(data.get("intro", "页内结论对应的原始证据路径如下；详细哈希与运行信息保留在工件中。"))
    slide.text(intro, 0.85, 1.28, 11.55, 0.4, size=17, fill=INK, margin=0, name="Evidence intro")
    items = data.get("items", [])
    columns = min(3, max(1, math.ceil(len(items) / 7)))
    groups = [items[idx::columns] for idx in range(columns)]
    col_width = (11.75 - 0.26 * (columns - 1)) / columns
    for col, group in enumerate(groups):
        x = 0.78 + col * (col_width + 0.26)
        y = 1.95
        for idx, item in enumerate(group):
            if isinstance(item, dict):
                label, path = as_text(item.get("label", "证据")), as_text(item.get("path", ""))
            else:
                label, path = "证据", as_text(item)
            if len(label) > 15:
                label = label[:15] + "…"
            slide.text(label, x, y, col_width, 0.2, size=13, fill=BLUE, bold=True, margin=0,
                       name="Evidence label")
            slide.text(path, x, y + 0.24, col_width, 0.42, size=10, fill=MUTED, margin=0,
                       name="Evidence path")
            y += 0.72


RENDERERS = {
    "title": render_title,
    "takeaway": render_takeaway,
    "text": render_text,
    "flow": render_flow,
    "timeline": render_timeline,
    "chart": render_chart,
    "compare": render_compare,
    "cards": render_cards,
    "table": render_table,
    "section": render_section,
    "evidence": render_evidence,
}


def md_clean(value: str) -> str:
    """Remove the small amount of Markdown used by the handoff file."""

    value = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    return value.strip()


def parse_md_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows: list[list[str]] = []
    for line in lines:
        if not line.strip().startswith("|"):
            continue
        cells = [md_clean(cell.strip()) for cell in line.strip().strip("|").split("|")]
        if not cells or all(re.fullmatch(r"[-: ]+", cell or "-") for cell in cells):
            continue
        rows.append(cells)
    return (rows[0], rows[1:]) if rows else ([], [])


def parse_attempt_rows(repo_root: Path) -> list[dict[str, Any]]:
    """Extract the compact attempt ledger for appendix slides.

    The appendix intentionally derives from the ledger rather than reproducing
    prose in the content handoff.  It preserves delayed attempts and their
    result scope, including A24's simulation validation range.
    """

    ledger = repo_root / "attempts.md"
    if not ledger.exists():
        return []
    rows: list[dict[str, Any]] = []
    compact_changes = {
        "A01": "按验证集选 alignment checkpoint", "A02": "质量邻近 batch", "A03": "关闭分子图扰动",
        "A04": "自然候选 CE(loss)", "A05": "batch 128→256", "A06": "Morgan 指纹 MLP",
        "A07": "母离子—碎片 m/z 残差", "A08": "谱图 Q/K 归一化", "A09": "GINE Morgan 残差",
        "A10": "结构相似自然负例", "A11": "注意力汇聚", "A12": "候选交叉熵权重×2",
        "A13": "加合物 FiLM", "A14": "分子全局上下文", "A15": "按头注意力门控",
        "A16": "辅助谱图预测", "A17": "自然负例 16→32", "A18": "余弦周期 100→30",
        "A19": "关闭图扰动", "A20": "谱图监督对比预训练", "A21": "候选归一化校正",
        "A22": "模型分数混合负例", "A23": "五轮权重均值", "A24": "simulation专项",
        "A25": "逐层独立初始化", "A26": "加合物 + CE", "A27": "正例相对分数负例",
        "A28": "两阶段难负例采样", "A29": "成对sigmoid损失", "A30": "同步键遮盖",
        "A31": "权重续训对照", "A32": "固定教师蒸馏",
    }
    pattern = re.compile(r"\[(A\d+)\](?:\([^)]*\))?")
    for line in ledger.read_text(encoding="utf-8").splitlines():
        if not line.lstrip().startswith("-") or "[A" not in line:
            continue
        match = pattern.search(line)
        if not match:
            continue
        aid = match.group(1)
        raw_parts = [md_clean(part) for part in line.split("｜")]
        # Ledger shape is checkbox/id | change | status | result.  Keep the
        # parser tolerant of a missing link or a future extra field.
        change = raw_parts[1] if len(raw_parts) > 1 else ""
        status = raw_parts[2] if len(raw_parts) > 2 else ""
        result = raw_parts[3] if len(raw_parts) > 3 else "暂无最终结果"
        top_match = re.search(r"Top-1\s*([0-9.]+)%", result)
        mrr_match = re.search(r"MRR\s*([0-9.]+)", result)
        if aid in {"A11", "A15", "A25", "A27", "A28"}:
            decision = "延后未训练"
        elif aid in {"A24", "A32"}:
            decision = "未晋升"
        elif "已晋升" in status:
            decision = "晋升"
        elif "未晋升" in status or "未晋升" in result or "整体退步" in status or "整体退步" in result:
            decision = "未晋升"
        elif "延后" in status or "暂无最终结果" in result:
            decision = "延后未训练"
        else:
            decision = "未晋升"
        rows.append({
            "编号": aid,
            "核心改动": compact_changes.get(aid, change),
            "原始改动": change,
            "Top-1%": f"{top_match.group(1)}%" if top_match else "—",
            "MRR": mrr_match.group(1) if mrr_match else "—",
            "决定/范围": decision,
            "原始状态": status,
            "原始结果": result,
            "highlight": decision == "晋升",
        })
    return rows


def attempt_notes(rows: list[dict[str, Any]], extra: str = "") -> str:
    lines = ["来源：attempts.md"]
    for row in rows:
        raw = as_text(row.get("原始改动", "")).strip()
        if raw:
            lines.append(f"{row.get('编号', '')}：{raw}")
    if extra.strip():
        lines.append(extra.strip())
    return "\n".join(lines)


def source_paths(text: str) -> list[dict[str, str]]:
    """Collect paths mentioned in source lines for notes and the final slide."""

    paths: list[dict[str, str]] = []
    seen: set[str] = set()
    # Include both repository-relative artifacts and the external storage root.
    pattern = re.compile(
        r"(?:/data1/zyl/SpecEmbedding/[A-Za-z0-9_./-]+|"
        r"(?:docs|analysis|audits|evaluations|paper|reproducibility|attempts\.md|attempt_[0-9]+\.md)[A-Za-z0-9_./-]*)"
    )
    for line in text.splitlines():
        if not any(key in line for key in ("来源", "source", "证据", "工件", "报告")):
            continue
        for match in pattern.finditer(line):
            raw = match.group(0).rstrip(".,;:，。；）)")
            if raw not in seen:
                seen.add(raw)
                paths.append({"label": md_clean(line[:36]) or "证据", "path": raw})
    return paths


def structured_markdown(path: Path, text: str) -> dict[str, Any]:
    """Turn the agreed Markdown handoff into a visual slide specification."""

    title_match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    deck_title = md_clean(title_match.group(1)) if title_match else "SpecEmbedding 组会汇报"
    blocks = re.split(r"^##\s+", text, flags=re.MULTILINE)
    raw_sections: list[tuple[str, list[str]]] = []
    for block in blocks[1:]:
        lines = [line.rstrip() for line in block.splitlines()]
        if not lines:
            continue
        heading = md_clean(lines[0])
        body = [line.strip() for line in lines[1:] if line.strip() and not line.strip().startswith("---")]
        raw_sections.append((heading, body))

    attempt_rows = parse_attempt_rows(path.parents[3])
    slides: list[dict[str, Any]] = []
    all_source = source_paths(text)
    for heading, body in raw_sections:
        num_match = re.match(r"^(\d{2})\s+", heading)
        num = num_match.group(1) if num_match else ""
        clean_body = [md_clean(re.sub(r"^[-*]\s+", "", line)) for line in body if not line.startswith("|")]
        notes = "\n".join(line for line in clean_body if line.startswith(("来源", "谨慎结论", "边界", "结论")))
        evidence = source_paths("\n".join(body))
        if "最早发现输入重叠" in heading:
            slides.append({"type": "timeline", "title": "最早发现输入重叠，先修复验证选优", "kicker": "2026年7月审计",
                           "events": [{"when": "发现", "title": "6 条 train–val", "body": "完全输入重复，标签不同"},
                                      {"when": "7/12", "title": "overlap-clean", "body": "排除 6 条 val；重训 alignment"},
                                      {"when": "后续", "title": "test 保持完整", "body": "另做剔除 3 条敏感性"},
                                      {"when": "边界", "title": "风险分开审计", "body": "不与 9 月表示捷径混同"}],
                           "conclusion": "输入重叠修复与后续分子表示修复是两条独立证据链。",
                           "notes": notes, "evidence": evidence})
        elif num == "01":
            subtitle = next((line.replace("副标题：", "").strip() for line in body if line.startswith("副标题：")), "")
            date = next((line.replace("组会汇报｜", "").strip() for line in body if line.startswith("组会汇报｜")), "2026年9月16日")
            slides.append({"type": "title", "title": clean_body[0] if clean_body else heading,
                           "subtitle": subtitle or "从数据捷径修复，到可信协议下的模型优化",
                           "eyebrow": "SPECEMBEDDING · 组会汇报", "date": date,
                           "notes": notes, "evidence": evidence})
        elif num == "02":
            bullets = ["修复候选表示捷径，重建图与缓存审计。",
                       "完整 Mass 验证 Top-1：5.40% → 17.34%。",
                       "建立完整测试与测量条件分组报告。",
                       "未解：前列提升常伴随深层排名退步。"]
            slides.append({"type": "takeaway", "title": "可信评价已建立，排名取舍仍待解决",
                           "statement": "评价可信度已重建，模型能力仍受排名取舍约束",
                           "body": bullets[:4],
                           "cards": [{"value": "17.34%", "label": "A12 Mass Top-1"},
                                     {"value": "A12", "label": "当前整体基线"},
                                     {"value": "A32", "label": "蒸馏未晋升"}],
                           "side": ["A12 按多指标规则保留；单项 Top-1 冠军不等于整体晋升。",
                                    "尚未建立 SOTA、显著性或端到端稳定性结论。"],
                           "notes": notes, "evidence": evidence})
        elif num == "03":
            events = []
            for line in clean_body:
                match = re.match(r"(\d)\s+(.+?)[：:](.*)", line)
                if match:
                    events.append({"when": match.group(1), "title": match.group(2), "body": match.group(3)})
            slides.append({"type": "timeline", "title": heading[3:], "kicker": "阶段推进",
                           "events": events, "conclusion": "每次模型改动都绑定 fresh parent 与可核验工件。",
                           "notes": notes, "evidence": evidence})
        elif num == "04":
            slides.append({"type": "flow", "title": heading[3:], "kicker": "问题定性",
                           "steps": [{"title": "同一结构", "body": "苯：C1=CC=CC=C1 / c1ccccc1"},
                                     {"title": "旧图构造", "body": "sanitize=False 保留芳香性与键特征"},
                                     {"title": "标签捷径", "body": "候选写法与真值身份形成可识别差异"}],
                           "bottom": "已证实表示捷径存在；尚未量化旧模型实际利用程度。",
                           "notes": notes, "evidence": evidence})
        elif num == "05":
            chart = {"type": "chart", "title": heading[3:], "kicker": "格式规则审计",
                     "categories": ["Mass", "Formula-conditioned"],
                     "series": [{"name": "旧 v1", "values": [15.35, 64.42], "color": RED},
                                {"name": "v1.5", "values": [0.61, 3.36], "color": CYAN},
                                {"name": "随机期望", "values": [0.40, 3.17], "color": GOLD}],
                     "value_format": "percent",
                     "caption": "不看谱图、不训练；完整候选池内的规则命中期望。",
                     "notes": notes, "evidence": evidence}
            slides.append(chart)
        elif "补充页" in heading:
            slides.append({"type": "cards", "title": "历史预训练缓存存在独立身份重叠风险", "kicker": "风险边界",
                           "cards": [{"title": "GNPS ↔ val", "body": "1,043 个二维身份\n12,089 条 query"},
                                     {"title": "GNPS ↔ test", "body": "863 个二维身份\n10,332 条 query"},
                                     {"title": "本阶段处理", "body": "旧权重缺输入/config 指纹\n不进入正式优化"}],
                           "bottom": "这是同结构覆盖，不是同谱图；不能仅凭缓存交集证明历史 checkpoint 确实使用过这些样本。",
                           "notes": notes, "evidence": evidence})
        elif num == "06":
            slides.append({"type": "compare", "title": heading[3:], "kicker": "协议断点",
                           "panels": [{"title": "旧 v1", "rows": [{"label": "Mass Base Top-1", "value": "47.46%"},
                                                                         {"label": "候选缓存", "value": "top-40"},
                                                                         {"label": "训练监督", "value": "正例 forcing"}],
                                       "note": "历史不兼容口径"},
                                      {"title": "v1.5 r4", "rows": [{"label": "Mass Base Top-1", "value": "5.70%"},
                                                                         {"label": "候选池", "value": "top-256"},
                                                                         {"label": "训练监督", "value": "全部 split 无 forcing"}],
                                       "note": "修复后重新建立基线"}],
                           "notes": notes, "evidence": evidence})
        elif num == "07":
            cards = []
            for line in clean_body:
                if "：" in line:
                    label, detail = line.split("：", 1)
                    if label in {"输入", "编码", "工件", "核验"}:
                        cards.append({"title": label, "body": detail})
            slides.append({"type": "cards", "title": heading[3:], "kicker": "修复闭环", "cards": cards,
                           "notes": notes, "evidence": evidence})
        elif num == "08":
            cards = []
            for label in ("数据卡", "全量训练", "验证checkpoint", "晋升", "边界"):
                line = next((v for v in clean_body if v.startswith(label + "：")), "")
                if line:
                    cards.append({"title": label, "body": line.split("：", 1)[1]})
            slides.append({"type": "cards", "title": heading[3:], "kicker": "可比较协议", "cards": cards,
                           "bottom": "test 冻结后才评价；不以测试分组成绩选设置。", "notes": notes, "evidence": evidence})
        elif num == "09":
            slides.append({"type": "flow", "title": heading[3:], "kicker": "当前基线",
                           "steps": [{"title": "谱图塔", "body": "峰序列 → Transformer → 512维"},
                                     {"title": "分子塔", "body": "分子图 → GINE → 512维"},
                                     {"title": "对齐", "body": "归一化向量 cosine 相似度"},
                                     {"title": "监督", "body": "多正例 InfoNCE + λ × 自然候选 CE(loss)"}],
                           "bottom": "A12：λ=2、最多16个自然负身份、batch128；保持双塔边界。",
                           "notes": notes, "evidence": evidence})
        elif num == "10":
            slides.append({"type": "chart", "title": heading[3:], "kicker": "验证集 Top-1",
                           "categories": ["r4", "A02", "A04", "A12"],
                           "series": [{"name": "Mass Top-1", "values": [5.40, 7.57, 17.14, 17.34], "color": CYAN}],
                           "value_format": "percent", "caption": "MRR：0.1402 → 0.1816 → 0.2867 → 0.2925",
                           "notes": notes, "evidence": evidence})
        elif num == "11":
            rows = [["Top-1", "17.1446%", "17.3351%"], ["Top-5", "39.7930%", "40.7301%"],
                    ["Top-10", "53.0762%", "55.6557%"], ["Top-20", "66.7611%", "67.5900%"],
                    ["MRR", "0.286678", "0.292534"]]
            slides.append({"type": "table", "title": heading[3:], "kicker": "A12 选优依据",
                           "columns": ["指标", "A04 fresh", "A12 epoch22"], "rows": rows,
                           "caption": "Top-1 单项提升未越过 0.2pp；深层指标与 MRR 同向改善，满足晋升规则。",
                           "notes": notes, "evidence": evidence})
        elif num == "12":
            rows = []
            for line in clean_body:
                match = re.match(r"(A\d+)\s*(.+?)：\s*([+−-][0-9.]+)\s*/\s*([+−-][0-9.]+)\s*/\s*(.*)", line)
                if match:
                    rows.append([match.group(1) + " " + match.group(2), match.group(3), match.group(4), match.group(5)])
            slides.append({"type": "table", "title": heading[3:], "kicker": "fresh A12 对照",
                           "columns": ["尝试", "Top-1变化(pp)", "Top-20变化(pp)", "判断"], "rows": rows,
                           "caption": "局部收益不能替代整体晋升标准；深层排名取舍仍是主问题。",
                           "notes": notes, "evidence": evidence})
        elif num == "13":
            slides.append({"type": "compare", "title": heading[3:], "kicker": "A24 专项",
                           "panels": [{"title": "同子集 A12", "rows": [{"label": "验证 Top-1", "value": "13.8877%"}, {"label": "验证 MRR", "value": ".246321"}, {"label": "范围", "value": "9,728 sim"}]},
                                      {"title": "A24 专门化", "rows": [{"label": "验证 Top-1", "value": "13.5999%"}, {"label": "验证 MRR", "value": ".237874"}, {"label": "范围", "value": "9,728 sim"}], "note": "五项均退步"}],
                           "notes": notes, "evidence": evidence})
        elif num == "14":
            rows = [["完整", "17,556", "15.53 / 37.76 / 65.14", "12.81 / 29.78 / 55.63"],
                    ["simulation=True", "9,954", "12.91 / 34.60 / 61.54", "8.36 / 26.86 / 53.44"],
                    ["simulation=False", "7,602", "18.96 / 41.91 / 69.85", "18.64 / 33.61 / 58.51"]]
            slides.append({"type": "table", "title": heading[3:], "kicker": "A12 固定 checkpoint",
                           "columns": ["分组", "N", "Mass R@1/5/20", "Formula R@1/5/20"], "rows": rows,
                           "caption": "完整 MRR：Mass .271393；Formula .220594。两类 query 均有有效结果。",
                           "notes": notes, "evidence": evidence})
        elif num == "15":
            rows = [["完整", "+1.1734", "+.1424", "Mass收益更明确"],
                    ["simulation", "+.9544", "+.4621", "两池均改善"],
                    ["补集", "+1.4601", "−.2762", "Formula补集退步"]]
            slides.append({"type": "table", "title": heading[3:], "kicker": "A26 − A12 测试描述",
                           "columns": ["分组", "Mass ΔTop-1(pp)", "Formula ΔTop-1(pp)", "边界"], "rows": rows,
                           "caption": "验证集已决定不晋升；测试描述不反向改变决定，也不能分离 CE 与 adduct 因果。",
                           "notes": notes, "evidence": evidence})
        elif num == "16":
            slides.append({"type": "chart", "title": heading[3:], "kicker": "C1 固定分数诊断",
                           "categories": ["A12", "A22", "固定均值"],
                           "series": [{"name": "验证 Top-1", "values": [17.3351, 18.9260, 21.2840], "color": CYAN}],
                           "value_format": "percent", "caption": "MRR：.292534 / .292857 / .325042；双模型互补，不等于单模型晋升。",
                           "notes": notes, "evidence": evidence})
        elif num == "17":
            rows = [["fresh A12", "17.3351%", "40.7352%", "55.6557%", "67.6106%", ".292489"],
                    ["A31 续训控制", "16.7173%", "40.0813%", "53.4315%", "65.9527%", ".284007"],
                    ["A32 教师 KL", "17.4638%", "40.4726%", "54.3325%", "66.9721%", ".292043"]]
            slides.append({"type": "table", "title": heading[3:], "kicker": "验证集选优",
                           "columns": ["模型", "Top-1", "Top-5", "Top-10", "Top-20", "MRR"], "rows": rows,
                           "caption": "A32 相对 A31 五项改善；相对 fresh A12 深层退步，验证审计完成但未晋升。分组测试尚无完成汇总。",
                           "notes": notes, "evidence": evidence})
        elif num == "18":
            cards = []
            for line in clean_body:
                if "：" in line and line.split("：", 1)[0] in {"资源", "缓存", "证据"}:
                    label, detail = line.split("：", 1)
                    cards.append({"title": label, "body": detail})
            slides.append({"type": "cards", "title": heading[3:], "kicker": "可复用体系", "cards": cards,
                           "bottom": "静态检查通过只证明实现可用，不等同于模型收益。", "notes": notes, "evidence": evidence})
        elif num == "19":
            tests = [{"title": "D2", "body": "复用 A12/A22 教师与 A31/A32 验证分数；不新 forward、不读 test。"},
                     {"title": "检验 1", "body": "比较 A32 对教师的完整候选 KL：均值/中位数是否同时优于 A12？"},
                     {"title": "检验 2", "body": "按教师与 A12 命中/未命中四组，统计学生获得与丢失。"},
                     {"title": "决策", "body": "先解释泛化与排名取舍，再决定是否继续加大 KL。"}]
            slides.append({"type": "flow", "title": heading[3:], "kicker": "下一步",
                           "steps": tests[:4] or [{"title": "D2", "body": "复用教师验证分数，先做只读诊断"}],
                           "bottom": "没有证据时延后，不机械增加 attempt。", "notes": notes, "evidence": evidence})
        elif num == "20":
            bullets = [v for v in clean_body if not v.startswith(("讨论：", "边界："))]
            slides.append({"type": "takeaway", "title": heading[3:], "kicker": "收束",
                           "statement": "从不可比的旧高分，转向可追溯、可证伪的优化闭环",
                           "body": bullets[:3], "side": [v for v in clean_body if v.startswith(("讨论：", "边界："))],
                           "notes": notes, "evidence": evidence})
        elif num == "21" and attempt_rows:
            subset = [r for r in attempt_rows if 1 <= int(r["编号"][1:]) <= 10]
            slides.append({"type": "table", "title": "附录：A01–A10", "kicker": "尝试登记（原表提取）",
                           "columns": ["编号", "核心改动", "Top-1%", "MRR", "决定/范围"], "rows": subset,
                           "column_weights": [0.8, 4.0, 1.1, 0.9, 2.0], "caption": "灰/橙标识保留未晋升或范围限定；不删除失败尝试。",
                           "notes": attempt_notes(subset, notes), "evidence": [{"label": "尝试登记", "path": "attempts.md"}]})
        elif num == "22" and attempt_rows:
            subset = [r for r in attempt_rows if 11 <= int(r["编号"][1:]) <= 22]
            slides.append({"type": "table", "title": "附录：A11–A22", "kicker": "尝试登记（原表提取）",
                           "columns": ["编号", "核心改动", "Top-1%", "MRR", "决定/范围"], "rows": subset,
                           "column_weights": [0.8, 4.0, 1.1, 0.9, 2.0], "caption": "A11/A15 延后；A12 已晋升；A17–A22 保留原始结果与状态。",
                           "notes": attempt_notes(subset, notes), "evidence": [{"label": "尝试登记", "path": "attempts.md"}]})
        elif num == "23" and attempt_rows:
            subset = [r for r in attempt_rows if 23 <= int(r["编号"][1:]) <= 32]
            slides.append({"type": "table", "title": "附录：A23–A32", "kicker": "尝试登记（原表提取）",
                           "columns": ["编号", "核心改动", "Top-1%", "MRR", "决定/范围"], "rows": subset,
                           "column_weights": [0.8, 4.0, 1.1, 0.9, 2.0], "caption": "A24 为 sim 验证 9,728；A32 验证完成未晋升，分组测试截至快照尚无汇总。",
                           "notes": attempt_notes(subset, notes), "evidence": [{"label": "尝试登记", "path": "attempts.md"}]})
        else:
            # Generic fallback for a future handoff section.
            slides.append({"type": "text", "title": heading, "body": clean_body[:8], "notes": notes, "evidence": evidence})
    if not slides:
        slides = [{"type": "text", "title": "内容摘要", "body": [md_clean(p) for p in re.split(r"\n\s*\n", text) if p.strip()][:8]}]
    return {"meta": {"title": deck_title, "section": "SpecEmbedding · 组会"}, "slides": slides, "evidence": all_source}


def parse_markdown(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    # Prefer a fenced JSON deck when the content handoff includes one.
    for match in re.finditer(r"```(?:json|deck)\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict) and isinstance(parsed.get("slides"), list):
                return parsed
        except json.JSONDecodeError:
            continue
    return structured_markdown(path, text)


def load_content(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = parse_markdown(path)
    if not isinstance(data, dict) or not isinstance(data.get("slides"), list):
        raise ValueError("content must be an object with a slides array")
    data.setdefault("meta", {})
    data["meta"].setdefault("title", "SpecEmbedding 组会汇报")
    return data


def collect_evidence(data: dict[str, Any]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(label: str, path: Any) -> None:
        raw = as_text(path).strip()
        if raw and raw not in seen:
            seen.add(raw)
            found.append({"label": label or "证据", "path": raw})

    for item in data.get("evidence", []) or []:
        if isinstance(item, dict):
            add(as_text(item.get("label", "证据")), item.get("path", ""))
        else:
            add("证据", item)
    for slide in data.get("slides", []):
        for item in slide.get("evidence", []) or []:
            if isinstance(item, dict):
                add(as_text(item.get("label", "证据")), item.get("path", ""))
            else:
                add(as_text(slide.get("title", "证据")), item)
    return found


def normalise_data(data: dict[str, Any]) -> dict[str, Any]:
    slides = list(data.get("slides", []))
    # Keep one final evidence slide for auditability.  A supplied evidence slide
    # is enriched rather than duplicated.
    evidence = collect_evidence(data)
    evidence_indices = [i for i, s in enumerate(slides) if s.get("type") == "evidence"]
    if evidence_indices:
        slides[evidence_indices[-1]].setdefault("items", evidence)
        if not slides[evidence_indices[-1]].get("items"):
            slides[evidence_indices[-1]]["items"] = evidence
    elif evidence:
        slides.append({"type": "evidence", "title": "证据入口与边界", "items": evidence})
    if not slides:
        raise ValueError("slides cannot be empty")
    data["slides"] = slides
    return data


def content_type_xml(slide_count: int, notes: bool = True) -> str:
    entries = [
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '<Default Extension="xml" ContentType="application/xml"/>',
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
        '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
        '<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>',
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
        '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
    ]
    for i in range(1, slide_count + 1):
        entries.append(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>')
        if notes:
            entries.append(f'<Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>')
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">' + "".join(entries) + "</Types>"


def rels_xml(relationships: Iterable[tuple[str, str, str]]) -> str:
    relationships = list(relationships)
    ids = [rid for rid, _typ, _target in relationships]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate relationship ids: {ids}")
    return '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="' + NS_REL + '">' + "".join(
        f'<Relationship Id="{esc(rid)}" Type="{esc(typ)}" Target="{esc(target)}"/>' for rid, typ, target in relationships
    ) + "</Relationships>"


def presentation_xml(slide_count: int) -> str:
    # rId2 is slide1; reserve the first id after the slide list for the notes
    # master.  The id must be dynamic because the deck may grow beyond 26
    # pages while the supplementary appendix is being reviewed.
    notes_rid = slide_count + 2
    sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{1 + i}"/>' for i in range(1, slide_count + 1))
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:presentation xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}" showSpecialPlsOnTitleSld="0">'
        '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
        f'<p:notesMasterIdLst><p:notesMasterId r:id="rId{notes_rid}"/></p:notesMasterIdLst>'
        f'<p:sldIdLst>{sld_ids}</p:sldIdLst><p:sldSz cx="12192000" cy="6858000"/>'
        '<p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle>'
        '<a:defPPr><a:defRPr lang="zh-CN"/></a:defPPr><a:lvl1pPr algn="l"><a:defRPr sz="1800">'
        f'<a:solidFill><a:srgbClr val="{INK}"/></a:solidFill>{_font_attrs()}</a:defRPr></a:lvl1pPr>'
        '</p:defaultTextStyle></p:presentation>'
    )


def master_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldMaster xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}">'
        '<p:cSld><p:bg><p:bgRef idx="1001"><a:schemeClr val="bg1"/></p:bgRef></p:bg>'
        '<p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>'
        '<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        '<p:hf hdr="0" dt="0" ftr="0" sldNum="0"/><p:txStyles><p:titleStyle><a:lvl1pPr><a:defRPr sz="2800"/></a:lvl1pPr></p:titleStyle><p:bodyStyle><a:lvl1pPr><a:defRPr sz="1800"/></a:lvl1pPr></p:bodyStyle><p:otherStyle><a:defPPr><a:defRPr/></a:defPPr></p:otherStyle></p:txStyles>'
        '</p:sldMaster>'
    )


def layout_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:sldLayout xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}" type="blank" preserve="1">'
        '<p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>'
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>'
    )


def theme_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<a:theme xmlns:a="{NS_A}" name="SpecEmbedding Meeting">'
        '<a:themeElements><a:clrScheme name="SpecEmbedding Colors">'
        f'<a:dk1><a:srgbClr val="000000"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="{NAVY}"/></a:dk2><a:lt2><a:srgbClr val="EAF5F7"/></a:lt2>'
        f'<a:accent1><a:srgbClr val="{CYAN}"/></a:accent1><a:accent2><a:srgbClr val="{BLUE}"/></a:accent2><a:accent3><a:srgbClr val="{TEAL}"/></a:accent3><a:accent4><a:srgbClr val="{GOLD}"/></a:accent4><a:accent5><a:srgbClr val="{RED}"/></a:accent5><a:accent6><a:srgbClr val="{MUTED}"/></a:accent6><a:hlink><a:srgbClr val="216C8C"/></a:hlink><a:folHlink><a:srgbClr val="00A7B5"/></a:folHlink>'
        '</a:clrScheme><a:fontScheme name="Noto Sans CJK SC"><a:majorFont>'
        f'<a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:majorFont><a:minorFont>'
        f'<a:latin typeface="{FONT}"/><a:ea typeface="{FONT}"/><a:cs typeface="{FONT}"/></a:minorFont></a:fontScheme>'
        '<a:fmtScheme name="Office"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst>'
        '<a:lnStyleLst><a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:prstDash val="solid"/></a:ln></a:lnStyleLst>'
        '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst>'
        '</a:fmtScheme></a:themeElements></a:theme>'
    )


def notes_master_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<p:notesMaster xmlns:a="{NS_A}" xmlns:r="{NS_R}" xmlns:p="{NS_P}"><p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        '</p:spTree></p:cSld><p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/></p:notesMaster>'
    )


def core_xml(title: str) -> str:
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:dcmitype="http://purl.org/dc/dcmitype/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{esc(title)}</dc:title><dc:creator>SpecEmbedding</dc:creator><cp:lastModifiedBy>SpecEmbedding</cp:lastModifiedBy>'
        f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created><dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>'
        '</cp:coreProperties>'
    )


def app_xml(slide_count: int) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
        'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
        '<Application>SpecEmbedding meeting deck generator</Application><PresentationFormat>On-screen Show (16:9)</PresentationFormat>'
        f'<Slides>{slide_count}</Slides><Notes>0</Notes></Properties>'
    )


def write_pptx(data: dict[str, Any], output: Path) -> dict[str, Any]:
    slides = data["slides"]
    meta = data.get("meta", {})
    title = as_text(meta.get("title", "SpecEmbedding 组会汇报"))
    total = len(slides)
    slide_xmls: list[str] = []
    notes_xmls: list[str] = []
    validations: list[dict[str, Any]] = []
    for idx, raw in enumerate(slides, start=1):
        slide_data = dict(raw)
        kind = as_text(slide_data.get("type", "text")).lower()
        if kind not in RENDERERS:
            raise ValueError(f"unsupported slide type {kind!r} on slide {idx}")
        builder = SlideBuilder(idx, total, section=as_text(meta.get("section", "组会汇报")))
        RENDERERS[kind](builder, slide_data)
        evidence = slide_data.get("evidence", []) or []
        note_lines = [as_text(slide_data.get("notes", "")).strip()]
        if evidence:
            note_lines.append("证据路径：")
            for item in evidence:
                note_lines.append(as_text(item.get("path", "")) if isinstance(item, dict) else as_text(item))
        note_lines = [line for line in note_lines if line]
        notes_xmls.append(notes_xml("\n".join(note_lines), idx))
        slide_xmls.append(builder.slide_xml("\n".join(note_lines)))
        validations.append({"slide": idx, "title": as_text(slide_data.get("title", "")), "type": kind,
                            "text_boxes": builder.text_boxes,
                            "overflow_boxes": [b["name"] for b in builder.text_boxes if b["overflow"]]})

    output.parent.mkdir(parents=True, exist_ok=True)
    notes_rid = total + 2
    theme_rid = total + 3
    pres_rels: list[tuple[str, str, str]] = [
        ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "slideMasters/slideMaster1.xml"),
        (f"rId{notes_rid}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster", "notesMasters/notesMaster1.xml"),
        (f"rId{theme_rid}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "theme/theme1.xml"),
    ]
    for idx in range(1, total + 1):
        pres_rels.append((f"rId{1 + idx}", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide", f"slides/slide{idx}.xml"))

    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        # The mimetype part is conventional and makes the package identifiable
        # to both Impress and Office tooling, even though this is a PPTX.
        archive.writestr("[Content_Types].xml", content_type_xml(total))
        archive.writestr("_rels/.rels", rels_xml([
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument", "ppt/presentation.xml"),
            ("rId2", "http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties", "docProps/core.xml"),
            ("rId3", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties", "docProps/app.xml"),
        ]))
        archive.writestr("ppt/presentation.xml", presentation_xml(total))
        archive.writestr("ppt/_rels/presentation.xml.rels", rels_xml(pres_rels))
        archive.writestr("ppt/slideMasters/slideMaster1.xml", master_xml())
        archive.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels", rels_xml([
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml"),
            ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "../theme/theme1.xml"),
        ]))
        archive.writestr("ppt/slideLayouts/slideLayout1.xml", layout_xml())
        archive.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels", rels_xml([
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster", "../slideMasters/slideMaster1.xml"),
        ]))
        archive.writestr("ppt/theme/theme1.xml", theme_xml())
        archive.writestr("ppt/notesMasters/notesMaster1.xml", notes_master_xml())
        archive.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels", rels_xml([
            ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme", "../theme/theme1.xml"),
        ]))
        for idx, (slide, note) in enumerate(zip(slide_xmls, notes_xmls), start=1):
            archive.writestr(f"ppt/slides/slide{idx}.xml", slide)
            archive.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", rels_xml([
                ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout", "../slideLayouts/slideLayout1.xml"),
                ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide", f"../notesSlides/notesSlide{idx}.xml"),
            ]))
            archive.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", note)
            archive.writestr(f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels", rels_xml([
                ("rId1", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster", "../notesMasters/notesMaster1.xml"),
                ("rId2", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide", f"../slides/slide{idx}.xml"),
            ]))
        archive.writestr("docProps/core.xml", core_xml(title))
        archive.writestr("docProps/app.xml", app_xml(total))
    return {"slide_count": total, "slides": validations}


def convert_pdf(pptx: Path, out_dir: Path) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="specembedding-lo-profile-", dir="/tmp"))
    try:
        uri = profile.as_uri()
        proc = subprocess.run(
            ["libreoffice", "--headless", f"-env:UserInstallation={uri}", "--convert-to", "pdf:impress_pdf_Export",
             "--outdir", str(out_dir), str(pptx)],
            check=False, capture_output=True, text=True,
        )
        pdf = out_dir / f"{pptx.stem}.pdf"
        if proc.returncode != 0 or not pdf.exists():
            raise RuntimeError(f"LibreOffice PDF conversion failed ({proc.returncode}): {proc.stderr[-1200:]} {proc.stdout[-1200:]}")
        return pdf, (proc.stdout + proc.stderr).strip()
    finally:
        shutil.rmtree(profile, ignore_errors=True)


def render_preview(pdf: Path, preview_dir: Path) -> dict[str, Any]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
    pages_match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    pages = int(pages_match.group(1)) if pages_match else None
    # Three pages give a quick visual smoke check without creating a large
    # artifact.  All objects remain editable in the PPTX itself.
    last = min(pages or 1, 3)
    proc = subprocess.run(["pdftoppm", "-png", "-r", "100", "-f", "1", "-l", str(last), str(pdf), str(preview_dir / "slide")],
                          check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"pdftoppm failed: {proc.stderr[-1200:]}")
    return {"pdf_pages": pages, "preview_pages": sorted(p.name for p in preview_dir.glob("*.png"))}


def validate_package(pptx: Path, pdf: Path | None, layout: dict[str, Any], expected_min: int, expected_max: int) -> dict[str, Any]:
    with zipfile.ZipFile(pptx) as archive:
        bad = archive.testzip()
        xml_errors: list[str] = []
        for name in archive.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                try:
                    ElementTree.fromstring(archive.read(name))
                except ElementTree.ParseError as exc:
                    xml_errors.append(f"{name}: {exc}")
        relationship_ok = False
        try:
            pres_root = ElementTree.fromstring(archive.read("ppt/presentation.xml"))
            rel_root = ElementTree.fromstring(archive.read("ppt/_rels/presentation.xml.rels"))
            rel_targets = {node.attrib.get("Id"): node.attrib.get("Target", "") for node in rel_root}
            ns = {"p": NS_P, "r": NS_R}
            sld_nodes = pres_root.findall("p:sldIdLst/p:sldId", ns)
            targets = [rel_targets.get(node.attrib.get(f"{{{NS_R}}}id"), "") for node in sld_nodes]
            relationship_ok = targets == [f"slides/slide{i}.xml" for i in range(1, len(sld_nodes) + 1)]
            notes_rid = f"rId{len(sld_nodes) + 2}"
            relationship_ok = relationship_ok and rel_targets.get(notes_rid) == "notesMasters/notesMaster1.xml"
        except (KeyError, ElementTree.ParseError):
            relationship_ok = False
    slides = int(layout["slide_count"])
    pages = None
    if pdf and pdf.exists():
        info = subprocess.run(["pdfinfo", str(pdf)], check=True, capture_output=True, text=True).stdout
        match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
        pages = int(match.group(1)) if match else None
    overflow = [
        {"slide": slide["slide"], "title": slide["title"], "boxes": slide["overflow_boxes"]}
        for slide in layout["slides"] if slide["overflow_boxes"]
    ]
    return {
        "pptx_zip_ok": bad is None,
        "xml_ok": not xml_errors,
        "xml_errors": xml_errors,
        "relationship_order_ok": relationship_ok,
        "slide_count": slides,
        "pdf_pages": pages,
        "page_count_in_range": expected_min <= slides <= expected_max,
        "expected_range": [expected_min, expected_max],
        "overflow_boxes": overflow,
        "overflow_ok": not overflow,
        "editable_objects": "native text, shape, connector and bar objects",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", required=True, type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--basename", default="specembedding_meeting_2026-09-16")
    parser.add_argument("--min-slides", type=int, default=18)
    parser.add_argument("--max-slides", type=int, default=26)
    args = parser.parse_args()

    data = normalise_data(load_content(args.content))
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pptx = out_dir / f"{args.basename}.pptx"
    pdf_dir = out_dir
    layout = write_pptx(data, pptx)
    pdf, lo_log = convert_pdf(pptx, pdf_dir)
    preview = render_preview(pdf, out_dir / "preview")
    validation = validate_package(pptx, pdf, layout, args.min_slides, args.max_slides)
    validation.update({"content": str(args.content.resolve()), "content_sha256": hashlib.sha256(args.content.read_bytes()).hexdigest(),
                       "libreoffice": lo_log, "preview": preview})
    (out_dir / "validation.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "layout_manifest.json").write_text(json.dumps(layout, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"pptx": str(pptx), "pdf": str(pdf), "validation": str(out_dir / "validation.json"),
                     "slide_count": validation["slide_count"], "pdf_pages": validation["pdf_pages"],
                     "overflow_ok": validation["overflow_ok"]}, ensure_ascii=False))
    return 0 if validation["pptx_zip_ok"] and validation["xml_ok"] and validation["relationship_order_ok"] and validation["overflow_ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
