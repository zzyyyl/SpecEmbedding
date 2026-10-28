#!/usr/bin/env python3
"""Build the editable 2026-10-28 SpecEmbedding meeting deck.

The OOXML package writer is imported from the reviewed 2026-09-16 generator
only after its source digest matches the recorded value.  This file supplies
the current renderer registry directly and never calls the old normaliser.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import posixpath
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
LEGACY_SCRIPT = REPO / "docs/meetings/2026-09-16/build_deck.py"
LEGACY_SHA256 = "74a203be3e9c098826e628162acbed55bab1e52f0f59ffd8e2d78161466d4cbf"
LEGACY_COMMIT = "5f2de01"
MIN_SLIDES = 15
MAX_SLIDES = 15
ALLOWED_TYPES = {
    "title",
    "takeaway",
    "text",
    "flow",
    "timeline",
    "chart",
    "table",
    "compare",
    "cards",
    "diagram",
}


def load_legacy() -> Any:
    digest = hashlib.sha256(LEGACY_SCRIPT.read_bytes()).hexdigest()
    if digest != LEGACY_SHA256:
        raise RuntimeError(
            f"Legacy OOXML helper changed: expected {LEGACY_SHA256}, got {digest}"
        )
    spec = importlib.util.spec_from_file_location(
        "specembedding_meeting_20260916_ooxml", LEGACY_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import OOXML helper: {LEGACY_SCRIPT}")
    sys.dont_write_bytecode = True
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


OLD = load_legacy()
NAVY = OLD.NAVY
BLUE = OLD.BLUE
CYAN = OLD.CYAN
TEAL = OLD.TEAL
INK = OLD.INK
MUTED = OLD.MUTED
GRID = OLD.GRID
PALE = OLD.PALE
PALE_BLUE = OLD.PALE_BLUE
PALE_GOLD = OLD.PALE_GOLD
PALE_RED = OLD.PALE_RED
GOLD = OLD.GOLD
RED = OLD.RED
WHITE = OLD.WHITE
SLIDE_W = OLD.SLIDE_W


def text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def number(value: Any, *, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite: {value!r}")
    return result


def validate_content(data: Any) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("content JSON root must be an object")
    if data.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    meta = data.get("meta")
    slides = data.get("slides")
    if not isinstance(meta, dict) or not isinstance(slides, list):
        raise ValueError("content requires meta object and slides array")
    if len(slides) != MIN_SLIDES:
        raise ValueError(f"expected exactly {MIN_SLIDES} slides, got {len(slides)}")
    if not slides or not isinstance(slides[0], dict) or slides[0].get("type") != "title":
        raise ValueError("the first slide must have type='title'")
    if sum(isinstance(item, dict) and item.get("type") == "title" for item in slides) != 1:
        raise ValueError("the deck must have exactly one title slide")

    cleaned: list[dict[str, Any]] = []
    for index, raw in enumerate(slides, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"slide {index} must be an object")
        slide = dict(raw)
        kind = text(slide.get("type")).lower()
        if kind not in ALLOWED_TYPES:
            raise ValueError(f"unsupported type on slide {index}: {kind!r}")
        if not text(slide.get("title")) and kind != "title":
            raise ValueError(f"slide {index} needs a conclusion-style title")
        evidence = slide.get("evidence", [])
        if not isinstance(evidence, list):
            raise ValueError(f"slide {index} evidence must be an array")
        formatted_evidence: list[dict[str, str]] = []
        for entry in evidence:
            if isinstance(entry, str):
                formatted_evidence.append({"path": entry})
            elif isinstance(entry, dict) and text(entry.get("path")):
                label = text(entry.get("label"), "来源")
                formatted_evidence.append(
                    {"path": f"{label}：{text(entry.get('path'))}"}
                )
            else:
                raise ValueError(
                    f"slide {index} evidence entries require a path"
                )
        slide["evidence"] = formatted_evidence
        cleaned.append(slide)
    data["slides"] = cleaned
    return data


def chrome(slide: Any, title: str, kicker: str = "") -> None:
    slide.rect(0, 0, SLIDE_W, 0.10, fill=CYAN, name="Top accent")
    if kicker:
        slide.text(
            kicker.upper(),
            0.68,
            0.19,
            7.2,
            0.20,
            size=10,
            fill=BLUE,
            bold=True,
            margin=0,
            name="Section label",
        )
    slide.text(
        title,
        0.68,
        0.38,
        12.0,
        0.86,
        size=25,
        fill=NAVY,
        bold=True,
        margin=0,
        name="Conclusion title",
    )
    slide.line(0.68, 7.06, 12.0, 0, line=GRID, width=1)
    slide.text(
        f"{slide.page_num:02d} / {slide.total:02d}",
        11.85,
        7.13,
        0.85,
        0.18,
        size=10,
        fill=MUTED,
        align="r",
        margin=0,
        name="Page number",
    )


def add_points(
    slide: Any,
    items: list[Any],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    size: int = 20,
    accent: str = CYAN,
) -> None:
    items = items if isinstance(items, list) else [items]
    items = [text(item) for item in items if text(item)]
    if not items:
        return
    if len(items) > 5:
        raise ValueError("a text panel may contain at most five short points")
    row_h = h / len(items)
    for idx, item in enumerate(items):
        cy = y + idx * row_h
        slide.circle("", x, cy + 0.11, 0.12, fill=accent, size=8)
        slide.text(
            item,
            x + 0.24,
            cy + 0.02,
            w - 0.24,
            row_h - 0.06,
            size=size,
            fill=INK,
            margin=0,
            name="Key point",
        )


def render_title(slide: Any, data: dict[str, Any]) -> None:
    slide.rect(0, 0, SLIDE_W, 0.11, fill=CYAN, name="Top accent")
    slide.text(
        text(data.get("eyebrow"), "SPECEMBEDDING · 组会汇报"),
        0.78,
        0.72,
        9.6,
        0.30,
        size=13,
        fill=BLUE,
        bold=True,
        margin=0,
        name="Eyebrow",
    )
    title = text(data.get("title"), "SpecEmbedding 阶段进展")
    slide.text(
        title,
        0.76,
        1.38,
        11.8,
        1.42,
        size=35,
        fill=NAVY,
        bold=True,
        margin=0,
        name="Title",
    )
    if data.get("subtitle"):
        slide.text(
            data["subtitle"],
            0.80,
            3.02,
            11.4,
            0.60,
            size=22,
            fill=INK,
            margin=0,
            name="Subtitle",
        )
    slide.line(0.80, 3.88, 2.5, 0, line=CYAN, width=4)
    tags = data.get("tags", [])
    if len(tags) > 4:
        raise ValueError("title slide supports up to four tags")
    if tags:
        gap = 0.18
        width = (11.7 - gap * (len(tags) - 1)) / len(tags)
        for idx, tag in enumerate(tags):
            tag = tag if isinstance(tag, dict) else {"label": tag}
            x = 0.80 + idx * (width + gap)
            slide.rect(
                x,
                4.50,
                width,
                1.10,
                fill=[PALE, PALE_BLUE, PALE_GOLD, "EEF6F0"][idx % 4],
                line=GRID,
                geom="roundRect",
                name="Title tag",
            )
            slide.text(
                text(tag.get("label")),
                x + 0.16,
                4.72,
                width - 0.32,
                0.30,
                size=17,
                fill=BLUE,
                bold=True,
                margin=0,
                name="Tag label",
            )
            if tag.get("detail"):
                slide.text(
                    text(tag["detail"]),
                    x + 0.16,
                    5.08,
                    width - 0.32,
                    0.35,
                    size=16,
                    fill=INK,
                    margin=0,
                    name="Tag detail",
                )
    if data.get("date"):
        slide.text(
            text(data["date"]),
            0.80,
            6.60,
            3.5,
            0.22,
            size=12,
            fill=MUTED,
            margin=0,
            name="Date",
        )
    slide.text(
        f"{slide.page_num:02d} / {slide.total:02d}",
        11.85,
        7.13,
        0.85,
        0.18,
        size=10,
        fill=MUTED,
        align="r",
        margin=0,
        name="Page number",
    )


def render_takeaway(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "结论"))
    slide.rect(
        0.78,
        1.48,
        6.18,
        2.24,
        fill=PALE_BLUE,
        line=GRID,
        geom="roundRect",
        name="Main takeaway",
    )
    slide.text(
        text(data.get("statement")),
        1.08,
        1.82,
        5.58,
        1.53,
        size=25,
        fill=NAVY,
        bold=True,
        margin=0,
        name="Takeaway statement",
    )
    cards = data.get("cards", [])
    if len(cards) > 3:
        raise ValueError("takeaway supports at most three metric cards")
    if cards:
        gap = 0.15
        cw = (5.36 - gap * (len(cards) - 1)) / len(cards)
        for idx, card in enumerate(cards):
            x = 7.28 + idx * (cw + gap)
            slide.rect(
                x,
                1.58,
                cw,
                1.45,
                fill=[PALE, PALE_GOLD, "EEF6F0"][idx % 3],
                line=GRID,
                geom="roundRect",
                name="Metric card",
            )
            slide.text(
                text(card.get("value")),
                x + 0.12,
                1.81,
                cw - 0.24,
                0.50,
                size=24,
                fill=NAVY,
                bold=True,
                align="ctr",
                margin=0,
                name="Metric value",
            )
            slide.text(
                text(card.get("label")),
                x + 0.10,
                2.33,
                cw - 0.20,
                0.58,
                size=16,
                fill=MUTED,
                align="ctr",
                margin=0,
                name="Metric label",
            )
    body = data.get("body", [])
    side = data.get("side", [])
    if body:
        add_points(slide, body, x=0.95, y=4.02, w=5.95, h=2.08, size=20)
    if side:
        add_points(slide, side, x=7.35, y=3.48, w=5.05, h=2.44, size=20, accent=BLUE)
    if data.get("callout"):
        callout(slide, text(data["callout"]), y=6.30)


def callout(slide: Any, value: str, *, y: float = 6.25) -> None:
    slide.rect(
        0.85,
        y,
        11.65,
        0.56,
        fill=PALE_GOLD,
        line=GOLD,
        geom="roundRect",
        name="Callout",
    )
    slide.text(
        value,
        1.08,
        y + 0.08,
        11.18,
        0.40,
        size=18,
        fill=INK,
        bold=True,
        align="ctr",
        margin=0,
        name="Callout text",
    )


def render_text(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "进展"))
    items = data.get("body", [])
    if isinstance(items, str):
        items = [items]
    add_points(slide, items, x=1.02, y=1.62, w=11.1, h=4.50, size=21)
    if data.get("callout"):
        callout(slide, text(data["callout"]), y=6.25)


def render_flow(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "流程"))
    steps = data.get("steps", [])
    if not 2 <= len(steps) <= 5:
        raise ValueError("flow requires two to five steps")
    gap = 0.27
    left, y, height = 0.82, 1.92, 3.35
    width = (11.68 - gap * (len(steps) - 1)) / len(steps)
    for idx, step in enumerate(steps):
        x = left + idx * (width + gap)
        slide.rect(
            x,
            y,
            width,
            height,
            fill=[PALE, PALE_BLUE, PALE_GOLD, "EEF6F0"][idx % 4],
            line=GRID,
            geom="roundRect",
            name="Flow step",
        )
        slide.circle(
            str(idx + 1),
            x + 0.19,
            y + 0.20,
            0.42,
            fill=CYAN if idx % 2 == 0 else BLUE,
            size=15,
        )
        slide.text(
            text(step.get("title")),
            x + 0.72,
            y + 0.22,
            width - 0.90,
            0.65,
            size=20,
            fill=NAVY,
            bold=True,
            margin=0,
            name="Flow title",
        )
        slide.text(
            text(step.get("body")),
            x + 0.22,
            y + 1.05,
            width - 0.44,
            2.00,
            size=20,
            fill=INK,
            margin=0,
            name="Flow body",
        )
        if idx < len(steps) - 1:
            slide.line(x + width + 0.02, y + 1.55, gap - 0.04, 0, line=CYAN, width=3)
    if data.get("bottom"):
        slide.text(
            text(data["bottom"]),
            0.95,
            5.72,
            11.45,
            0.52,
            size=21,
            fill=NAVY,
            bold=True,
            align="ctr",
            margin=0,
            name="Flow conclusion",
        )


def render_timeline(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "进程"))
    events = data.get("events", [])
    if not 2 <= len(events) <= 5:
        raise ValueError("timeline requires two to five events")
    left, right = 1.32, 12.02
    step = (right - left) / (len(events) - 1)
    slide.rect(left, 2.58, right - left, 0.06, fill=GRID, name="Timeline rule")
    width = min(2.75, step * 0.84)
    for idx, event in enumerate(events):
        center = left + idx * step
        slide.circle(
            str(idx + 1),
            center - 0.22,
            2.40,
            0.44,
            fill=CYAN if idx % 2 == 0 else BLUE,
            size=14,
        )
        slide.text(
            text(event.get("when")),
            center - width / 2,
            1.70,
            width,
            0.38,
            size=18,
            fill=BLUE,
            bold=True,
            align="ctr",
            margin=0,
            name="Timeline date",
        )
        slide.text(
            text(event.get("title")),
            center - width / 2,
            3.05,
            width,
            0.62,
            size=20,
            fill=NAVY,
            bold=True,
            align="ctr",
            margin=0,
            name="Timeline title",
        )
        slide.text(
            text(event.get("body")),
            center - width / 2,
            3.82,
            width,
            1.45,
            size=19,
            fill=INK,
            align="ctr",
            margin=0,
            name="Timeline detail",
        )
    if data.get("conclusion"):
        callout(slide, text(data["conclusion"]), y=5.82)


def render_chart(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "指标"))
    categories = [text(v) for v in data.get("categories", [])]
    series = data.get("series", [])
    if not 1 <= len(categories) <= 6 or not 1 <= len(series) <= 2:
        raise ValueError("chart supports one to six categories and one or two series")
    parsed: list[list[float]] = []
    for sidx, item in enumerate(series):
        values = item.get("values", [])
        if len(values) != len(categories):
            raise ValueError(f"chart series {sidx + 1} length must match categories")
        row = [number(value, name=f"series {sidx + 1}") for value in values]
        if any(value < 0 for value in row):
            raise ValueError("bar charts accept nonnegative values; use a signed table for deltas")
        parsed.append(row)
    fmt = text(data.get("value_format")).lower()
    scale = 100.0 if fmt in {"percent", "%", "percentage"} and max(
        max(values) for values in parsed
    ) <= 1.0 else 1.0
    max_val = number(
        data.get("max", max(max(values) for values in parsed) * scale * 1.12),
        name="chart max",
    )
    max_val = max(max_val, 1e-9)
    left, x0, width = 0.82, 3.00, 9.05
    y0, chart_h = 1.56, 4.00
    group_h = chart_h / len(categories)
    colors = [BLUE, CYAN, GOLD]
    for tick in range(5):
        gx = x0 + width * tick / 4
        slide.rect(gx, y0, 0.012, chart_h, fill=GRID, name="Chart grid")
        tick_step = max_val / 4
        tick_precision = max(0, math.ceil(-math.log10(tick_step)))
        slide.text(
            f"{max_val * tick / 4:.{tick_precision}f}",
            gx - 0.25,
            y0 + chart_h + 0.06,
            0.50,
            0.27,
            size=15,
            fill=MUTED,
            align="ctr",
            margin=0,
            name="Chart tick",
        )
    for cidx, category in enumerate(categories):
        gy = y0 + cidx * group_h
        slide.text(
            category,
            left,
            gy + 0.10,
            1.95,
            min(0.48, group_h - 0.08),
            size=19,
            fill=INK,
            bold=True,
            align="r",
            valign="ctr",
            margin=0,
            name="Chart category",
        )
        band_h = min(0.25, (group_h - 0.12) / len(series) - 0.05)
        for sidx, item in enumerate(series):
            val = parsed[sidx][cidx]
            scaled = val * scale
            bar_y = gy + 0.08 + sidx * (band_h + 0.08)
            bar_w = width * min(max_val, scaled) / max_val
            slide.rect(
                x0,
                bar_y,
                max(0.025, bar_w),
                band_h,
                fill=text(item.get("color"), colors[sidx % len(colors)]),
                geom="roundRect",
                name="Chart bar",
            )
            label = (
                f"{scaled:.2f}%"
                if fmt in {"percent", "%", "percentage"}
                else f"{val:.6f}" if abs(val) < 1
                else OLD.format_value(val, fmt)
            )
            slide.text(
                label,
                x0 + min(width, bar_w) + 0.10,
                bar_y - 0.01,
                1.00,
                band_h + 0.04,
                size=16,
                fill=INK,
                margin=0,
                name="Chart value",
            )
    legend_x = x0
    for idx, item in enumerate(series):
        slide.rect(
            legend_x,
            6.02,
            0.16,
            0.16,
            fill=text(item.get("color"), colors[idx % len(colors)]),
            name="Legend swatch",
        )
        slide.text(
            text(item.get("name"), f"系列 {idx + 1}"),
            legend_x + 0.24,
            5.98,
            2.15,
            0.32,
            size=16,
            fill=MUTED,
            margin=0,
            name="Legend label",
        )
        legend_x += 2.55
    if data.get("caption"):
        slide.text(
            text(data["caption"]),
            0.84,
            6.36,
            11.65,
            0.57,
            size=16,
            fill=MUTED,
            align="ctr",
            margin=0,
            name="Chart caption",
        )


def render_table(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "对照"))
    columns = [text(item) for item in data.get("columns", [])]
    rows = data.get("rows", [])
    if not columns or not rows:
        raise ValueError("table requires columns and rows")
    if len(columns) > 7 or len(rows) > 10:
        raise ValueError("table exceeds the supported maximum of 10 rows by 7 columns")
    if len(columns) > 5 and len(rows) > 6:
        raise ValueError("tables with six or seven columns are limited to six rows")
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError("table rows must be objects keyed by the column labels")
    weights = data.get("column_weights", [1] * len(columns))
    if len(weights) != len(columns):
        raise ValueError("column_weights must match columns")
    weights = [number(value, name="column weight") for value in weights]
    if any(weight <= 0 for weight in weights):
        raise ValueError("column weights must be positive")
    total = sum(weights)
    x0, y0, tw = 0.66, 1.42, 12.02
    usable_h = 4.98
    widths = [tw * weight / total for weight in weights]
    header_lines = 1
    for col_idx, label in enumerate(columns):
        header_label = display_column_header(label)
        chars_per_line = max(4, int((widths[col_idx] - 0.22) / (18 * 0.5 / 72.0)))
        units = sum(2 if ord(char) > 127 else 1 for char in header_label)
        header_lines = max(header_lines, math.ceil(units / chars_per_line))
    row_lines: list[int] = []
    for row_idx, row in enumerate(rows):
        missing = [col for col in columns if col not in row]
        extra = [key for key in row if key not in columns and key != "highlight"]
        if missing or extra:
            raise ValueError(
                f"table row {row_idx + 1} keys must match columns; missing={missing}, extra={extra}"
            )
        max_lines = 1
        for col_idx, col in enumerate(columns):
            raw = row[col]
            value = OLD.format_value(raw, text(data.get("value_format"))) if isinstance(
                raw, (int, float)
            ) else text(raw)
            unit_width = max(0.06, 18 * 0.5 / 72.0)
            chars_per_line = max(4, int((widths[col_idx] - 0.22) / unit_width))
            units = sum(2 if ord(char) > 127 else 1 for char in value)
            max_lines = max(max_lines, max(1, math.ceil(units / chars_per_line)))
        row_lines.append(max_lines)
    header_h = max(0.58, header_lines * 18 / 72 * 1.14 + 0.18)
    row_heights = [max(0.41, lines * 18 / 72 * 1.12 + 0.12) for lines in row_lines]
    if header_h + sum(row_heights) > usable_h:
        raise ValueError(
            "table text does not fit at 18pt; shorten cells or split the comparison"
        )
    cx = x0
    for col_idx, label in enumerate(columns):
        slide.rect(cx, y0, widths[col_idx], header_h, fill=NAVY, line=WHITE, name="Table header")
        slide.text(
            display_column_header(label),
            cx + 0.06,
            y0 + 0.06,
            widths[col_idx] - 0.12,
            header_h - 0.12,
            size=18,
            fill=WHITE,
            bold=True,
            align="ctr",
            valign="ctr",
            margin=0,
            name="Table header text",
        )
        cx += widths[col_idx]
    cy = y0 + header_h
    for row_idx, row in enumerate(rows):
        row_h = row_heights[row_idx]
        cx = x0
        for col_idx, col in enumerate(columns):
            bg = PALE if row_idx % 2 == 0 else WHITE
            if row.get("highlight") and col_idx == 0:
                bg = PALE_GOLD
            slide.rect(
                cx,
                cy,
                widths[col_idx],
                row_h,
                fill=bg,
                line=GRID,
                name="Table cell",
            )
            raw = row[col]
            value = (
                OLD.format_value(raw, text(data.get("value_format")))
                if isinstance(raw, (int, float))
                else text(raw)
            )
            slide.text(
                value,
                cx + 0.07,
                cy + 0.05,
                widths[col_idx] - 0.14,
                row_h - 0.10,
                size=18,
                fill=INK,
                bold=bool(row.get("highlight")),
                align="ctr",
                valign="ctr",
                margin=0,
                name="Table cell text",
            )
            cx += widths[col_idx]
        cy += row_h
    if data.get("caption"):
        slide.text(
            text(data["caption"]),
            0.78,
            6.48,
            11.8,
            0.52,
            size=16,
            fill=MUTED,
            margin=0,
            name="Table caption",
        )


def display_column_header(label: str) -> str:
    normalized = " ".join(label.strip().lower().split())
    compact = re.sub(r"\s+", "", normalized)
    if "vram" in compact and (
        "alloc/res" in compact or "allocated/reserved" in compact
    ):
        return "VRAM A/R (GiB)"
    return label


def render_compare(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "比较"))
    panels = data.get("panels", [])
    if not 2 <= len(panels) <= 3:
        raise ValueError("compare requires two or three panels")
    gap = 0.22
    pw = (11.75 - gap * (len(panels) - 1)) / len(panels)
    for idx, panel in enumerate(panels):
        x = 0.80 + idx * (pw + gap)
        slide.rect(
            x,
            1.54,
            pw,
            4.85,
            fill=[PALE_BLUE, PALE, PALE_GOLD][idx % 3],
            line=GRID,
            geom="roundRect",
            name="Comparison panel",
        )
        slide.text(
            text(panel.get("title")),
            x + 0.20,
            1.82,
            pw - 0.40,
            0.52,
            size=21,
            fill=NAVY,
            bold=True,
            align="ctr",
            margin=0,
            name="Panel title",
        )
        rows = panel.get("rows", [])
        if len(rows) > 4:
            raise ValueError("compare panels support at most four rows")
        row_h = 0.78
        for row_idx, row in enumerate(rows):
            y = 2.60 + row_idx * row_h
            slide.text(
                text(row.get("label")),
                x + 0.22,
                y,
                pw * 0.46,
                0.59,
                size=18,
                fill=INK,
                margin=0,
                name="Comparison label",
            )
            slide.text(
                text(row.get("value")),
                x + pw * 0.50,
                y,
                pw * 0.45,
                0.59,
                size=18,
                fill=BLUE,
                bold=True,
                align="r",
                margin=0,
                name="Comparison value",
            )
            if row_idx < len(rows) - 1:
                slide.line(x + 0.22, y + 0.67, pw - 0.44, 0, line=GRID, width=1)
        if panel.get("note"):
            slide.text(
                text(panel["note"]),
                x + 0.22,
                5.90,
                pw - 0.44,
                0.37,
                size=17,
                fill=MUTED,
                align="ctr",
                margin=0,
                name="Panel note",
            )


def render_cards(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "要点"))
    cards = data.get("cards", [])
    if not 2 <= len(cards) <= 6:
        raise ValueError("cards requires two to six cards")
    cols = min(3, max(2, int(data.get("columns", 3))))
    rows = math.ceil(len(cards) / cols)
    gapx, gapy = 0.22, 0.20
    cw = (11.72 - gapx * (cols - 1)) / cols
    ch = (4.88 - gapy * (rows - 1)) / rows
    for idx, card in enumerate(cards):
        col, row = idx % cols, idx // cols
        x, y = 0.80 + col * (cw + gapx), 1.52 + row * (ch + gapy)
        slide.rect(
            x,
            y,
            cw,
            ch,
            fill=[PALE, PALE_BLUE, PALE_GOLD, "EEF6F0"][idx % 4],
            line=GRID,
            geom="roundRect",
            name="Information card",
        )
        slide.text(
            text(card.get("title", card.get("label"))),
            x + 0.22,
            y + 0.22,
            cw - 0.44,
            0.53,
            size=21,
            fill=NAVY,
            bold=True,
            margin=0,
            name="Card title",
        )
        slide.text(
            text(card.get("body", card.get("detail"))),
            x + 0.22,
            y + 0.88,
            cw - 0.44,
            ch - 1.10,
            size=20,
            fill=INK,
            margin=0,
            name="Card body",
        )
    if data.get("bottom"):
        slide.text(
            text(data["bottom"]),
            0.92,
            6.55,
            11.4,
            0.28,
            size=18,
            fill=NAVY,
            bold=True,
            align="ctr",
            margin=0,
            name="Cards conclusion",
        )


def render_diagram(slide: Any, data: dict[str, Any]) -> None:
    chrome(slide, text(data.get("title")), text(data.get("kicker"), "结构图"))
    nodes = data.get("nodes", [])
    edges = data.get("edges", [])
    if not 2 <= len(nodes) <= 5:
        raise ValueError("diagram supports two to five nodes in one readable row")
    ids = [text(node.get("id")) for node in nodes]
    if len(ids) != len(set(ids)) or any(not value for value in ids):
        raise ValueError("diagram node ids must be unique and nonempty")
    positions = {node_id: idx for idx, node_id in enumerate(ids)}
    for edge in edges:
        if text(edge.get("from")) not in positions or text(edge.get("to")) not in positions:
            raise ValueError(f"diagram edge references an unknown node: {edge!r}")
        if positions[text(edge["to"])] != positions[text(edge["from"])] + 1:
            raise ValueError("diagram edges must connect adjacent nodes in listed order")
    gap = 0.46
    left, y, height = 0.82, 2.02, 3.15
    width = (11.68 - gap * (len(nodes) - 1)) / len(nodes)
    edge_labels = {
        (text(edge.get("from")), text(edge.get("to"))): text(edge.get("label"))
        for edge in edges
    }
    for idx, node in enumerate(nodes):
        x = left + idx * (width + gap)
        tone = text(node.get("tone")).lower()
        fill = {"blue": PALE_BLUE, "gold": PALE_GOLD, "red": PALE_RED}.get(
            tone, [PALE, PALE_BLUE, PALE_GOLD, "EEF6F0"][idx % 4]
        )
        slide.rect(
            x,
            y,
            width,
            height,
            fill=fill,
            line=GRID,
            geom="roundRect",
            name="Diagram node",
        )
        slide.text(
            text(node.get("label")),
            x + 0.20,
            y + 0.43,
            width - 0.40,
            0.70,
            size=21,
            fill=NAVY,
            bold=True,
            align="ctr",
            valign="ctr",
            margin=0,
            name="Diagram label",
        )
        if node.get("detail"):
            slide.text(
                text(node["detail"]),
                x + 0.20,
                y + 1.34,
                width - 0.40,
                1.35,
                size=20,
                fill=INK,
                align="ctr",
                valign="ctr",
                margin=0,
                name="Diagram detail",
            )
        if idx < len(nodes) - 1:
            slide.line(x + width + 0.02, y + 1.46, gap - 0.04, 0, line=CYAN, width=3)
            edge_label = edge_labels.get((ids[idx], ids[idx + 1]))
            if edge_label:
                slide.text(
                    edge_label,
                    x + width - 0.05,
                    y + 0.74,
                    gap + 0.10,
                    0.34,
                    size=15,
                    fill=MUTED,
                    align="ctr",
                    margin=0,
                    name="Diagram edge label",
                )
    if data.get("caption"):
        slide.text(
            text(data["caption"]),
            0.96,
            5.72,
            11.38,
            0.48,
            size=20,
            fill=NAVY,
            bold=True,
            align="ctr",
            margin=0,
            name="Diagram caption",
        )


RENDERERS = {
    "title": render_title,
    "takeaway": render_takeaway,
    "text": render_text,
    "flow": render_flow,
    "timeline": render_timeline,
    "chart": render_chart,
    "table": render_table,
    "compare": render_compare,
    "cards": render_cards,
    "diagram": render_diagram,
}


def pdf_bbox_validation(pdf: Path) -> dict[str, Any]:
    proc = subprocess.run(
        ["pdftotext", "-bbox", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    root = ElementTree.fromstring(proc.stdout)
    pages = root.findall(".//{http://www.w3.org/1999/xhtml}page")
    if not pages:
        raise RuntimeError("pdftotext -bbox returned no PDF pages")
    outside: list[dict[str, Any]] = []
    word_counts: list[int] = []
    for page_idx, page in enumerate(pages, start=1):
        width = float(page.attrib["width"])
        height = float(page.attrib["height"])
        words = page.findall(".//{http://www.w3.org/1999/xhtml}word")
        word_counts.append(len(words))
        for word in words:
            box = {key: float(word.attrib[key]) for key in ("xMin", "yMin", "xMax", "yMax")}
            if (
                box["xMin"] < -0.5
                or box["yMin"] < -0.5
                or box["xMax"] > width + 0.5
                or box["yMax"] > height + 0.5
            ):
                outside.append(
                    {"page": page_idx, "text": (word.text or "")[:60], **box}
                )
    return {
        "pages": len(pages),
        "word_counts": word_counts,
        "words_outside_page": outside,
        "within_page_bounds": not outside,
    }


def check_all_relationships(pptx: Path) -> tuple[bool, list[str]]:
    errors: list[str] = []
    with zipfile.ZipFile(pptx) as archive:
        members = set(archive.namelist())
        for name in sorted(member for member in members if member.endswith(".rels")):
            try:
                root = ElementTree.fromstring(archive.read(name))
            except ElementTree.ParseError as exc:
                errors.append(f"{name}: invalid relationships XML: {exc}")
                continue
            if name == "_rels/.rels":
                source_dir = ""
            else:
                source = name.replace("/_rels/", "/")[: -len(".rels")]
                source_dir = posixpath.dirname(source)
            seen: set[str] = set()
            for rel in root:
                rid = rel.attrib.get("Id", "")
                if rid in seen:
                    errors.append(f"{name}: duplicate relationship id {rid}")
                seen.add(rid)
                if rel.attrib.get("TargetMode") == "External":
                    continue
                target = rel.attrib.get("Target", "")
                resolved = posixpath.normpath(posixpath.join(source_dir, target))
                if resolved.startswith("../") or resolved not in members:
                    errors.append(f"{name}: missing target {target} -> {resolved}")
    return not errors, errors


def render_all_pages(pdf: Path, preview_dir: Path) -> dict[str, Any]:
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old_preview in preview_dir.glob("slide-*.png"):
        old_preview.unlink()
    proc = subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "72",
            "-f",
            "1",
            "-l",
            str(MAX_SLIDES),
            str(pdf),
            str(preview_dir / "slide"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pdftoppm failed: {proc.stderr[-1200:]}")
    files = sorted(preview_dir.glob("slide-*.png"))
    if len(files) != MAX_SLIDES:
        raise RuntimeError(f"expected {MAX_SLIDES} rendered pages, found {len(files)}")

    from PIL import Image, ImageDraw

    thumb_w, thumb_h, gap, label_h = 320, 180, 14, 26
    cols = 3
    rows = math.ceil(len(files) / cols)
    canvas = Image.new(
        "RGB",
        (cols * thumb_w + (cols + 1) * gap, rows * (thumb_h + label_h) + (rows + 1) * gap),
        (246, 249, 250),
    )
    draw = ImageDraw.Draw(canvas)
    for idx, path in enumerate(files):
        with Image.open(path) as source:
            thumb = source.convert("RGB")
            thumb.thumbnail((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        col, row = idx % cols, idx // cols
        x = gap + col * (thumb_w + gap)
        y = gap + row * (thumb_h + label_h + gap)
        canvas.paste(thumb, (x, y))
        draw.text((x, y + thumb_h + 5), f"Page {idx + 1:02d}", fill=(36, 55, 70))
    contact_path = preview_dir / "contact-sheet.png"
    canvas.save(contact_path, optimize=True)
    return {
        "page_count": len(files),
        "resolution_dpi": 72,
        "page_images": [path.name for path in files],
        "contact_sheet": contact_path.name,
        "contact_sheet_size": list(canvas.size),
    }


def validate_package(pptx: Path, pdf: Path, layout: dict[str, Any]) -> dict[str, Any]:
    with zipfile.ZipFile(pptx) as archive:
        zip_error = archive.testzip()
        xml_errors: list[str] = []
        slide_names = sorted(
            (
                name
                for name in archive.namelist()
                if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
            ),
            key=lambda name: int(re.search(r"slide(\d+)", name).group(1)),  # type: ignore[union-attr]
        )
        for name in archive.namelist():
            if name.endswith((".xml", ".rels")):
                try:
                    ElementTree.fromstring(archive.read(name))
                except ElementTree.ParseError as exc:
                    xml_errors.append(f"{name}: {exc}")
        pres = ElementTree.fromstring(archive.read("ppt/presentation.xml"))
        slide_ids = pres.findall(
            "p:sldIdLst/p:sldId",
            {"p": OLD.NS_P, "r": OLD.NS_R},
        )
        slide_order_ok = len(slide_ids) == len(slide_names) == MAX_SLIDES
    relationships_ok, relationship_errors = check_all_relationships(pptx)
    page_text = pdf_bbox_validation(pdf)
    info = subprocess.run(
        ["pdfinfo", str(pdf)], check=True, capture_output=True, text=True
    ).stdout
    page_match = re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)
    pdf_pages = int(page_match.group(1)) if page_match else None
    overflow = [
        {
            "slide": item["slide"],
            "title": item["title"],
            "boxes": item["overflow_boxes"],
        }
        for item in layout["slides"]
        if item["overflow_boxes"]
    ]
    return {
        "pptx_zip_ok": zip_error is None,
        "xml_ok": not xml_errors,
        "xml_errors": xml_errors,
        "relationship_targets_ok": relationships_ok,
        "relationship_errors": relationship_errors,
        "slide_order_ok": slide_order_ok,
        "slide_count": len(slide_names),
        "pdf_pages": pdf_pages,
        "page_count_exact": pdf_pages == MAX_SLIDES == page_text["pages"],
        "expected_slide_count": MAX_SLIDES,
        "estimated_text_overflow": overflow,
        "overflow_ok": not overflow,
        "pdf_text_bounds": page_text,
        "editable_objects": "native text, shape, connector, and bar objects",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--content", type=Path, default=HERE / "content.json")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    parser.add_argument(
        "--basename", default="specembedding_meeting_2026-10-28"
    )
    args = parser.parse_args()

    content_path = args.content.resolve()
    data = validate_content(json.loads(content_path.read_text(encoding="utf-8")))
    output_dir = args.out_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pptx = output_dir / f"{args.basename}.pptx"
    old_registry = OLD.RENDERERS
    OLD.RENDERERS = RENDERERS
    try:
        layout = OLD.write_pptx(data, pptx)
    finally:
        OLD.RENDERERS = old_registry
    pdf, libreoffice_log = OLD.convert_pdf(pptx, output_dir)
    previews = render_all_pages(pdf, output_dir / "preview")
    validation = validate_package(pptx, pdf, layout)
    content_sha = hashlib.sha256(content_path.read_bytes()).hexdigest()
    pptx_sha = hashlib.sha256(pptx.read_bytes()).hexdigest()
    pdf_sha = hashlib.sha256(pdf.read_bytes()).hexdigest()
    validation.update(
        {
            "content_sha256": content_sha,
            "pptx_sha256": pptx_sha,
            "pdf_sha256": pdf_sha,
            "libreoffice": libreoffice_log,
            "previews": previews,
            "resource_budget": {
                "target_peak_rss_mib": 1024,
                "estimate": "lightweight XML and 15-page 72dpi preview; no model/data loading",
                "thread_limit": "OMP_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1, MKL_NUM_THREADS=1",
            },
        }
    )
    manifest = {
        "schema_version": 1,
        "source_binding": {
            "legacy_commit": LEGACY_COMMIT,
            "legacy_path": "docs/meetings/2026-09-16/build_deck.py",
            "legacy_sha256": LEGACY_SHA256,
            "normaliser_used": False,
        },
        "content_sha256": content_sha,
        "slide_count": layout["slide_count"],
        "slides": layout["slides"],
        "previews": previews,
    }
    (output_dir / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "layout_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "pptx": str(pptx),
                "pdf": str(pdf),
                "slide_count": validation["slide_count"],
                "pdf_pages": validation["pdf_pages"],
                "relationships_ok": validation["relationship_targets_ok"],
                "overflow_ok": validation["overflow_ok"],
                "contact_sheet": str(output_dir / "preview/contact-sheet.png"),
            },
            ensure_ascii=False,
        )
    )
    required = (
        validation["pptx_zip_ok"]
        and validation["xml_ok"]
        and validation["relationship_targets_ok"]
        and validation["slide_order_ok"]
        and validation["page_count_exact"]
        and validation["overflow_ok"]
        and validation["pdf_text_bounds"]["within_page_bounds"]
    )
    return 0 if required else 2


if __name__ == "__main__":
    raise SystemExit(main())
