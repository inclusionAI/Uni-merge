#!/usr/bin/env python3
"""Generate pure-SVG animated GitHub README banners (EN & ZH) matching the live Uni-merge Hero.

Key properties:
- Zero JavaScript, zero external resources, zero Base64 raster bloat (passes GitHub CSP cleanly).
- Reads official model count & repo IDs from releases/registry.json (Single Source of Truth).
- Optionally fetches live Hugging Face downloads & likes using the exact same 3-query
  aggregation as docs/index.html (`initLiveHfStats()`):
    1) filter=arxiv:2612.38977
    2) search=Uni-Merge
    3) filter=base_model:<official_repo_id> for every official checkpoint
- Dynamically sizes and centers the 3 Hero KPI pills so growing counts (e.g. 250K -> 1.2M,
  400 -> 1.5K, 11 -> 20) never clip or overlap.
- Uses standard SVG SMIL animations (<animateMotion>, <animateTransform>, <animate>) so all
  orbs, core rings, ripples, shimmer glints, and live status beacons animate at 60fps inside
  GitHub README <img> tags.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as dt
import html
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "releases/registry.json"
LOGO_SVG_PATH = REPO_ROOT / "docs/assets/unimerge-logo.svg"
DEFAULT_OUT_DIR = REPO_ROOT / "docs/assets"

ARXIV_FILTER = "arxiv:2612.38977"
HF_API_BASE = "https://huggingface.co/api/models"
HF_EXPAND = "&expand[]=downloads&expand[]=downloadsAllTime&expand[]=likes"
USER_AGENT = "Uni-merge-live-banner/1.0 (+https://github.com/inclusionAI/Uni-merge)"

DEFAULT_FALLBACK_STATS: dict[str, Any] = {
    "total_dl": 269967,
    "official_dl": 133724,
    "community_dl": 136243,
    "total_likes": 480,
    "official_likes": 378,
    "community_likes": 102,
    "official_count": 11,
    "community_count": 96,
    "solvers": 19,
    "live": False,
}

# Exact Uni-merge Logo pixel-sampled Blue & Teal palette (matches docs/index.html v2)
PALETTE = ["#1CB1A7", "#0D8F87", "#354BAB", "#1D3078"]
COL_INK = "#11224E"
COL_SUB = "#475569"
COL_TEAL = "#0B7872"
COL_BLUE = "#2D469F"

FONT_SANS = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Inter', 'Helvetica Neue', Arial, "
    "'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif"
)
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace"

TASKS = [
    # MLLM General
    {"name": ("OCR & Docs", "OCR 与文档"), "modality": "MLLM", "tier": "general",
     "icon": '<path d="M6 3h9l4 4v14H6zM15 3v5h4M9 12h7m-7 4h7M3 8v3m0 5v3"/>'},
    {"name": ("GUI Grounding", "GUI 界面定位"), "modality": "MLLM", "tier": "general",
     "icon": '<rect x="3" y="4" width="18" height="15" rx="2"/><path d="M3 8h18m-10 2 2 10 2-4 4-2z"/>'},
    {"name": ("Spatial & Visual", "空间与视觉"), "modality": "MLLM", "tier": "general",
     "icon": '<path d="M12 3 21 8v8l-9 5-9-5V8l9-5zm0 10 9-5M12 13 3 8m9 5v8"/>'},
    # MLLM Vertical
    {"name": ("Medical Imaging", "医学影像"), "modality": "MLLM", "tier": "vertical",
     "icon": '<rect x="3" y="3" width="18" height="18" rx="4"/><path d="M12 6v6M9 9h6M5 16h4l2-3 2 5 2-2h4"/>'},
    {"name": ("Robotics & Embodied", "机器人与具身"), "modality": "MLLM", "tier": "vertical",
     "icon": '<rect x="4" y="8" width="16" height="12" rx="3"/><path d="M12 8V4m-3 9h.1m6 0h.1M9 17h6M2 13h2m16 0h2"/><circle cx="12" cy="3" r="1"/>'},
    {"name": ("E-Commerce & Chart", "电商与图表"), "modality": "MLLM", "tier": "vertical",
     "icon": '<path d="M3 20h18M5 17v-5h3v5m3 0V8h3v9m3 0V4h3v13"/>'},
    # LLM General
    {"name": ("Math & Reasoning", "数学与推理"), "modality": "LLM", "tier": "general",
     "icon": '<path d="M19 4H6l7 8-7 8h13M19 4v3m0 10v3"/>'},
    {"name": ("Code & SWE", "代码与软件工程"), "modality": "LLM", "tier": "general",
     "icon": '<path d="m8 6-6 6 6 6m8-12 6 6-6 6m-2-15-4 18"/>'},
    {"name": ("Instruction & Safety", "指令遵循与安全"), "modality": "LLM", "tier": "general",
     "icon": '<path d="M12 3l8 3v6c0 5-4 8-8 10-4-2-8-5-8-10V6l8-3zm-4 9 3 3 5-6"/>'},
    # LLM Vertical
    {"name": ("Clinical & Bio", "临床与生物"), "modality": "LLM", "tier": "vertical",
     "icon": '<path d="M7 3c0 6 10 12 10 18M17 3c0 6-10 12-10 18M8 5h8M10 9h4m-4 6h4m-6 4h8"/>'},
    {"name": ("Finance & Law", "金融与法律"), "modality": "LLM", "tier": "vertical",
     "icon": '<path d="M12 3v17M5 21h14M4 7h16M5 7l-3 7h6L5 7zm14 0-3 7h6l-3-7z"/>'},
    {"name": ("Security", "安全"), "modality": "LLM", "tier": "vertical",
     "icon": '<path d="M12 3l8 3v6c0 5-4 8-8 10-4-2-8-5-8-10V6l8-3zm-3 9 2.5 2.5L16 10"/>'},
]

TASK_GROUPS = [
    {
        "modality": "MLLM", "tier": "general",
        "label": ("MLLM · General", "多模态 · 通用类"),
        "color": "#0F8F88",
        "badge": '<path d="M2 12s3.8-6.5 10-6.5S22 12 22 12s-3.8 6.5-10 6.5S2 12 2 12Z"/><circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v2M12 19.5v2M2.5 5.5 5 5.5 5 3M21.5 5.5 19 5.5 19 3"/>',
    },
    {
        "modality": "MLLM", "tier": "vertical",
        "label": ("MLLM · Vertical", "多模态 · 垂类"),
        "color": "#0B7872",
        "badge": '<rect x="4" y="7" width="16" height="12" rx="3.5"/><path d="M12 7V3.5M9 12.5h.01M15 12.5h.01M9.5 16h5M2 12h2M20 12h2"/><circle cx="12" cy="2.8" r="1"/>',
    },
    {
        "modality": "LLM", "tier": "general",
        "label": ("LLM · General", "纯文本 · 通用类"),
        "color": "#354BAB",
        "badge": '<path d="m8 7-5 5 5 5M16 7l5 5-5 5M13.5 5l-3 14"/>',
    },
    {
        "modality": "LLM", "tier": "vertical",
        "label": ("LLM · Vertical", "纯文本 · 垂类"),
        "color": "#1D3078",
        "badge": '<path d="M12 3 20 6.2V12c0 4.8-3.4 8-8 9.8C7.4 20 4 16.8 4 12V6.2L12 3Z"/><path d="M12 7.5 15.5 11 12 15.5 8.5 11 12 7.5Z"/>',
    },
]


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def fnum(n: float) -> str:
    v = round(n, 2)
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}".rstrip("0").rstrip(".")


def bez(pts: list[list[float]]) -> str:
    p0 = f"{fnum(pts[0][0])} {fnum(pts[0][1])}"
    rest = " ".join(f"{fnum(p[0])} {fnum(p[1])}" for p in pts[1:])
    return f"M{p0} C{rest}"


def fmt_compact(n: int | float) -> str:
    """Exact parity with docs/index.html fmtCompact()."""
    v = float(n or 0)
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 10_000:
        return f"{v / 1_000:.1f}K"
    return f"{round(v):,}"


def load_official_model_ids(registry_path: Path = REGISTRY_PATH) -> list[str]:
    reg = json.loads(registry_path.read_text(encoding="utf-8"))
    seen: list[str] = []
    seen_set: set[str] = set()
    for ser in reg.get("series", []):
        for cp in ser.get("checkpoints", []):
            rid = str(cp.get("repo_id", "")).strip()
            if rid and rid not in seen_set:
                seen_set.add(rid)
                seen.append(rid)
    return seen


def _fetch_json(url: str, timeout: float = 12.0, retries: int = 2) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status} for {url}")
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_err is not None
    raise last_err


def aggregate_hf_results(
    official_ids: list[str],
    query_results: list[tuple[str, list[dict[str, Any]] | None]],
) -> dict[str, Any] | None:
    """Aggregate HF API responses identically to docs/index.html initLiveHfStats()."""
    official_set = set(official_ids)
    arxiv_ok = False
    base_ok = 0
    seen: dict[str, tuple[int, int]] = {}

    for kind, data in query_results:
        if data is None:
            continue
        if kind == "arxiv":
            arxiv_ok = True
        elif kind == "base":
            base_ok += 1
        for m in data:
            rid = str(m.get("id") or m.get("modelId") or "").strip()
            if not rid:
                continue
            if kind == "search" and "uni-merge" not in rid.lower():
                continue
            dl = max(int(m.get("downloadsAllTime") or 0), int(m.get("downloads") or 0))
            lk = int(m.get("likes") or 0)
            prev = seen.get(rid)
            if prev is None:
                seen[rid] = (dl, lk)
            else:
                seen[rid] = (max(prev[0], dl), max(prev[1], lk))

    min_base_ok = max(1, math.ceil(len(official_ids) * 0.7))
    if not arxiv_ok or base_ok < min_base_ok or len(seen) < 27:
        return None

    off_dl = com_dl = off_likes = com_likes = off_cnt = com_cnt = 0
    for rid, (dl, lk) in seen.items():
        if rid in official_set or rid.startswith("inclusionAI/Uni-Merge"):
            off_dl += dl
            off_likes += lk
            off_cnt += 1
        else:
            com_dl += dl
            com_likes += lk
            com_cnt += 1

    if off_cnt < 1 or (off_dl + com_dl) <= 0:
        return None

    return {
        "total_dl": off_dl + com_dl,
        "official_dl": off_dl,
        "community_dl": com_dl,
        "total_likes": off_likes + com_likes,
        "official_likes": off_likes,
        "community_likes": com_likes,
        "official_count": max(off_cnt, len(official_ids)),
        "community_count": com_cnt,
        "repo_count": off_cnt + com_cnt,
        "model_count": len(official_ids),
        "solvers": 19,
        "live": True,
    }


def fetch_live_hf_stats(official_ids: list[str], timeout: float = 12.0) -> dict[str, Any]:
    """Fetch live HF stats using the same 3-query fan-out as docs/index.html."""
    queries: list[tuple[str, str]] = [
        ("arxiv", f"{HF_API_BASE}?filter={urllib.parse.quote(ARXIV_FILTER, safe=':')}&limit=500{HF_EXPAND}"),
        ("search", f"{HF_API_BASE}?search=Uni-Merge&limit=500{HF_EXPAND}"),
    ]
    for oid in official_ids:
        q_base = urllib.parse.quote(f"base_model:{oid}", safe=":")
        queries.append(("base", f"{HF_API_BASE}?filter={q_base}&limit=200{HF_EXPAND}"))

    results: list[tuple[str, list[dict[str, Any]] | None]] = []
    errors: list[str] = []

    def _run(item: tuple[str, str]) -> tuple[str, list[dict[str, Any]] | None, str | None]:
        kind, url = item
        try:
            payload = _fetch_json(url, timeout=timeout)
            return kind, payload if isinstance(payload, list) else [], None
        except Exception as exc:
            return kind, None, f"{kind}: {exc}"

    with ThreadPoolExecutor(max_workers=min(8, len(queries))) as ex:
        futs = [ex.submit(_run, q) for q in queries]
        for fut in as_completed(futs):
            kind, data, err = fut.result()
            results.append((kind, data))
            if err:
                errors.append(err)

    agg = aggregate_hf_results(official_ids, results)
    if agg is None:
        raise RuntimeError(f"HF live stats incomplete (errors={errors[:4]})")
    agg["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return agg


def extract_logo_parts(logo_path: Path = LOGO_SVG_PATH) -> tuple[str, str]:
    """Extract <defs> inner content and body <g> from docs/assets/unimerge-logo.svg."""
    raw = logo_path.read_text(encoding="utf-8")
    m_defs = re.search(r"<defs>(.*?)</defs>", raw, flags=re.S)
    m_body = re.search(r"</defs>\s*(.*?)\s*</svg>", raw, flags=re.S)
    if not (m_defs and m_body):
        raise ValueError(f"Failed to parse {logo_path}")
    defs_clean = re.sub(r"<!--.*?-->", "", m_defs.group(1), flags=re.S).strip()
    body_clean = re.sub(r"<!--.*?-->", "", m_body.group(1), flags=re.S).strip()
    return defs_clean, body_clean


def _approx_mono_w(text: str, font_size: float) -> float:
    return len(text) * font_size * 0.62


def _approx_label_w(text: str, font_size: float) -> float:
    w = 0.0
    for ch in text:
        if ord(ch) > 127:
            w += font_size * 1.02
        elif ch == " ":
            w += font_size * 0.32
        else:
            w += font_size * 0.58
    return w


def build_banner(
    *,
    zh: bool,
    dl_text: str,
    likes_text: str,
    model_count: int,
    solvers_count: int = 19,
    logo_path: Path = LOGO_SVG_PATH,
) -> str:
    li = 1 if zh else 0
    logo_defs, logo_body = extract_logo_parts(logo_path)

    W, H = 1240, 540
    tx, ty = 60, 206
    cx, cy = 614.0, 151.0
    quad_w, quad_h = 208, 130
    quads = [
        (8, 7),
        (229, 7),
        (8, 177),
        (229, 177),
    ]
    ox, oy = 805, 12

    def input_pts(i: int, a: float = 0.0) -> list[list[float]]:
        s = -1 if i < 2 else 1
        if i % 2 == 0:
            return [
                [206.0, cy + s * 24 + 12],
                [213.0, cy + s * (8 + 6 * a) + 6],
                [236.0, cy + s * (7 + 6 * a) + 6],
                [290.0, cy + s * (7 + 4 * a) + 6],
                [389.0, cy + s * (6 + 5 * a) + 6],
                [464.0, cy + s * (6 + 26 * a) + 6],
                [577.0, cy + s * (6 + a * 3)],
            ]
        return [
            [436.0, cy + s * (84 + a * 35)],
            [493.0, cy + s * (84 + 44 * a)],
            [521.0 + 15 * a, cy + s * (18 - 13 * a)],
            [582.0, cy + s * (16 + 4 * a)],
        ]

    def output_pts(i: int, a: float = 0.0) -> list[list[float]]:
        if i < 0:
            return [
                [658.0, cy],
                [706.0, cy],
                [754.0, cy],
                [805.0, cy],
            ]
        d = (i - 1.5) * 14.0
        return [
            [658.0, cy + d * 0.25 + a * 18.0],
            [704.0, cy + d * 1.15 + a * 26.0],
            [758.0, cy + d * 1.45 + a * 20.0],
            [805.0, cy + d * 1.25 + a * 12.0],
        ]

    topo: list[str] = []
    # Soft ambient bloom behind central core
    topo.append(f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="108" fill="url(#bloom)"/>')

    # Input braided silk ribbons
    main_input_paths: list[tuple[str, str]] = []
    for i in range(4):
        color = PALETTE[i]
        for j in range(-7, 8):
            sw = "1.65" if j == 0 else "0.82"
            sa = "0.95" if j == 0 else "0.17"
            d_str = bez(input_pts(i, j * 0.46 / 7.0))
            if j == 0:
                main_input_paths.append((d_str, color))
            topo.append(f'<path d="{d_str}" stroke="{color}" stroke-width="{sw}" stroke-opacity="{sa}" fill="none"/>')

    # Output braided silk ribbons
    for i in range(4):
        color = PALETTE[i]
        for j in range(-7, 8):
            sw = "1.65" if j == 0 else "0.82"
            sa = "0.95" if j == 0 else "0.17"
            topo.append(f'<path d="{bez(output_pts(i, j * 0.46 / 7.0))}" stroke="{color}" stroke-width="{sw}" stroke-opacity="{sa}" fill="none"/>')

    out_main_d = bez(output_pts(-1))
    topo.append(f'<path d="{out_main_d}" stroke="url(#rim)" stroke-width="1.65" stroke-opacity="0.90" fill="none"/>')

    # --- 11 SMIL animated orbs (8 inputs + 3 outputs) ---
    orbs: list[str] = []
    for g, (path_d, color) in enumerate(main_input_paths):
        dur_s = (1950 + g * 140) / 1000.0
        for phase in ((g * 0.23 + 0.08) % 1.0, (g * 0.23 + 0.58) % 1.0):
            begin_s = -phase * dur_s
            orbs.append(
                f'<g class="anim-orb">'
                f'<circle r="7.5" fill="{color}" fill-opacity="0.24"/>'
                f'<circle r="4.2" fill="#FFFFFF" stroke="{color}" stroke-width="1.9"/>'
                f'<animateMotion dur="{fnum(dur_s)}s" begin="{fnum(begin_s)}s" repeatCount="indefinite" path="{path_d}"/>'
                f'</g>'
            )
    out_colors = ["#1CB1A7", "#354BAB", "#1D3078"]
    out_dur = 1.60
    for idx_o, oc in enumerate(out_colors):
        begin_s = -(idx_o / 3.0) * out_dur
        orbs.append(
            f'<g class="anim-orb">'
            f'<circle r="8.2" fill="{oc}" fill-opacity="0.26"/>'
            f'<circle r="4.8" fill="#FFFFFF" stroke="{oc}" stroke-width="2.0"/>'
            f'<animateMotion dur="{fnum(out_dur)}s" begin="{fnum(begin_s)}s" repeatCount="indefinite" path="{out_main_d}"/>'
            f'</g>'
        )
    topo.append(f'<g aria-hidden="true">{"".join(orbs)}</g>')

    # --- 4 Specialist Quadrant Cards ---
    for i, grp in enumerate(TASK_GROUPS):
        qx, qy = quads[i]
        c_pal = PALETTE[i]
        c_txt = grp["color"]
        g_tasks = [t for t in TASKS if t["modality"] == grp["modality"] and t["tier"] == grp["tier"]]
        card: list[str] = [f'<g transform="translate({qx} {qy})">']
        card.append(f'<rect x="0" y="0" width="{quad_w}" height="{quad_h}" rx="14" fill="#FFFFFF" filter="url(#lift)"/>')
        card.append(f'<rect x="0" y="0" width="{quad_w}" height="{quad_h}" rx="14" fill="none" stroke="{c_pal}" stroke-opacity="0.30" stroke-width="1.1"/>')
        card.append(f'<rect x="10" y="9" width="23" height="23" rx="7" fill="{c_pal}" fill-opacity="0.12"/>')
        card.append(f'<g transform="translate(14 13) scale(0.63)" fill="none" stroke="{c_txt}" stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round">{grp["badge"]}</g>')
        card.append(f'<text x="39" y="25" font-size="12.6" font-weight="700" fill="{c_txt}">{esc(grp["label"][li])}</text>')
        card.append(f'<rect x="{quad_w - 33}" y="7" width="26" height="26" rx="8" fill="{c_pal}" fill-opacity="0.07"/>')
        card.append(f'<path d="M{quad_w - 25} 20h10m-5 -5v10" stroke="{c_txt}" stroke-width="1.7" stroke-opacity="0.9" stroke-linecap="round" fill="none"/>')
        for k, task in enumerate(g_tasks):
            ry = 40 + k * 28
            card.append(f'<g transform="translate(14 {ry + 2}) scale(0.62)" fill="none" stroke="{c_txt}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{task["icon"]}</g>')
            card.append(f'<text x="39" y="{ry + 14}" font-size="12.6" font-weight="550" fill="#152D50">{esc(task["name"][li])}</text>')
        card.append("</g>")
        topo.append("".join(card))

    # --- Shared Base Backbone Pill + Animated Feed Line ---
    base_txt = "共享基座主干" if zh else "Shared Base Backbone"
    topo.append(
        f'<path d="M614 43V93" stroke="#6C94BB" stroke-width="1.35" stroke-opacity="0.82" stroke-dasharray="3 4" fill="none">'
        f'<animate attributeName="stroke-dashoffset" from="14" to="0" dur="1.4s" repeatCount="indefinite"/>'
        f'</path>'
    )
    topo.append(f'<rect x="{fnum(cx - 89)}" y="9" width="178" height="34" rx="17" fill="#FFFFFF" fill-opacity="0.92" stroke="#A4C4E4" stroke-width="1.1"/>')
    topo.append(f'<text x="{fnum(cx)}" y="30" font-size="12.2" font-weight="620" fill="{COL_INK}" text-anchor="middle">{esc(base_txt)}</text>')

    # --- Central Uni-merge Core ---
    r_core = 46
    for delay_r in ("0s", "-1.4s"):
        topo.append(
            f'<circle class="anim-ripple" cx="{fnum(cx)}" cy="{fnum(cy)}" r="{r_core}" fill="none" stroke="#1CB1A7" stroke-width="1.8" opacity="0">'
            f'<animate attributeName="r" values="{r_core};76" dur="2.8s" begin="{delay_r}" repeatCount="indefinite"/>'
            f'<animate attributeName="opacity" values="0.62;0" dur="2.8s" begin="{delay_r}" repeatCount="indefinite"/>'
            f'<animate attributeName="stroke-width" values="1.9;0.7" dur="2.8s" begin="{delay_r}" repeatCount="indefinite"/>'
            f'</circle>'
        )

    ring1_dots: list[str] = []
    for i in range(4):
        ang = i * math.pi / 2.0 + 0.77
        dx = cx + math.cos(ang) * (r_core + 15)
        dy = cy + math.sin(ang) * (r_core + 15)
        ring1_dots.append(f'<circle cx="{fnum(dx)}" cy="{fnum(dy)}" r="3.6" fill="{PALETTE[i]}" stroke="#FFFFFF" stroke-width="1.4"/>')
    topo.append(
        f'<g class="anim-spin">'
        f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="{r_core + 15}" fill="none" stroke="url(#rim)" stroke-width="1.45" stroke-dasharray="2 6"/>'
        f'{"".join(ring1_dots)}'
        f'<animateTransform attributeName="transform" type="rotate" from="0 {fnum(cx)} {fnum(cy)}" to="360 {fnum(cx)} {fnum(cy)}" dur="28s" repeatCount="indefinite"/>'
        f'</g>'
    )
    topo.append(
        f'<g class="anim-spin">'
        f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="{r_core + 8}" fill="none" stroke="url(#rim)" stroke-width="1.65" stroke-dasharray="43 12 4 11" stroke-linecap="round"/>'
        f'<animateTransform attributeName="transform" type="rotate" from="360 {fnum(cx)} {fnum(cy)}" to="0 {fnum(cx)} {fnum(cy)}" dur="18s" repeatCount="indefinite"/>'
        f'</g>'
    )

    topo.append(f'<circle cx="{fnum(cx)}" cy="{fnum(cy)}" r="{r_core}" fill="#FFFFFF" stroke="url(#rim)" stroke-width="1.4" filter="url(#lift)"/>')
    logo_core_sz = 68
    topo.append(
        f'<svg x="{fnum(cx - logo_core_sz / 2)}" y="{fnum(cy - logo_core_sz / 2)}" '
        f'width="{logo_core_sz}" height="{logo_core_sz}" viewBox="32 36 448 448">{logo_body}</svg>'
    )

    core_title = "Uni-merge 融合核心" if zh else "Uni-merge Core"
    core_sub = f"免训练 · {solvers_count} 种融合算法" if zh else f"Training-Free · {solvers_count} Solvers"
    topo.append(f'<text x="{fnum(cx)}" y="242" font-size="16.8" font-weight="750" fill="{COL_INK}" text-anchor="middle">{esc(core_title)}</text>')
    topo.append(f'<text x="{fnum(cx)}" y="264" font-size="12.4" font-weight="600" fill="{COL_TEAL}" text-anchor="middle">{esc(core_sub)}</text>')

    # --- Right Output Card: Uni-merge Unified Model ---
    out_card: list[str] = [f'<g transform="translate({ox} {oy})">']
    out_card.append('<rect x="0" y="0" width="306" height="290" rx="17" fill="#FFFFFF" stroke="#99C9D6" stroke-width="1.15" filter="url(#lift)"/>')
    iso = "".join(
        f'<path transform="translate(0 {dy_i})" d="M2 11 24 0 46 11 24 22Z" fill="{clr}"/>'
        for dy_i, clr in zip((16, 8, 0), ("#1E3890", "#0D968E", "#2ACDBD"))
    )
    out_card.append(f'<g transform="translate(17 20) scale(0.76)" stroke="#FFFFFF" stroke-width="1.1">{iso}</g>')

    out_title = "Uni-merge 统一融合模型" if zh else "Uni-merge Unified Model"
    out_sub = "零重训 · 0.8B–125B 稠密与 MoE" if zh else "Zero Retraining · 0.8B–125B Dense & MoE"
    out_card.append(f'<text x="62" y="35" font-size="16" font-weight="740" fill="{COL_INK}">{esc(out_title)}</text>')
    out_card.append(f'<text x="62" y="53" font-size="10.6" font-weight="600" fill="{COL_TEAL}">{esc(out_sub)}</text>')
    out_card.append('<path d="M20 72H286" stroke="#CEDDEB" stroke-width="1" fill="none"/>')

    gains = [
        ("通用（数学 · 代码 · 视觉）" if zh else "General (Math · Code · VQA)", "+21 ~ +36 pp", 0.93, "url(#barGen)", COL_TEAL, "barClip0", "0s"),
        ("垂类（医疗 · 具身 · 安全）" if zh else "Vertical (Med · Embodied · Sec)", "+11 ~ +19 pp", 0.83, "url(#barVert)", COL_BLUE, "barClip1", "1.1s"),
    ]
    bar_clips: list[str] = []
    for idx_g, (g_name, g_val, ratio, grad, val_col, clip_id, b_delay) in enumerate(gains):
        gy = 102 + 53 * idx_g
        bw = round(268 * ratio, 1)
        bar_clips.append(f'<clipPath id="{clip_id}"><rect x="19" y="{gy + 9}" width="{bw}" height="7.5" rx="3.75"/></clipPath>')
        out_card.append(f'<text x="19" y="{gy}" font-size="10.9" font-weight="600" fill="{COL_INK}">{esc(g_name)}</text>')
        out_card.append(f'<text x="287" y="{gy}" font-size="12.5" font-weight="760" fill="{val_col}" text-anchor="end">{esc(g_val)}</text>')
        out_card.append(f'<rect x="19" y="{gy + 9}" width="268" height="7.5" rx="3.75" fill="#E3EDF5"/>')
        out_card.append(f'<rect x="19" y="{gy + 9}" width="{bw}" height="7.5" rx="3.75" fill="{grad}"/>')
        out_card.append(
            f'<g clip-path="url(#{clip_id})">'
            f'<rect class="anim-shimmer" x="-60" y="{gy + 8}" width="64" height="10" fill="url(#barShimmer)">'
            f'<animate attributeName="x" values="-60;310" dur="3.4s" begin="{b_delay}" repeatCount="indefinite"/>'
            f'</rect></g>'
        )

    cap_pills = [
        ("Full + LoRA", 19, 82, "#EEF4FF", "#CBD9F4", "#1D3078"),
        ("imatrix GGUF", 109, 92, "#E7F8F5", "#AEE5DD", "#0B7872"),
        ("Dense & MoE", 209, 78, "#EEF4FF", "#CBD9F4", "#2D469F"),
    ]
    for p_txt, px, pw, pbg, pbd, pfg in cap_pills:
        out_card.append(f'<rect x="{px}" y="198" width="{pw}" height="24" rx="7" fill="{pbg}" stroke="{pbd}" stroke-width="0.9"/>')
        out_card.append(f'<text x="{px + pw / 2:.1f}" y="213.8" font-size="10.4" font-weight="680" fill="{pfg}" text-anchor="middle" class="mono">{esc(p_txt)}</text>')

    cta_txt = f"探索交互项目主页 · {model_count} 款模型  ↗" if zh else f"Explore Live Hub &amp; {model_count} Models  ↗"
    out_card.append('<rect x="19" y="236" width="268" height="36" rx="9.5" fill="url(#ctaGrad)"/>')
    out_card.append(f'<text x="153" y="258.5" font-size="13.2" font-weight="660" fill="#FFFFFF" text-anchor="middle">{cta_txt}</text>')
    out_card.append("</g>")
    topo.append("".join(out_card))

    # --- Top Hero Header (centered wordmark + headline + lead + dynamically sized 3 KPI pills) ---
    header: list[str] = []
    header.append(f'<svg x="536" y="21" width="34" height="34" viewBox="32 36 448 448">{logo_body}</svg>')
    header.append(f'<text x="580" y="46.5" font-size="24" font-weight="800" fill="{COL_INK}" letter-spacing="-0.6">Uni-merge</text>')

    if zh:
        h1_svg = (
            f'<text x="620" y="96" font-size="37" font-weight="820" text-anchor="middle" letter-spacing="-0.6">'
            f'<tspan fill="{COL_INK}">站在巨人肩膀上，</tspan>'
            f'<tspan fill="url(#titleGrad)">零重训持续进化。</tspan></text>'
        )
        lead_txt = "将共享基座的语言与多模态专家融合为一个更强的可部署模型 —— 兼顾通用能力与领域专长，零重训、零推理开销。"
    else:
        h1_svg = (
            f'<text x="620" y="96" font-size="38.5" font-weight="820" text-anchor="middle" letter-spacing="-1.1">'
            f'<tspan fill="{COL_INK}">Standing on Open Giants. </tspan>'
            f'<tspan fill="url(#titleGrad)">Zero Retraining.</tspan></text>'
        )
        lead_txt = "Fuse same-base LLM and MLLM specialists into one stronger deployable checkpoint — zero retraining, zero inference overhead."

    header.append(h1_svg)
    header.append(f'<text x="620" y="127" font-size="14.2" font-weight="500" fill="{COL_SUB}" text-anchor="middle">{esc(lead_txt)}</text>')

    # Dynamically size and center the 3 KPI pills around x=620 so growing counts never clip
    kpi_y, kpi_h, kpi_gap = 144, 40, 12
    dl_lbl = "下载" if zh else "DL"
    lk_lbl = "点赞" if zh else "Likes"
    m_num = str(model_count)
    m_lbl = "开源融合模型" if zh else "Merged Models"
    s_num = str(solvers_count)
    s_lbl = "融合算法" if zh else "Solvers"

    # Pill 1 internal x offsets (relative to p1_x)
    dl_val_x = 56.0
    dl_lbl_x = dl_val_x + _approx_mono_w(dl_text, 15.5) + 7.0
    div_x = dl_lbl_x + _approx_label_w(dl_lbl, 11.5) + 14.0
    heart_x = div_x + 12.0
    lk_val_x = heart_x + 22.0
    lk_lbl_x = lk_val_x + _approx_mono_w(likes_text, 15.5) + 7.0
    p1_w = max(276.0, round(lk_lbl_x + _approx_label_w(lk_lbl, 11.5) + 18.0))

    # Pill 2 internal x offsets
    m_num_x = 44.0
    m_lbl_x = m_num_x + _approx_mono_w(m_num, 16.0) + 7.0
    p2_w = max(188.0, round(m_lbl_x + _approx_label_w(m_lbl, 12.2) + 18.0))

    # Pill 3 internal x offsets
    s_num_x = 44.0
    s_lbl_x = s_num_x + _approx_mono_w(s_num, 16.5) + 7.0
    p3_w = max(144.0, round(s_lbl_x + _approx_label_w(s_lbl, 12.2) + 18.0))

    total_kpi_w = p1_w + kpi_gap + p2_w + kpi_gap + p3_w
    p1_x = round((W - total_kpi_w) / 2.0, 1)
    p2_x = round(p1_x + p1_w + kpi_gap, 1)
    p3_x = round(p2_x + p2_w + kpi_gap, 1)

    # Pill 1: HF Live DL + Likes
    header.append(
        f'<rect x="{fnum(p1_x)}" y="{kpi_y}" width="{fnum(p1_w)}" height="{kpi_h}" rx="12" '
        f'fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD9EE" stroke-width="1" filter="url(#kpiLift)"/>'
    )
    header.append(
        f'<circle cx="{fnum(p1_x + 21)}" cy="{kpi_y + 20}" r="6.5" fill="#10B981" fill-opacity="0.22">'
        f'<animate attributeName="r" values="4.5;7.5;4.5" dur="2.2s" repeatCount="indefinite"/>'
        f'<animate attributeName="fill-opacity" values="0.30;0.10;0.30" dur="2.2s" repeatCount="indefinite"/>'
        f'</circle>'
        f'<circle cx="{fnum(p1_x + 21)}" cy="{kpi_y + 20}" r="3.4" fill="#10B981"/>'
    )
    header.append(
        f'<g transform="translate({fnum(p1_x + 35)} {kpi_y + 12}) scale(0.67)" fill="none" stroke="#0D968E" '
        f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M5 20h14"/></g>'
    )
    header.append(f'<text x="{fnum(p1_x + dl_val_x)}" y="{kpi_y + 25.5}" font-size="15.5" font-weight="800" fill="#0B7872" class="mono">{esc(dl_text)}</text>')
    header.append(f'<text x="{fnum(p1_x + dl_lbl_x)}" y="{kpi_y + 24.5}" font-size="11.5" font-weight="600" fill="{COL_SUB}">{esc(dl_lbl)}</text>')
    header.append(f'<line x1="{fnum(p1_x + div_x)}" y1="{kpi_y + 11}" x2="{fnum(p1_x + div_x)}" y2="{kpi_y + 29}" stroke="#CBD5E1" stroke-width="1"/>')
    header.append(
        f'<g transform="translate({fnum(p1_x + heart_x)} {kpi_y + 12.5}) scale(0.64)" fill="none" stroke="#354BAB" '
        f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/></g>'
    )
    header.append(f'<text x="{fnum(p1_x + lk_val_x)}" y="{kpi_y + 25.5}" font-size="15.5" font-weight="800" fill="{COL_INK}" class="mono">{esc(likes_text)}</text>')
    header.append(f'<text x="{fnum(p1_x + lk_lbl_x)}" y="{kpi_y + 24.5}" font-size="11.5" font-weight="600" fill="{COL_SUB}">{esc(lk_lbl)}</text>')

    # Pill 2: Merged Models
    header.append(
        f'<rect x="{fnum(p2_x)}" y="{kpi_y}" width="{fnum(p2_w)}" height="{kpi_h}" rx="12" '
        f'fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD9EE" stroke-width="1" filter="url(#kpiLift)"/>'
    )
    header.append(
        f'<g transform="translate({fnum(p2_x + 18)} {kpi_y + 11.5}) scale(0.70)" fill="none" stroke="#1D3078" '
        f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="m12 3 9 4.5-9 4.5-9-4.5L12 3Z"/><path d="m3 12 9 4.5 9-4.5"/><path d="m3 16.5 9 4.5 9-4.5"/></g>'
    )
    header.append(f'<text x="{fnum(p2_x + m_num_x)}" y="{kpi_y + 25.5}" font-size="16" font-weight="800" fill="{COL_INK}" class="mono">{esc(m_num)}</text>')
    header.append(f'<text x="{fnum(p2_x + m_lbl_x)}" y="{kpi_y + 24.5}" font-size="12.2" font-weight="620" fill="{COL_SUB}">{esc(m_lbl)}</text>')

    # Pill 3: Solvers
    header.append(
        f'<rect x="{fnum(p3_x)}" y="{kpi_y}" width="{fnum(p3_w)}" height="{kpi_h}" rx="12" '
        f'fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD9EE" stroke-width="1" filter="url(#kpiLift)"/>'
    )
    header.append(
        f'<g transform="translate({fnum(p3_x + 18)} {kpi_y + 11.5}) scale(0.70)" fill="none" stroke="#0D968E" '
        f'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round">'
        f'<circle cx="6" cy="6" r="2.5"/><circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="12" r="2.5"/>'
        f'<path d="M8.5 6h2.5a3 3 0 0 1 3 3v3"/><path d="M8.5 18h2.5a3 3 0 0 0 3-3v-3"/><path d="M14 12h1.5"/></g>'
    )
    header.append(f'<text x="{fnum(p3_x + s_num_x)}" y="{kpi_y + 25.5}" font-size="16.5" font-weight="800" fill="{COL_INK}" class="mono">{esc(s_num)}</text>')
    header.append(f'<text x="{fnum(p3_x + s_lbl_x)}" y="{kpi_y + 24.5}" font-size="12.2" font-weight="620" fill="{COL_SUB}">{esc(s_lbl)}</text>')

    title_el = "Uni-merge：站在巨人肩膀上，零重训持续进化" if zh else "Uni-merge: Standing on Open Giants. Zero Retraining."
    svg_out = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{esc(title_el)}">
  <title>{esc(title_el)}</title>
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#EEF3FF"/>
      <stop offset="48%" stop-color="#F8FBFF"/>
      <stop offset="100%" stop-color="#E7F8F5"/>
    </linearGradient>
    <radialGradient id="auroraL" cx="0.14" cy="0.18" r="0.52">
      <stop offset="0%" stop-color="#354BAB" stop-opacity="0.16"/>
      <stop offset="62%" stop-color="#6B85EE" stop-opacity="0.06"/>
      <stop offset="100%" stop-color="#354BAB" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="auroraR" cx="0.88" cy="0.22" r="0.50">
      <stop offset="0%" stop-color="#1CB1A7" stop-opacity="0.20"/>
      <stop offset="62%" stop-color="#2ACDBD" stop-opacity="0.07"/>
      <stop offset="100%" stop-color="#1CB1A7" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="titleGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1D3078"/>
      <stop offset="38%" stop-color="#354BAB"/>
      <stop offset="74%" stop-color="#0D968E"/>
      <stop offset="100%" stop-color="#1CB1A7"/>
    </linearGradient>
    <linearGradient id="rim" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1D3078"/>
      <stop offset="36%" stop-color="#354BAB"/>
      <stop offset="72%" stop-color="#0D968E"/>
      <stop offset="100%" stop-color="#2ACDBD"/>
    </linearGradient>
    <radialGradient id="bloom">
      <stop offset="0%" stop-color="#1CB1A7" stop-opacity="0.28"/>
      <stop offset="100%" stop-color="#2ACDBD" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="barGen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0D968E"/>
      <stop offset="100%" stop-color="#2ACDBD"/>
    </linearGradient>
    <linearGradient id="barVert" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#1D3078"/>
      <stop offset="100%" stop-color="#354BAB"/>
    </linearGradient>
    <linearGradient id="barShimmer" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0"/>
      <stop offset="50%" stop-color="#FFFFFF" stop-opacity="0.52"/>
      <stop offset="100%" stop-color="#FFFFFF" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="ctaGrad" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#162B66"/>
      <stop offset="100%" stop-color="#1E408A"/>
    </linearGradient>
    <clipPath id="bannerClip">
      <rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="22"/>
    </clipPath>
    {"".join(bar_clips)}
    <filter id="lift" x="-20%" y="-20%" width="144%" height="152%">
      <feDropShadow dx="0" dy="4" stdDeviation="6" flood-color="#0B2B66" flood-opacity="0.08"/>
    </filter>
    <filter id="kpiLift" x="-12%" y="-25%" width="124%" height="165%">
      <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0B2B66" flood-opacity="0.06"/>
    </filter>
    {logo_defs}
  </defs>
  <style><![CDATA[
    text {{ font-family: {FONT_SANS}; }}
    text.mono {{ font-family: {FONT_MONO}; }}
    @media (prefers-reduced-motion: reduce) {{
      .anim-orb, .anim-dash, .anim-ripple, .anim-shimmer {{ opacity: 0.35; }}
    }}
  ]]></style>
  <g clip-path="url(#bannerClip)">
    <rect x="0" y="0" width="{W}" height="{H}" fill="url(#bgGrad)"/>
    <rect x="0" y="0" width="{W}" height="{H}" fill="url(#auroraL)"/>
    <rect x="0" y="0" width="{W}" height="{H}" fill="url(#auroraR)"/>
    <rect x="0" y="0" width="{W}" height="3.5" fill="url(#rim)" opacity="0.88"/>
    {"".join(header)}
    <rect x="34" y="198" width="1172" height="324" rx="18" fill="#FFFFFF" fill-opacity="0.58" stroke="#CBD9EE" stroke-opacity="0.72" stroke-width="1"/>
    <g transform="translate({tx} {ty})">
      {"".join(topo)}
    </g>
  </g>
  <rect x="0.75" y="0.75" width="{W - 1.5}" height="{H - 1.5}" rx="22" fill="none" stroke="#C5D5EC" stroke-opacity="0.82" stroke-width="1.2"/>
</svg>
'''
    return svg_out


def validate_svg(content: str) -> None:
    ET.fromstring(content.encode("utf-8"))
    low = content.lower()
    if "<script" in low:
        raise ValueError("SVG must not contain <script>")
    if "base64" in low:
        raise ValueError("SVG must not embed base64 rasters")
    stripped = content.replace("http://www.w3.org/2000/svg", "")
    if "http://" in stripped or "https://" in stripped:
        raise ValueError("SVG must not reference external HTTP(S) URLs")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch-live", action="store_true", help="Fetch live HF downloads & likes from Hugging Face API.")
    ap.add_argument("--require-live", action="store_true", help="Fail non-zero if live HF fetch fails.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for EN/ZH SVGs.")
    ap.add_argument("--stats-json", type=Path, default=None, help="Optional JSON path to read fallback / write stats.")
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH, help="Path to releases/registry.json.")
    ap.add_argument("--dl", type=int, default=None, help="Override total downloads (offline/testing).")
    ap.add_argument("--likes", type=int, default=None, help="Override total likes (offline/testing).")
    ap.add_argument("--models", type=int, default=None, help="Override merged model count.")
    ap.add_argument("--solvers", type=int, default=19, help="Solver count.")
    ap.add_argument("--timeout", type=float, default=12.0, help="Per-request HF API timeout in seconds.")
    args = ap.parse_args()

    official_ids = load_official_model_ids(args.registry)
    model_count = args.models if args.models is not None else len(official_ids)

    stats: dict[str, Any] = dict(DEFAULT_FALLBACK_STATS)
    stats["model_count"] = model_count
    stats["solvers"] = args.solvers
    if args.stats_json and args.stats_json.is_file():
        try:
            prev = json.loads(args.stats_json.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                stats.update(prev)
                stats["model_count"] = model_count
                stats["solvers"] = args.solvers
        except Exception:
            pass

    if args.fetch_live:
        try:
            live_stats = fetch_live_hf_stats(official_ids, timeout=args.timeout)
            live_stats["model_count"] = model_count
            live_stats["solvers"] = args.solvers
            stats = live_stats
        except Exception as exc:
            if args.require_live:
                print(f"[BANNER_LIVE_ERROR] {exc}", file=sys.stderr)
                sys.exit(1)
            print(f"[BANNER_LIVE_WARN] Falling back to snapshot: {exc}", file=sys.stderr)

    if args.dl is not None:
        stats["total_dl"] = args.dl
    if args.likes is not None:
        stats["total_likes"] = args.likes

    dl_text = fmt_compact(stats["total_dl"])
    likes_text = fmt_compact(stats["total_likes"])
    stats["dl_text"] = dl_text
    stats["likes_text"] = likes_text

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for zh, fname in ((False, "unimerge-banner.svg"), (True, "unimerge-banner-zh.svg")):
        svg = build_banner(
            zh=zh,
            dl_text=dl_text,
            likes_text=likes_text,
            model_count=model_count,
            solvers_count=args.solvers,
        )
        validate_svg(svg)
        out_p = args.out_dir / fname
        out_p.write_text(svg, encoding="utf-8")
        print(
            f"[BANNER_OK] {out_p} ({out_p.stat().st_size:,} bytes) | "
            f"DL={dl_text} ({stats['total_dl']:,}) Likes={likes_text} ({stats['total_likes']:,}) Models={model_count} live={stats.get('live')}"
        )

    if args.stats_json:
        args.stats_json.parent.mkdir(parents=True, exist_ok=True)
        args.stats_json.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
