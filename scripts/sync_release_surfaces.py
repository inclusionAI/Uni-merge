#!/usr/bin/env python3
"""Render all Uni-merge release surfaces from releases/registry.json (Single Source of Truth).

Updates marked regions across:
  1. README.md          (English News, Tip, Featured Models tables)
  2. README_ZH.md       (Chinese News, Tip, Featured Models tables)
  3. docs/index.html    (Hero model KPI, Release Cadence, Spotlight Models card,
                         extra series JSON payload, GGUF_REPOS map, RELEASE_SERIES entries)

Usage:
  python3 scripts/sync_release_surfaces.py          # Render & write all surfaces
  python3 scripts/sync_release_surfaces.py --check  # Fail non-zero if any surface is stale
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "releases/registry.json"


def replace_block(text: str, start_marker: str, end_marker: str, payload: str, *, target: str) -> str:
    pattern = re.compile(
        re.escape(start_marker) + r".*?" + re.escape(end_marker),
        flags=re.S,
    )
    if not pattern.search(text):
        raise ValueError(f"Missing marker pair {start_marker!r} .. {end_marker!r} in {target}")
    replacement = f"{start_marker}\n{payload}\n{end_marker}"
    return pattern.sub(lambda _: replacement, text, count=1)


def count_checkpoints(reg: dict[str, Any]) -> int:
    seen: set[str] = set()
    for ser in reg["series"]:
        for cp in ser.get("checkpoints", []):
            seen.add(cp["repo_id"])
    return len(seen)


def render_news_bullets(reg: dict[str, Any], lang: str) -> str:
    key = "zh" if lang == "zh" else "en"
    return "\n".join(f"- `[{item['date']}]` {item[key]}" for item in reg["model_news"])


def render_models_tip(reg: dict[str, Any], lang: str) -> str:
    n = count_checkpoints(reg)
    if lang == "zh":
        return (
            f"> [!TIP]\n"
            f"> **如何挑选 {n} 款已发布模型？** 追求大模型旗舰通用+推理选 **[Qwen3.8-27B 十合一](#qwen38-27b-10in1)**；"
            f"专注端侧超大规模多专家（24/32 合一）选 **[Domain-Mix 24/32-in-1 (0.8B)](#domain-mix-24-32in1)**；"
            f"专注机器人与 3D 具身空间感知选 **[Embodied-9in1](#embodied-9in1)**；"
            f"需要稀疏 MoE 架构选 **[Qwen4-MoE 10-in-1](#qwen4-moe-10in1)**；"
            f"轻量级 0.8B–9B 端侧覆盖通用 + 垂类选 **[Domain-Mix 16-in-1](#domain-mix-16in1)**，纯净通用推理选 **[General-10in1](#general-10in1)**。\n"
            f"> 下表与[项目主页]({reg['homepage_url']}#models)保持一致：按类别展示相对官方基座的**平均涨点（`+Δ`）**与代表 Benchmark 跃迁；"
            f"完整按类别逐项涨分明细（`类别 | Benchmark | Base | UniMerge | Δ`）详见各 [HuggingFace 模型卡]({reg['collection_url']}) 与项目主页交互浏览器。"
        )
    return (
        f"> [!TIP]\n"
        f"> **Which of the {n} released checkpoints should I use?** Choose **[Qwen3.8-27B 10-in-1](#qwen38-27b-10in1)** for 27B dense flagship reasoning & multimodal balance, "
        f"**[Domain-Mix 24/32-in-1 (0.8B)](#domain-mix-24-32in1)** for ultra-scale edge merging (up to 32 specialists in 1.75 GB), "
        f"**[Embodied-9in1](#embodied-9in1)** for 3D embodied & spatial perception, "
        f"**[Qwen4-MoE 10-in-1](#qwen4-moe-10in1)** for Sparse-MoE efficiency, "
        f"**[Domain-Mix 16-in-1](#domain-mix-16in1)** for broadest 0.8B–9B General + Vertical coverage, "
        f"or **[General-10in1](#general-10in1)** for peak 0.8B–9B general & reasoning gains.\n"
        f"> Tables below mirror our [Project Page]({reg['homepage_url']}#models): each cell reports **category-level average gain vs Base** (`+Δ` across improved benchmarks) alongside top benchmark jumps. "
        f"Full positive-gain breakdowns (`Category | Benchmark | Base | UniMerge | Δ vs Base`) live in each [HuggingFace model card]({reg['collection_url']}) and the interactive explorer."
    )


def render_featured_tables(reg: dict[str, Any], lang: str) -> str:
    zh = lang == "zh"
    blocks: list[str] = []
    for ser in reg["series"]:
        if not ser.get("featured_in_readme"):
            continue
        tbl = ser["readme_table"]
        title = tbl["title_zh"] if zh else tbl["title_en"]
        gen_col = tbl["general_col_zh"] if zh else tbl["general_col_en"]
        spec_cols = tbl["specialist_cols_zh"] if zh else tbl["specialist_cols_en"]
        m_hdr = "模型" if zh else "Model"
        avg_hdr = "平均涨点<br><sub>（vs Base）</sub>" if zh else "Avg Gain<br><sub>(vs Base)</sub>"
        g_hdr = "通用 Benchmark" if zh else "General Benchmarks"
        s_hdr = "专家 Benchmark" if zh else "Specialist Benchmarks"

        rows_html: list[str] = []
        for r in tbl["rows"]:
            repo_id = r["repo_id"]
            name = r["name_zh"] if zh else r["name_en"]
            sub = r["sub_zh"] if zh else r["sub_en"]
            avg = r["avg_zh"] if zh else r["avg_en"]
            cells = r["cells_zh"] if zh else r["cells_en"]
            hf_url = f"https://huggingface.co/{repo_id}"
            gguf_url = f"{hf_url}/tree/main/gguf"
            tds = "\n".join(f'      <td align="center">{c}</td>' for c in cells)
            rows_html.append(
                f"    <tr>\n"
                f'      <td align="left"><a href="{hf_url}"><strong>{name}</strong></a> · <a href="{gguf_url}">GGUF</a><br><sub>{sub}</sub></td>\n'
                f'      <td align="center">{avg}</td>\n'
                f"{tds}\n"
                f"    </tr>"
            )

        spec_ths = "\n".join(f'      <th align="center">{c}</th>' for c in spec_cols)
        blocks.append(
            f'<a id="{ser["anchor"]}"></a>\n'
            f"### {title}\n\n"
            f"<table>\n"
            f"  <thead>\n"
            f"    <tr>\n"
            f'      <th rowspan="2" align="left">{m_hdr}</th>\n'
            f'      <th rowspan="2" align="center">{avg_hdr}</th>\n'
            f'      <th align="center">{g_hdr}</th>\n'
            f'      <th colspan="{len(spec_cols)}" align="center">{s_hdr}</th>\n'
            f"    </tr>\n"
            f"    <tr>\n"
            f'      <th align="center">{gen_col}</th>\n'
            f"{spec_ths}\n"
            f"    </tr>\n"
            f"  </thead>\n"
            f"  <tbody>\n"
            + "\n".join(rows_html)
            + "\n  </tbody>\n</table>"
        )
    return "\n\n".join(blocks)


def render_html_hero_kpi(reg: dict[str, Any]) -> str:
    n = count_checkpoints(reg)
    title_str = f"{n} open-weight unified merged models on HuggingFace (0.8B 24/32-in-1 + Qwen3.8-27B + Embodied-9in1 + MoE 35B-A3B + Dense 0.8B–9B)"
    return (
        f'        <a class="hero-kpi is-models" id="kpi-models" href="#models" title="{html.escape(title_str, quote=True)}">\n'
        f'          <span class="kpi-ico" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="m12 3 9 4.5-9 4.5-9-4.5L12 3Z"/><path d="m3 12 9 4.5 9-4.5"/><path d="m3 16.5 9 4.5 9-4.5"/></svg></span>\n'
        f'          <strong id="hf-models-val" data-count="{n}">{n}</strong>\n'
        f'          <span class="kpi-sub" data-zh="融合模型">Merged Models</span>\n'
        f"        </a>"
    )


def render_html_cadence(reg: dict[str, Any]) -> str:
    parts = [
        '        <span class="rp-beam" aria-hidden="true"></span>',
        '        <span class="rp-kicker" data-zh="发版节奏">RELEASE CADENCE</span>',
    ]
    nodes = reg["cadence_nodes"]
    for idx, node in enumerate(nodes):
        cls = ("rp-node " + node.get("cls", "")).strip()
        if node.get("live"):
            parts.append(
                f'        <span class="{cls}"><span class="rp-live-beacon" aria-hidden="true"><b></b></span>'
                f'<span data-zh="{html.escape(node["zh"], quote=True)}">{html.escape(node["en"])}</span></span>'
            )
        else:
            zh_attr = f' data-zh="{html.escape(node["zh"], quote=True)}"' if node["zh"] != node["en"] else ""
            parts.append(f'        <span class="{cls}"{zh_attr}>{html.escape(node["en"])}</span>')
        if idx < len(nodes) - 1:
            wcls = "rp-wire" if idx == 0 else f"rp-wire w{idx + 1}"
            parts.append(f'        <span class="{wcls}" aria-hidden="true"></span>')
    return "\n".join(parts)


def render_html_spotlight_card(reg: dict[str, Any]) -> str:
    n = count_checkpoints(reg)
    lis = "\n".join(
        f'            <li data-zh-html="{html.escape(b["zh_html"], quote=True)}">{b["en_html"]}</li>'
        for b in reg["spotlight_bullets"]
    )
    jumps = "\n".join(
        f'            <a href="#models" data-series="{html.escape(j["series"], quote=True)}"'
        + (f' data-zh="{html.escape(j["zh"], quote=True)}"' if j["zh"] != j["en"] else "")
        + f'>{html.escape(j["en"])}</a>'
        for j in reg["spotlight_jumps"]
    )
    return (
        f'          <div class="rel-head"><span class="rel-badge" data-zh="融合模型">MODELS</span><span class="rel-new">NEW</span></div>\n'
        f'          <h3 data-zh="{n} 款开源融合模型（全系含官方 imatrix GGUF）">{n} Open-Weight Models (+ Official imatrix GGUF)</h3>\n'
        f"          <ul>\n"
        f"{lis}\n"
        f"          </ul>\n"
        f'          <div class="release-links">\n'
        f"{jumps}\n"
        f'            <a class="button btn-hf" href="{reg["collection_url"]}" target="_blank" rel="noopener noreferrer" data-zh="HF 模型合集 ↗">HF Collection ↗</a>\n'
        f"          </div>"
    )


def render_html_extra_data(reg: dict[str, Any]) -> str:
    payload: dict[str, Any] = {}
    for ser in reg["series"]:
        if ser.get("embed_mode") == "extra":
            payload[ser["id"]] = ser["extra_models_data"]
    raw_json = json.dumps(payload, indent=2, ensure_ascii=False).replace("</", "<\\/")
    return f'<script type="application/json" id="model-data-extra">\n{raw_json}\n</script>'


def render_html_gguf_repos(reg: dict[str, Any]) -> str:
    mapping: dict[str, str] = {}
    for ser in reg["series"]:
        for cp in ser.get("checkpoints", []):
            if cp.get("has_gguf"):
                rid = cp["repo_id"]
                mapping[rid] = f"{rid}/tree/main/gguf"
    lines = ["const GGUF_REPOS = Object.freeze(" + json.dumps(mapping, indent=2, ensure_ascii=False) + ");"]
    return "\n".join(lines)


def render_html_extra_series(reg: dict[str, Any]) -> str:
    entries: list[str] = []
    for ser in reg["series"]:
        if ser.get("embed_mode") != "extra":
            continue
        sid = json.dumps(ser["id"], ensure_ascii=False)
        lbl = json.dumps(ser["label"], ensure_ascii=False)
        pos = json.dumps(ser["positioning"], ensure_ascii=False)
        dscale = json.dumps(ser["defaultScale"], ensure_ascii=False)
        rnote = json.dumps(ser["rosterNote"], ensure_ascii=False)
        sord = json.dumps(ser["scaleOrder"], ensure_ascii=False)
        settings = json.dumps(ser["settings"], ensure_ascii=False)
        entries.append(
            f"  {sid}: Object.freeze({{\n"
            f"    label: {lbl}, positioning: {pos}, models: modelDataExtra[{sid}], defaultScale: {dscale},\n"
            f"    experts: {int(ser['experts'])}, rosterNote: {rnote},\n"
            f"    scaleOrder: {sord},\n"
            f"    settings: {settings}\n"
            f"  }}),"
        )
    return "\n".join(entries)


def sync_all(check_only: bool = False) -> list[str]:
    reg = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    changed: list[str] = []

    for rel, lang in (("README.md", "en"), ("README_ZH.md", "zh")):
        p = REPO_ROOT / rel
        orig = p.read_text(encoding="utf-8")
        cur = replace_block(
            orig,
            "<!-- releases:news-models:start -->",
            "<!-- releases:news-models:end -->",
            render_news_bullets(reg, lang),
            target=rel,
        )
        cur = replace_block(
            cur,
            "<!-- releases:models-tip:start -->",
            "<!-- releases:models-tip:end -->",
            render_models_tip(reg, lang),
            target=rel,
        )
        cur = replace_block(
            cur,
            "<!-- releases:models-featured:start -->",
            "<!-- releases:models-featured:end -->",
            render_featured_tables(reg, lang),
            target=rel,
        )
        if cur != orig:
            changed.append(rel)
            if not check_only:
                p.write_text(cur, encoding="utf-8")

    html_rel = "docs/index.html"
    hp = REPO_ROOT / html_rel
    horig = hp.read_text(encoding="utf-8")
    hcur = replace_block(
        horig,
        "<!-- releases:hero-models-kpi:start -->",
        "<!-- releases:hero-models-kpi:end -->",
        render_html_hero_kpi(reg),
        target=html_rel,
    )
    hcur = replace_block(
        hcur,
        "<!-- releases:cadence:start -->",
        "<!-- releases:cadence:end -->",
        render_html_cadence(reg),
        target=html_rel,
    )
    hcur = replace_block(
        hcur,
        "<!-- releases:models-card:start -->",
        "<!-- releases:models-card:end -->",
        render_html_spotlight_card(reg),
        target=html_rel,
    )
    hcur = replace_block(
        hcur,
        "<!-- releases:extra-data:start -->",
        "<!-- releases:extra-data:end -->",
        render_html_extra_data(reg),
        target=html_rel,
    )
    hcur = replace_block(
        hcur,
        "/* releases:gguf:start */",
        "/* releases:gguf:end */",
        render_html_gguf_repos(reg),
        target=html_rel,
    )
    hcur = replace_block(
        hcur,
        "/* releases:extra-series:start */",
        "/* releases:extra-series:end */",
        render_html_extra_series(reg),
        target=html_rel,
    )
    if hcur != horig:
        changed.append(html_rel)
        if not check_only:
            hp.write_text(hcur, encoding="utf-8")

    return changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Sync Uni-merge release surfaces from releases/registry.json.")
    ap.add_argument("--check", action="store_true", help="Exit 1 if any surface differs from rendered output.")
    args = ap.parse_args()

    changed = sync_all(check_only=args.check)
    if args.check:
        if changed:
            print(f"[RELEASE_SYNC_OUT_OF_DATE] stale files: {changed}", file=sys.stderr)
            sys.exit(1)
        print("[RELEASE_SYNC_OK] README.md, README_ZH.md, and docs/index.html match releases/registry.json.")
        return

    if changed:
        print(f"[RELEASE_SYNC_UPDATED] updated: {changed}")
    else:
        print("[RELEASE_SYNC_OK] all surfaces already up to date.")


if __name__ == "__main__":
    main()
