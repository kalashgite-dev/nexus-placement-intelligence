"""Visual system and reusable HTML/Altair components for NEXUS."""

from __future__ import annotations

import html
import math
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from .config import BRANCHES

# ---------------------------------------------------------------------------
# Icons (inline SVG, stroke = currentColor)
# ---------------------------------------------------------------------------

ICON_PATHS = {
    "users": '<path d="M16 19v-1.5a3.5 3.5 0 0 0-3.5-3.5h-5A3.5 3.5 0 0 0 4 17.5V19"/><circle cx="10" cy="8" r="3.2"/><path d="M19.5 19v-1.4a3.5 3.5 0 0 0-2.6-3.4"/><path d="M15.2 5.2a3.2 3.2 0 0 1 0 5.6"/>',
    "target": '<circle cx="12" cy="12" r="8.5"/><circle cx="12" cy="12" r="4.8"/><circle cx="12" cy="12" r="1.3" fill="currentColor" stroke="none"/>',
    "wallet": '<rect x="3" y="6" width="18" height="13" rx="3"/><path d="M3 10h18"/><circle cx="16.5" cy="14.5" r="1.2" fill="currentColor" stroke="none"/><path d="M7 6V4.8A1.8 1.8 0 0 1 8.8 3h7.4"/>',
    "pulse": '<path d="M3 12h4l2.3-6.5 4.2 13L16 12h5"/>',
    "spark": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/><path d="M18.5 15l.8 2.2 2.2.8-2.2.8-.8 2.2-.8-2.2-2.2-.8 2.2-.8.8-2.2z"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 16l9 5 9-5"/>',
    "cpu": '<rect x="6" y="6" width="12" height="12" rx="2"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>',
    "db": '<ellipse cx="12" cy="5.5" rx="8" ry="3"/><path d="M4 5.5v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/><path d="M4 11.5v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>',
    "check": '<path d="M4.5 12.5l5 5 10-11"/>',
    "arrow": '<path d="M5 12h14M13 6l6 6-6 6"/>',
    "bolt": '<path d="M13 2L4.5 13.5H11L10 22l8.5-11.5H12L13 2z"/>',
}


def svg_icon(name: str, size: int = 18, stroke_width: float = 1.7) -> str:
    path = ICON_PATHS.get(name, ICON_PATHS["spark"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{path}</svg>'
    )


# ---------------------------------------------------------------------------
# Global CSS
# ---------------------------------------------------------------------------

CSS = r"""
:root {
    --bg: #050811;
    --panel: rgba(13, 21, 38, 0.78);
    --panel-strong: rgba(16, 27, 48, 0.92);
    --line: rgba(128, 158, 208, 0.15);
    --line-soft: rgba(128, 158, 208, 0.09);
    --text: #eef4ff;
    --muted: #8b9dba;
    --dim: #5f7190;
    --cyan: #5ee7ff;
    --blue: #5b93ff;
    --violet: #a78bfa;
    --lime: #b8f26b;
    --amber: #ffc56b;
    --rose: #ff7292;
    --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    --sans: 'Space Grotesk', 'Segoe UI', system-ui, -apple-system, sans-serif;
}

html, body, .stApp, button, input, textarea, select {
    font-family: var(--sans);
}

.stApp {
    color: var(--text);
    background-color: var(--bg);
    background-image:
        radial-gradient(1100px 620px at 12% -8%, rgba(45, 122, 255, 0.17), transparent 58%),
        radial-gradient(900px 600px at 98% 2%, rgba(139, 108, 255, 0.13), transparent 56%),
        radial-gradient(800px 500px at 55% 105%, rgba(94, 231, 255, 0.05), transparent 60%),
        linear-gradient(rgba(130, 162, 215, 0.032) 1px, transparent 1px),
        linear-gradient(90deg, rgba(130, 162, 215, 0.032) 1px, transparent 1px),
        linear-gradient(180deg, #050811 0%, #070c18 48%, #050811 100%);
    background-size: auto, auto, auto, 54px 54px, 54px 54px, auto;
    background-attachment: fixed;
}

header[data-testid="stHeader"] {
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
}

[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer, .stAppDeployButton {
    display: none !important;
}

[data-testid="stSidebarCollapsedControl"] {
    background: rgba(10, 18, 33, 0.9) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    top: 0.8rem !important;
    left: 0.8rem !important;
}

.block-container {
    max-width: 1460px !important;
    padding-top: 1.35rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
}

/* ---------------- Sidebar ---------------- */

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(8, 14, 27, 0.99) 0%, rgba(5, 9, 18, 0.99) 100%) !important;
    border-right: 1px solid var(--line);
    width: 278px !important;
}

section[data-testid="stSidebar"] > div {
    width: 278px !important;
}

section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 1.35rem 1.05rem 1.2rem 1.05rem;
}

.side-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 4px 4px 18px 4px;
}

.side-mark {
    width: 40px;
    height: 40px;
    border-radius: 13px;
    display: grid;
    place-items: center;
    background: linear-gradient(140deg, rgba(94, 231, 255, 0.2), rgba(167, 139, 250, 0.16));
    border: 1px solid rgba(94, 231, 255, 0.38);
    box-shadow: 0 0 28px rgba(94, 231, 255, 0.14), inset 0 0 18px rgba(94, 231, 255, 0.08);
    color: #dffaff;
    font-family: var(--mono);
    font-weight: 600;
    font-size: 1.15rem;
    letter-spacing: -0.05em;
}

.side-brand-name {
    font-size: 1.05rem;
    font-weight: 700;
    letter-spacing: 0.13em;
    color: #f2f8ff;
    line-height: 1.1;
}

.side-brand-sub {
    display: block;
    margin-top: 4px;
    font-family: var(--mono);
    font-size: 0.57rem;
    letter-spacing: 0.11em;
    color: var(--dim);
    text-transform: uppercase;
}

.side-label {
    font-family: var(--mono);
    font-size: 0.59rem;
    letter-spacing: 0.17em;
    color: var(--dim);
    text-transform: uppercase;
    margin: 4px 6px 9px 6px;
}

section[data-testid="stSidebar"] div[role="radiogroup"] {
    gap: 5px;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] {
    width: 100%;
    margin: 0 !important;
    padding: 10px 12px !important;
    border-radius: 12px !important;
    border: 1px solid transparent;
    background: transparent;
    cursor: pointer;
    transition: background 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:hover {
    background: rgba(94, 231, 255, 0.05);
    border-color: rgba(94, 231, 255, 0.14);
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) {
    background: linear-gradient(90deg, rgba(94, 231, 255, 0.14) 0%, rgba(139, 124, 255, 0.07) 100%);
    border-color: rgba(94, 231, 255, 0.32);
    box-shadow: inset 3px 0 0 var(--cyan), 0 0 24px rgba(94, 231, 255, 0.06);
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"] p {
    font-family: var(--mono) !important;
    font-size: 0.75rem !important;
    letter-spacing: 0.015em !important;
    color: #8fa2c2 !important;
    font-weight: 500 !important;
}

section[data-testid="stSidebar"] label[data-baseweb="radio"]:has(input:checked) p {
    color: #e9f9ff !important;
}

.side-divider {
    height: 1px;
    margin: 18px 4px 14px 4px;
    background: linear-gradient(90deg, transparent, var(--line), transparent);
}

.side-foot {
    margin: 0 2px;
    padding: 14px 14px 12px 14px;
    border: 1px solid var(--line);
    border-radius: 15px;
    background: rgba(12, 21, 39, 0.65);
}

.side-foot-title {
    font-family: var(--mono);
    font-size: 0.57rem;
    letter-spacing: 0.16em;
    color: var(--dim);
    margin-bottom: 10px;
}

.side-foot-row {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    margin: 6px 0;
    font-family: var(--mono);
    font-size: 0.67rem;
}

.side-foot-row span {
    color: var(--dim);
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

.side-foot-row b {
    color: #cfe2fa;
    font-weight: 500;
}

.side-status {
    display: flex;
    align-items: center;
    gap: 7px;
    margin-top: 12px;
    padding-top: 10px;
    border-top: 1px solid var(--line-soft);
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.08em;
    color: var(--lime);
    text-transform: uppercase;
}

.side-note {
    margin: 14px 6px 0 6px;
    font-size: 0.65rem;
    line-height: 1.55;
    color: #586a86;
}

.side-copy {
    margin: 11px 6px 0 6px;
    padding-top: 10px;
    border-top: 1px solid var(--line-soft);
    font-family: var(--mono);
    font-size: 0.55rem;
    line-height: 1.55;
    letter-spacing: 0.025em;
    color: #6f83a2;
}

.site-footer {
    margin: 34px 0 8px 0;
    padding-top: 16px;
    border-top: 1px solid var(--line-soft);
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px 18px;
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.04em;
    color: #6f83a2;
}

.site-footer-links {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
}

.site-footer-links a {
    color: #8fa8c9;
    text-decoration: none;
    transition: color 0.18s ease;
}

.site-footer-links a:hover {
    color: #5ee7ff;
}

.site-footer-sep {
    color: #3d4e68;
}

.site-footer-copy {
    color: #6f83a2;
}

@media (max-width: 700px) {
    .site-footer {
        flex-direction: column;
        align-items: flex-start;
    }
}

/* ---------------- Typography & page header ---------------- */

h1, h2, h3, h4 {
    font-family: var(--sans) !important;
    color: var(--text);
}

p { color: var(--muted); }

.page-head {
    margin: 4px 0 18px 0;
}

.page-kicker {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    font-family: var(--mono);
    font-size: 0.65rem;
    letter-spacing: 0.16em;
    color: var(--cyan);
    text-transform: uppercase;
    margin-bottom: 12px;
}

.page-kicker::before {
    content: "";
    width: 22px;
    height: 1px;
    background: var(--cyan);
    opacity: 0.65;
}

.page-head h1 {
    margin: 0 0 8px 0;
    font-size: clamp(1.75rem, 2.6vw, 2.55rem);
    line-height: 1.08;
    letter-spacing: -0.035em;
    font-weight: 600;
    color: #f4f8ff;
}

.page-head p {
    margin: 0;
    max-width: 760px;
    font-size: 0.95rem;
    line-height: 1.6;
    color: var(--muted);
}

.grad-text {
    background: linear-gradient(95deg, #5ee7ff 0%, #8fb8ff 48%, #b79cff 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
}

.mono { font-family: var(--mono) !important; }

/* ---------------- Hero ---------------- */

.nexus-hero {
    position: relative;
    display: grid;
    grid-template-columns: minmax(0, 1.42fr) minmax(0, 0.88fr);
    align-items: center;
    gap: 10px;
    overflow: hidden;
    min-height: 308px;
    padding: 34px 38px 30px 38px;
    margin-bottom: 16px;
    border: 1px solid rgba(120, 160, 225, 0.19);
    border-radius: 26px;
    background:
        radial-gradient(650px 340px at 84% 38%, rgba(75, 130, 255, 0.21), transparent 66%),
        radial-gradient(480px 300px at 8% 110%, rgba(94, 231, 255, 0.09), transparent 65%),
        linear-gradient(140deg, rgba(16, 27, 49, 0.9) 0%, rgba(8, 14, 28, 0.85) 62%, rgba(11, 16, 37, 0.9) 100%);
    box-shadow: 0 28px 80px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.04);
}

.nexus-hero::before {
    content: "";
    position: absolute;
    top: 0;
    left: 38px;
    right: 38px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(94, 231, 255, 0.65), rgba(167, 139, 250, 0.45), transparent);
}

.nexus-hero::after {
    content: "";
    position: absolute;
    width: 340px;
    height: 340px;
    right: -120px;
    top: -140px;
    border-radius: 50%;
    border: 1px dashed rgba(128, 170, 240, 0.16);
    pointer-events: none;
}

.hero-copy { position: relative; z-index: 2; }

.hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 6px 11px;
    border: 1px solid rgba(94, 231, 255, 0.24);
    border-radius: 99px;
    background: rgba(94, 231, 255, 0.055);
    font-family: var(--mono);
    font-size: 0.61rem;
    letter-spacing: 0.14em;
    color: #a9ecff;
    text-transform: uppercase;
}

.pulse-dot {
    position: relative;
    display: inline-block;
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--lime);
    box-shadow: 0 0 10px rgba(184, 242, 107, 0.9);
    flex: 0 0 auto;
}

.pulse-dot::after {
    content: "";
    position: absolute;
    inset: -4px;
    border-radius: 50%;
    border: 1px solid rgba(184, 242, 107, 0.45);
    animation: pulseRing 2.4s ease-out infinite;
}

@keyframes pulseRing {
    0% { transform: scale(0.5); opacity: 0.9; }
    100% { transform: scale(1.7); opacity: 0; }
}

.hero-copy h1 {
    margin: 17px 0 12px 0;
    font-size: clamp(2.35rem, 4.25vw, 4.05rem);
    line-height: 0.99;
    letter-spacing: -0.045em;
    font-weight: 600;
    color: #f5f9ff;
}

.hero-copy p {
    margin: 0;
    max-width: 560px;
    font-size: 0.96rem;
    line-height: 1.62;
    color: #9aacc8;
}

.hero-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 20px;
}

.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 10px;
    border: 1px solid var(--line);
    border-radius: 9px;
    background: rgba(8, 14, 26, 0.56);
    font-family: var(--mono);
    font-size: 0.63rem;
    color: #a5b7d2;
    letter-spacing: 0.01em;
}

.hero-pill b { color: #e8f5ff; font-weight: 500; }

.hero-visual {
    position: relative;
    height: 252px;
    z-index: 1;
    display: flex;
    align-items: center;
    justify-content: center;
}

.orb-svg {
    width: 100%;
    max-width: 350px;
    height: auto;
    overflow: visible;
    animation: orbFloat 8s ease-in-out infinite;
}

@keyframes orbFloat {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-7px); }
}

.hero-chip {
    position: absolute;
    display: flex;
    flex-direction: column;
    gap: 3px;
    padding: 8px 11px;
    border-radius: 12px;
    border: 1px solid rgba(133, 168, 230, 0.22);
    background: rgba(8, 15, 29, 0.8);
    backdrop-filter: blur(9px);
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    font-family: var(--mono);
    line-height: 1.1;
}

.hero-chip span {
    font-size: 0.52rem;
    letter-spacing: 0.13em;
    color: #7f93b3;
    text-transform: uppercase;
}

.hero-chip b {
    font-size: 0.83rem;
    font-weight: 500;
    color: #eaf8ff;
}

.hero-chip.chip-a { top: 6px; right: 2px; }
.hero-chip.chip-b { bottom: 2px; left: -2px; }
.hero-chip.chip-c { bottom: 48px; right: -6px; }
.hero-chip.chip-c b { color: var(--lime); }

/* ---------------- KPI cards ---------------- */

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 13px;
    margin: 14px 0 4px 0;
}

.kpi-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
.kpi-grid.cols-5 { grid-template-columns: 1.3fr 1fr 1fr 1fr 1.1fr; }

.kpi-card {
    position: relative;
    overflow: hidden;
    padding: 16px 17px 15px 17px;
    border: 1px solid var(--line);
    border-radius: 17px;
    background: linear-gradient(155deg, rgba(17, 29, 52, 0.8) 0%, rgba(8, 14, 26, 0.76) 100%);
    box-shadow: 0 16px 40px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.035);
}

.kpi-card::before {
    content: "";
    position: absolute;
    width: 110px;
    height: 110px;
    top: -58px;
    right: -38px;
    border-radius: 50%;
    background: radial-gradient(circle, color-mix(in srgb, var(--accent) 26%, transparent) 0%, transparent 70%);
    pointer-events: none;
}

.kpi-card.accent-cyan { --accent: #5ee7ff; }
.kpi-card.accent-lime { --accent: #b8f26b; }
.kpi-card.accent-violet { --accent: #a78bfa; }
.kpi-card.accent-amber { --accent: #ffc56b; }
.kpi-card.accent-rose { --accent: #ff7292; }
.kpi-card.accent-blue { --accent: #6ea8ff; }

.kpi-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 10px;
}

.kpi-label {
    font-family: var(--mono);
    font-size: 0.6rem;
    letter-spacing: 0.12em;
    color: #8da1c0;
    text-transform: uppercase;
}

.kpi-icon {
    display: grid;
    place-items: center;
    width: 29px;
    height: 29px;
    border-radius: 9px;
    color: var(--accent);
    background: color-mix(in srgb, var(--accent) 10%, transparent);
    border: 1px solid color-mix(in srgb, var(--accent) 22%, transparent);
}

.kpi-value {
    font-size: 1.85rem;
    font-weight: 600;
    letter-spacing: -0.035em;
    line-height: 1.05;
    color: #f4f8ff;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-value.sm { font-size: 1.28rem; letter-spacing: -0.025em; }
.kpi-value.xs { font-size: 1.12rem; letter-spacing: -0.02em; }

.kpi-sub {
    margin-top: 7px;
    font-size: 0.72rem;
    line-height: 1.4;
    color: #7d90ae;
}

.kpi-value em {
    font-style: normal;
    font-size: 0.82rem;
    color: var(--accent);
    margin-left: 4px;
    font-family: var(--mono);
    letter-spacing: 0;
}

/* ---------------- Cards & panels ---------------- */

div[class*="st-key-card_"] {
    border: 1px solid var(--line) !important;
    border-radius: 20px !important;
    background: linear-gradient(158deg, rgba(16, 27, 48, 0.8) 0%, rgba(8, 14, 26, 0.74) 100%) !important;
    padding: 1.15rem 1.2rem 0.95rem 1.2rem !important;
    box-shadow: 0 20px 54px rgba(0, 0, 0, 0.23), inset 0 1px 0 rgba(255, 255, 255, 0.035) !important;
}

.panel {
    position: relative;
    height: 100%;
    padding: 19px 20px 18px 20px;
    border: 1px solid var(--line);
    border-radius: 20px;
    background: linear-gradient(158deg, rgba(16, 27, 48, 0.8) 0%, rgba(8, 14, 26, 0.74) 100%);
    box-shadow: 0 20px 54px rgba(0, 0, 0, 0.23), inset 0 1px 0 rgba(255, 255, 255, 0.035);
}

.panel.glow {
    border-color: rgba(94, 231, 255, 0.24);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.28), 0 0 46px rgba(94, 231, 255, 0.055);
}

.panel-head, .chart-head {
    margin-bottom: 8px;
}

.panel-head h3, .chart-head h3 {
    margin: 0;
    font-size: 1.02rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #edf5ff;
}

.panel-head p, .chart-head p {
    margin: 4px 0 0 0;
    font-size: 0.75rem;
    line-height: 1.5;
    color: #7c8fad;
}

.panel-eyebrow {
    font-family: var(--mono);
    font-size: 0.56rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 7px;
    opacity: 0.85;
}

.chart-head p { max-width: 92%; }

.section-gap { height: 14px; }

/* ---------------- Badges / pills ---------------- */

.pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 9px;
    border-radius: 99px;
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid transparent;
    white-space: nowrap;
    line-height: 1.25;
}

.pill i {
    width: 5px;
    height: 5px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 8px currentColor;
}

.pill-strong, .pill-placed {
    color: #c9f78a;
    background: rgba(184, 242, 107, 0.08);
    border-color: rgba(184, 242, 107, 0.24);
}

.pill-moderate, .pill-preview {
    color: #ffd18c;
    background: rgba(255, 197, 107, 0.08);
    border-color: rgba(255, 197, 107, 0.24);
}

.pill-risk, .pill-notplaced {
    color: #ff9ab1;
    background: rgba(255, 114, 146, 0.08);
    border-color: rgba(255, 114, 146, 0.24);
}

.pill-cyan {
    color: #a9efff;
    background: rgba(94, 231, 255, 0.07);
    border-color: rgba(94, 231, 255, 0.24);
}

.pill-violet {
    color: #c9b8ff;
    background: rgba(167, 139, 250, 0.08);
    border-color: rgba(167, 139, 250, 0.24);
}

/* ---------------- Prediction: form ---------------- */

div[data-testid="stForm"] {
    border: 1px solid rgba(124, 158, 220, 0.17) !important;
    border-radius: 22px !important;
    padding: 1.2rem 1.25rem 1.15rem 1.25rem !important;
    background: linear-gradient(160deg, rgba(15, 25, 46, 0.86) 0%, rgba(7, 13, 25, 0.8) 100%) !important;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.035);
}

.form-intro {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 11px;
}

.form-intro h3 {
    margin: 0;
    font-size: 1.08rem;
    font-weight: 600;
    color: #f0f7ff;
}

.form-intro p {
    margin: 4px 0 0 0;
    font-size: 0.75rem;
    color: #7c8fad;
    line-height: 1.45;
}

.form-divider {
    display: flex;
    align-items: center;
    gap: 9px;
    margin: 8px 0 2px 0;
    padding-top: 11px;
    border-top: 1px solid var(--line-soft);
    font-family: var(--mono);
    font-size: 0.6rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #8ea3c3;
}

.form-divider span {
    display: inline-grid;
    place-items: center;
    width: 21px;
    height: 21px;
    border-radius: 6px;
    background: rgba(94, 231, 255, 0.08);
    border: 1px solid rgba(94, 231, 255, 0.2);
    color: var(--cyan);
    font-size: 0.55rem;
    letter-spacing: 0;
}

/* ---------------- Streamlit widget overrides ---------------- */

.stWidgetLabel label p, label[data-testid="stWidgetLabel"] p {
    font-family: var(--mono) !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.085em !important;
    text-transform: uppercase;
    color: #8498b8 !important;
    font-weight: 500 !important;
}

div[data-baseweb="select"] > div {
    min-height: 42px;
    background: rgba(8, 14, 27, 0.86) !important;
    border: 1px solid rgba(124, 158, 220, 0.18) !important;
    border-radius: 11px !important;
    color: var(--text) !important;
    font-size: 0.87rem !important;
    transition: border-color 0.16s ease, box-shadow 0.16s ease;
}

div[data-baseweb="select"] > div:hover {
    border-color: rgba(94, 231, 255, 0.38) !important;
}

div[data-baseweb="select"] > div:focus-within {
    border-color: rgba(94, 231, 255, 0.65) !important;
    box-shadow: 0 0 0 3px rgba(94, 231, 255, 0.09) !important;
}

div[data-baseweb="select"] svg { color: #8ca3c4 !important; }

div[data-baseweb="popover"] [data-baseweb="menu"] {
    background: #0c162a !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
}

div[data-baseweb="popover"] [role="option"] {
    background: transparent !important;
    color: #cfe0f7 !important;
    font-size: 0.85rem !important;
}

div[data-baseweb="popover"] [role="option"]:hover,
div[data-baseweb="popover"] li[aria-selected="true"] {
    background: rgba(94, 231, 255, 0.09) !important;
}

div[data-baseweb="popover"] [role="option"] span { color: #cfe0f7 !important; }

.stTextInput div[data-baseweb="input"], .stNumberInput div[data-baseweb="input"] {
    background: rgba(8, 14, 27, 0.86) !important;
    border: 1px solid rgba(124, 158, 220, 0.18) !important;
    border-radius: 11px !important;
    color: var(--text) !important;
    min-height: 42px;
}

.stTextInput div[data-baseweb="input"]:focus-within, .stNumberInput div[data-baseweb="input"]:focus-within {
    border-color: rgba(94, 231, 255, 0.65) !important;
    box-shadow: 0 0 0 3px rgba(94, 231, 255, 0.09) !important;
}

.stTextInput input, .stNumberInput input {
    background: transparent !important;
    color: #edf5ff !important;
    font-size: 0.88rem !important;
    padding-left: 12px !important;
}

.stTextInput input::placeholder { color: #566a88 !important; }

.stNumberInput button {
    background: rgba(94, 231, 255, 0.045) !important;
    border-color: transparent !important;
    color: #8fa8c9 !important;
}

.stNumberInput button:hover {
    background: rgba(94, 231, 255, 0.12) !important;
    color: #dff8ff !important;
}

.stSlider [data-baseweb="slider"] > div > div {
    background: rgba(124, 158, 220, 0.16) !important;
}

.stSlider [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, #4d8dff, #5ee7ff) !important;
}

.stSlider [role="slider"] {
    background: #dffaff !important;
    border: 3px solid #35c8e8 !important;
    box-shadow: 0 0 0 4px rgba(94, 231, 255, 0.14), 0 0 16px rgba(94, 231, 255, 0.35) !important;
    width: 16px !important;
    height: 16px !important;
}

.stSlider [data-testid="stThumbValue"], .stSlider [data-testid="stTickBarMin"], .stSlider [data-testid="stTickBarMax"] {
    font-family: var(--mono) !important;
    color: #8da3c5 !important;
    font-size: 0.66rem !important;
    background: transparent !important;
}

.stSlider [data-testid="stTickBar"] { display: none; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    min-height: 2.55rem;
    border-radius: 11px !important;
    border: 1px solid rgba(114, 156, 224, 0.25) !important;
    background: rgba(94, 231, 255, 0.045) !important;
    color: #d8ecff !important;
    font-family: var(--sans) !important;
    font-weight: 500 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.005em;
    transition: transform 0.16s ease, border-color 0.16s ease, background 0.16s ease, box-shadow 0.16s ease;
}

.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: rgba(94, 231, 255, 0.56) !important;
    background: rgba(94, 231, 255, 0.1) !important;
    color: #f2fcff !important;
    box-shadow: 0 0 26px rgba(94, 231, 255, 0.09);
    transform: translateY(-1px);
}

.stFormSubmitButton > button, .stButton > button[kind="primary"] {
    border: none !important;
    background: linear-gradient(100deg, #5ee7ff 0%, #6ea8ff 52%, #a78bfa 100%) !important;
    color: #05101d !important;
    font-weight: 700 !important;
    letter-spacing: 0.01em;
    box-shadow: 0 12px 34px rgba(94, 231, 255, 0.2), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
}

.stFormSubmitButton > button:hover {
    filter: brightness(1.07);
    transform: translateY(-1px);
    box-shadow: 0 16px 42px rgba(94, 231, 255, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.35) !important;
}

.stFormSubmitButton > button p, .stButton > button[kind="primary"] p { color: #05101d !important; font-weight: 700 !important; }

.stTextArea textarea {
    font-family: var(--mono) !important;
    font-size: 0.82rem !important;
    line-height: 1.65 !important;
    background: rgba(5, 10, 21, 0.92) !important;
    color: #cfe7ff !important;
    border: 1px solid rgba(124, 158, 220, 0.18) !important;
    border-radius: 13px !important;
    padding: 14px 15px !important;
}

.stTextArea textarea:focus {
    border-color: rgba(94, 231, 255, 0.55) !important;
    box-shadow: 0 0 0 3px rgba(94, 231, 255, 0.08) !important;
}

.stTextArea textarea::placeholder { color: #4f6382 !important; }

div[data-testid="stDataFrame"] {
    border: 1px solid var(--line) !important;
    border-radius: 14px !important;
    overflow: hidden;
}

/* ---------------- Result layout ---------------- */

.profile-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 0 0 8px 0;
}

.profile-bar-label {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
}

.profile-bar-label b {
    font-family: var(--mono);
    font-size: 0.62rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #91a5c4;
    font-weight: 500;
}

.profile-bar-label span { font-size: 0.73rem; color: #627592; }

.result-card {
    position: relative;
    overflow: hidden;
    padding: 20px 20px 18px 20px;
    border-radius: 22px;
    border: 1px solid var(--line);
    background: linear-gradient(158deg, rgba(17, 29, 52, 0.9) 0%, rgba(7, 13, 25, 0.86) 100%);
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.045);
}

.result-card::before {
    content: "";
    position: absolute;
    inset: 0;
    background: radial-gradient(340px 220px at 12% 4%, var(--band-soft) 0%, transparent 70%);
    pointer-events: none;
}

.result-card.band-strong { --band: #b8f26b; --band-soft: rgba(184, 242, 107, 0.12); border-color: rgba(184, 242, 107, 0.22); }
.result-card.band-moderate { --band: #ffc56b; --band-soft: rgba(255, 197, 107, 0.11); border-color: rgba(255, 197, 107, 0.22); }
.result-card.band-risk { --band: #ff7292; --band-soft: rgba(255, 114, 146, 0.12); border-color: rgba(255, 114, 146, 0.24); }

.result-top {
    position: relative;
    z-index: 1;
    display: flex;
    align-items: center;
    gap: 14px;
}

.gauge {
    position: relative;
    width: 156px;
    height: 156px;
    flex: 0 0 156px;
}

.gauge svg { display: block; width: 100%; height: 100%; overflow: visible; }

.gauge-ticks {
    fill: none;
    stroke: rgba(133, 164, 215, 0.32);
    stroke-width: 1.2;
    stroke-dasharray: 1 5.4;
}

.gauge-ring {
    fill: none;
    stroke: rgba(124, 158, 220, 0.13);
    stroke-width: 11;
}

.gauge-progress {
    fill: none;
    stroke-width: 11;
    stroke-linecap: round;
    transform: rotate(-90deg);
    transform-origin: 50% 50%;
    stroke-dasharray: var(--circ);
    stroke-dashoffset: var(--offset);
    animation: gaugeSweep 1.1s cubic-bezier(0.22, 1, 0.36, 1) both;
    filter: drop-shadow(0 0 7px var(--gauge-glow, rgba(94, 231, 255, 0.35)));
}

@keyframes gaugeSweep {
    from { stroke-dashoffset: var(--circ); }
    to { stroke-dashoffset: var(--offset); }
}

.gauge-center {
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 0 26px;
}

.gauge-value {
    font-family: var(--sans);
    font-size: 2.02rem;
    font-weight: 600;
    letter-spacing: -0.05em;
    line-height: 1;
    color: #f6fbff;
    font-variant-numeric: tabular-nums;
}

.gauge-value small {
    font-size: 0.92rem;
    font-weight: 500;
    color: var(--band, #9db1ce);
    margin-left: 2px;
    letter-spacing: 0;
}

.gauge-caption {
    margin-top: 6px;
    font-family: var(--mono);
    font-size: 0.44rem;
    letter-spacing: 0.1em;
    line-height: 1.45;
    color: #7f93b2;
    text-transform: uppercase;
    max-width: 88px;
}

.result-meta { min-width: 0; flex: 1; }

.result-badges {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
    margin-bottom: 9px;
}

.result-name {
    margin: 0;
    font-size: clamp(1.24rem, 1.65vw, 1.58rem);
    line-height: 1.12;
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #f4f9ff;
    overflow-wrap: anywhere;
}

.result-sub {
    margin: 6px 0 0 0;
    font-size: 0.78rem;
    line-height: 1.5;
    color: #8fa3c2;
}

.result-sub b { color: #d6e8ff; font-weight: 500; }

.result-callout {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    margin-top: 9px;
    padding: 5px 9px;
    border-radius: 9px;
    background: color-mix(in srgb, var(--band) 9%, transparent);
    border: 1px solid color-mix(in srgb, var(--band) 25%, transparent);
    color: var(--band);
    font-family: var(--mono);
    font-size: 0.56rem;
    letter-spacing: 0.035em;
    line-height: 1.35;
    text-transform: uppercase;
}

.result-mini-grid {
    position: relative;
    z-index: 1;
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin-top: 18px;
}

.result-mini {
    padding: 11px 12px 10px 12px;
    border-radius: 13px;
    border: 1px solid var(--line-soft);
    background: rgba(7, 13, 25, 0.55);
}

.result-mini span {
    display: block;
    font-family: var(--mono);
    font-size: 0.55rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7286a6;
    margin-bottom: 6px;
}

.result-mini strong {
    display: block;
    font-size: 1.06rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #eef6ff;
    font-variant-numeric: tabular-nums;
}

.result-mini em {
    display: block;
    margin-top: 4px;
    font-style: normal;
    font-size: 0.67rem;
    color: #7a8eac;
    line-height: 1.4;
}

.result-foot {
    position: relative;
    z-index: 1;
    display: flex;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 13px;
    padding-top: 11px;
    border-top: 1px solid var(--line-soft);
    font-family: var(--mono);
    font-size: 0.57rem;
    letter-spacing: 0.05em;
    color: #607492;
    text-transform: uppercase;
}

.result-foot b { color: #8fa8c9; font-weight: 500; }

.info-banner {
    display: flex;
    align-items: flex-start;
    gap: 9px;
    margin-top: 10px;
    padding: 10px 12px;
    border: 1px dashed rgba(255, 197, 107, 0.28);
    border-radius: 11px;
    background: rgba(255, 197, 107, 0.05);
    font-size: 0.72rem;
    line-height: 1.5;
    color: #d7b887;
}

/* ---------------- Drivers & actions ---------------- */

.driver-list { margin-top: 5px; }

.driver-row {
    display: grid;
    grid-template-columns: minmax(104px, 0.95fr) minmax(60px, 1.15fr) 64px;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid var(--line-soft);
}

.driver-row:last-child { border-bottom: none; padding-bottom: 2px; }

.driver-label span {
    display: block;
    font-size: 0.78rem;
    font-weight: 500;
    color: #dce9fb;
    line-height: 1.25;
}

.driver-label em {
    display: block;
    margin-top: 2px;
    font-style: normal;
    font-family: var(--mono);
    font-size: 0.56rem;
    color: #6d82a3;
    letter-spacing: 0.01em;
}

.driver-bar {
    height: 6px;
    border-radius: 99px;
    background: rgba(124, 158, 220, 0.11);
    overflow: hidden;
}

.driver-fill {
    display: block;
    height: 100%;
    border-radius: 99px;
    min-width: 6px;
}

.driver-fill.pos { background: linear-gradient(90deg, rgba(94, 231, 255, 0.55), #b8f26b); }
.driver-fill.neg { background: linear-gradient(90deg, rgba(255, 197, 107, 0.55), #ff7292); }

.driver-points {
    text-align: right;
    font-family: var(--mono);
    font-size: 0.65rem;
    letter-spacing: -0.01em;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}

.driver-points.pos { color: #b8f26b; }
.driver-points.neg { color: #ff8da6; }

.driver-group-label {
    display: flex;
    align-items: center;
    gap: 7px;
    margin: 9px 0 2px 0;
    font-family: var(--mono);
    font-size: 0.56rem;
    letter-spacing: 0.13em;
    text-transform: uppercase;
    color: #7489a9;
}

.driver-group-label:first-child { margin-top: 1px; }

.driver-empty {
    margin: 8px 0 2px 0;
    padding: 10px 11px;
    border-radius: 10px;
    background: rgba(94, 231, 255, 0.035);
    border: 1px dashed var(--line);
    font-size: 0.72rem;
    color: #8296b4;
    line-height: 1.45;
}

.action-list { display: flex; flex-direction: column; gap: 8px; margin-top: 5px; }

.action-card {
    display: flex;
    align-items: flex-start;
    gap: 11px;
    padding: 10px 11px;
    border-radius: 12px;
    border: 1px solid var(--line-soft);
    background: rgba(7, 13, 25, 0.48);
    transition: border-color 0.16s ease, background 0.16s ease;
}

.action-card:hover {
    border-color: rgba(94, 231, 255, 0.24);
    background: rgba(94, 231, 255, 0.035);
}

.action-index {
    display: grid;
    place-items: center;
    width: 25px;
    height: 25px;
    flex: 0 0 25px;
    border-radius: 8px;
    background: rgba(94, 231, 255, 0.08);
    border: 1px solid rgba(94, 231, 255, 0.2);
    color: var(--cyan);
    font-family: var(--mono);
    font-size: 0.6rem;
}

.action-body { flex: 1; min-width: 0; }

.action-title {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
}

.action-title strong {
    font-size: 0.8rem;
    font-weight: 500;
    color: #e3efff;
}

.action-lift {
    font-family: var(--mono);
    font-size: 0.63rem;
    color: #b8f26b;
    white-space: nowrap;
}

.action-change {
    margin-top: 3px;
    font-family: var(--mono);
    font-size: 0.57rem;
    color: #7b90b0;
    letter-spacing: 0.005em;
}

.action-detail {
    margin-top: 4px;
    font-size: 0.69rem;
    line-height: 1.42;
    color: #7185a4;
}

/* ---------------- Overview: drivers panel ---------------- */

.mini-driver {
    display: grid;
    grid-template-columns: 112px minmax(50px, 1fr) 42px;
    align-items: center;
    gap: 9px;
    padding: 7px 0;
}

.mini-driver-label {
    font-size: 0.75rem;
    color: #c6d7ef;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.mini-driver-track {
    height: 6px;
    border-radius: 99px;
    background: rgba(124, 158, 220, 0.1);
    overflow: hidden;
}

.mini-driver-fill {
    display: block;
    height: 100%;
    border-radius: 99px;
    background: linear-gradient(90deg, #4f8cff, #5ee7ff 55%, #b8f26b);
}

.mini-driver-val {
    text-align: right;
    font-family: var(--mono);
    font-size: 0.62rem;
    color: #94accd;
    font-variant-numeric: tabular-nums;
}

.panel-note {
    margin-top: 11px;
    padding-top: 10px;
    border-top: 1px solid var(--line-soft);
    font-family: var(--mono);
    font-size: 0.56rem;
    line-height: 1.55;
    color: #607492;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}

/* ---------------- Tables ---------------- */

.table-scroll { overflow-x: auto; margin-top: 4px; }

table.data-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.79rem;
    min-width: 660px;
}

table.data-table th {
    padding: 8px 10px 9px 10px;
    text-align: left;
    font-family: var(--mono);
    font-size: 0.55rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #7388a9;
    font-weight: 500;
    border-bottom: 1px solid var(--line);
    white-space: nowrap;
}

table.data-table td {
    padding: 10px 10px;
    border-bottom: 1px solid var(--line-soft);
    color: #c8d9f0;
    vertical-align: middle;
    white-space: nowrap;
}

table.data-table tr:last-child td { border-bottom: none; }
table.data-table tr:hover td { background: rgba(94, 231, 255, 0.025); }

table.data-table td.strong { color: #eef6ff; font-weight: 500; }
table.data-table td.mono, table.data-table td.num { font-family: var(--mono); font-size: 0.72rem; font-variant-numeric: tabular-nums; }
table.data-table td.num { text-align: right; }
table.data-table th.num { text-align: right; }
table.data-table td.muted { color: #7f93b3; }

.student-cell {
    display: flex;
    align-items: center;
    gap: 9px;
}

.student-avatar {
    display: grid;
    place-items: center;
    width: 25px;
    height: 25px;
    flex: 0 0 25px;
    border-radius: 8px;
    background: rgba(94, 231, 255, 0.07);
    border: 1px solid rgba(94, 231, 255, 0.16);
    color: #9eeeff;
    font-family: var(--mono);
    font-size: 0.6rem;
    text-transform: uppercase;
}

.prob-cell {
    display: flex;
    align-items: center;
    gap: 8px;
}

.prob-track {
    width: 58px;
    height: 5px;
    border-radius: 99px;
    background: rgba(124, 158, 220, 0.13);
    overflow: hidden;
    flex: 0 0 58px;
}

.prob-fill { display: block; height: 100%; border-radius: 99px; }
.prob-fill.strong { background: linear-gradient(90deg, #5ee7ff, #b8f26b); }
.prob-fill.moderate { background: linear-gradient(90deg, #ffc56b, #ffe2a8); }
.prob-fill.risk { background: linear-gradient(90deg, #ff7292, #ffa6ba); }

.prob-num { font-family: var(--mono); font-size: 0.7rem; color: #d7e8fb; min-width: 44px; }

table.leaderboard { min-width: 640px; }
table.leaderboard tr.selected td { background: rgba(94, 231, 255, 0.045); }
table.leaderboard tr.selected td:first-child { box-shadow: inset 2px 0 0 var(--cyan); }
table.leaderboard td.model-name { white-space: normal; min-width: 170px; }

.model-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-weight: 500;
    color: #eef6ff;
}

.model-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: #6f86aa;
    box-shadow: 0 0 0 3px rgba(111, 134, 170, 0.12);
}

.model-dot.on {
    background: var(--lime);
    box-shadow: 0 0 9px rgba(184, 242, 107, 0.8), 0 0 0 3px rgba(184, 242, 107, 0.1);
}

.sel-tag {
    display: inline-block;
    margin-left: 7px;
    padding: 2px 6px;
    border-radius: 5px;
    background: rgba(94, 231, 255, 0.09);
    border: 1px solid rgba(94, 231, 255, 0.22);
    color: #9ceeff;
    font-family: var(--mono);
    font-size: 0.5rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    vertical-align: middle;
}

/* ---------------- Metric lab / threshold ---------------- */

.metric-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
    margin: 10px 0 12px 0;
}

.metric-tile {
    padding: 10px 11px;
    border-radius: 11px;
    border: 1px solid var(--line-soft);
    background: rgba(7, 13, 25, 0.5);
}

.metric-tile span {
    display: block;
    font-family: var(--mono);
    font-size: 0.53rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #7286a6;
    margin-bottom: 5px;
}

.metric-tile strong {
    display: block;
    font-size: 1.18rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #eef7ff;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}

.metric-tile em {
    display: block;
    margin-top: 4px;
    font-style: normal;
    font-family: var(--mono);
    font-size: 0.52rem;
    color: #6e83a3;
    line-height: 1.35;
}

.metric-tile.cyan strong { color: #9ceeff; }
.metric-tile.lime strong { color: #c9f78a; }
.metric-tile.amber strong { color: #ffd18c; }
.metric-tile.violet strong { color: #cbbaff; }

.cm-block { margin-top: 4px; }

.cm-heading {
    font-family: var(--mono);
    font-size: 0.56rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #7489a9;
    margin-bottom: 7px;
}

.cm-wrap { overflow-x: auto; }

table.cm-table {
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px;
    min-width: 320px;
}

table.cm-table th {
    padding: 2px 4px 4px 4px;
    font-family: var(--mono);
    font-size: 0.52rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #6f84a4;
    font-weight: 500;
    text-align: center;
}

table.cm-table th.row-head {
    text-align: right;
    padding-right: 6px;
    white-space: nowrap;
    width: 84px;
}

table.cm-table td {
    padding: 10px 9px;
    border-radius: 10px;
    border: 1px solid var(--line-soft);
    background: rgba(7, 13, 25, 0.52);
    vertical-align: middle;
    width: 50%;
}

table.cm-table td span {
    display: block;
    font-family: var(--mono);
    font-size: 0.5rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #7186a6;
    margin-bottom: 3px;
}

table.cm-table td strong {
    display: inline-block;
    font-size: 1.22rem;
    font-weight: 600;
    color: #ecf6ff;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}

table.cm-table td em {
    display: inline-block;
    margin-left: 5px;
    font-style: normal;
    font-family: var(--mono);
    font-size: 0.53rem;
    color: #7287a7;
}

table.cm-table td.tn { border-color: rgba(94, 231, 255, 0.14); background: rgba(94, 231, 255, 0.035); }
table.cm-table td.tn strong { color: #a9eeff; }
table.cm-table td.tp { border-color: rgba(184, 242, 107, 0.2); background: rgba(184, 242, 107, 0.045); }
table.cm-table td.tp strong { color: #c9f78a; }
table.cm-table td.fp { border-color: rgba(255, 197, 107, 0.16); background: rgba(255, 197, 107, 0.035); }
table.cm-table td.fp strong { color: #ffd18c; }
table.cm-table td.fn { border-color: rgba(255, 114, 146, 0.2); background: rgba(255, 114, 146, 0.045); }
table.cm-table td.fn strong { color: #ff9ab1; }

.threshold-note {
    margin-top: 8px;
    font-size: 0.7rem;
    line-height: 1.5;
    color: #768aa9;
}

.steps { display: flex; flex-direction: column; gap: 8px; margin-top: 6px; }

.step-row {
    display: flex;
    align-items: flex-start;
    gap: 10px;
    padding: 9px 10px;
    border: 1px solid var(--line-soft);
    border-radius: 11px;
    background: rgba(7, 13, 25, 0.42);
}

.step-num {
    display: grid;
    place-items: center;
    flex: 0 0 25px;
    width: 25px;
    height: 25px;
    border-radius: 8px;
    background: rgba(94, 231, 255, 0.07);
    border: 1px solid rgba(94, 231, 255, 0.18);
    color: var(--cyan);
    font-family: var(--mono);
    font-size: 0.58rem;
}

.step-row strong {
    display: block;
    font-size: 0.78rem;
    font-weight: 500;
    color: #e2efff;
}

.step-row p {
    margin: 3px 0 0 0;
    font-size: 0.69rem;
    line-height: 1.45;
    color: #768aa9;
}

.salary-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin-top: 11px;
    padding-top: 11px;
    border-top: 1px solid var(--line-soft);
}

.salary-strip div span {
    display: block;
    font-family: var(--mono);
    font-size: 0.52rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6f84a4;
    margin-bottom: 4px;
}

.salary-strip div b {
    font-size: 0.92rem;
    font-weight: 600;
    color: #dceeff;
    font-variant-numeric: tabular-nums;
}

/* ---------------- SQL Studio ---------------- */

.schema-panel { margin-top: 4px; }

.schema-table {
    margin-top: 9px;
    border: 1px solid var(--line-soft);
    border-radius: 12px;
    background: rgba(7, 13, 25, 0.45);
    overflow: hidden;
}

.schema-table-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 9px 11px;
    background: rgba(94, 231, 255, 0.04);
    border-bottom: 1px solid var(--line-soft);
}

.schema-table-head b {
    font-family: var(--mono);
    font-size: 0.7rem;
    color: #b9ecff;
    font-weight: 500;
}

.schema-table-head span {
    font-family: var(--mono);
    font-size: 0.52rem;
    letter-spacing: 0.08em;
    color: #6d82a3;
    text-transform: uppercase;
}

.schema-cols {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    padding: 10px 11px 11px 11px;
}

.schema-col {
    padding: 3px 7px;
    border-radius: 6px;
    border: 1px solid var(--line-soft);
    background: rgba(13, 23, 42, 0.75);
    font-family: var(--mono);
    font-size: 0.55rem;
    color: #91a7c7;
    letter-spacing: 0.01em;
}

.schema-col.key { color: #b8f26b; border-color: rgba(184, 242, 107, 0.2); background: rgba(184, 242, 107, 0.05); }

.schema-tip {
    margin-top: 11px;
    font-size: 0.68rem;
    line-height: 1.55;
    color: #6f84a4;
}

.sql-result-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin: 2px 0 8px 0;
}

.sql-result-head h3 {
    margin: 0;
    font-size: 1rem;
    font-weight: 600;
    color: #edf5ff;
}

.sql-meta {
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.06em;
    color: #7287a7;
    text-transform: uppercase;
}

.sql-error {
    padding: 13px 14px;
    border: 1px solid rgba(255, 114, 146, 0.28);
    border-radius: 12px;
    background: rgba(255, 114, 146, 0.06);
    color: #ffadc0;
    font-family: var(--mono);
    font-size: 0.72rem;
    line-height: 1.55;
}

.insight-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 2px 0 10px 0;
}

.insight-tile {
    padding: 13px 14px;
    border: 1px solid var(--line);
    border-radius: 15px;
    background: linear-gradient(155deg, rgba(16, 27, 49, 0.78), rgba(8, 14, 26, 0.7));
}

.insight-tile span {
    display: block;
    font-family: var(--mono);
    font-size: 0.55rem;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #778caa;
    margin-bottom: 6px;
}

.insight-tile strong {
    display: block;
    font-size: 1.35rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: #f1f8ff;
    font-variant-numeric: tabular-nums;
    line-height: 1.1;
}

.insight-tile em {
    display: block;
    margin-top: 5px;
    font-style: normal;
    font-size: 0.68rem;
    line-height: 1.4;
    color: #7a8eac;
}

.insight-tile strong small {
    font-family: var(--mono);
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0;
    margin-left: 4px;
    color: #93abc9;
}

.insight-tile strong small.pos { color: #b8f26b; }
.insight-tile strong small.neg { color: #ff8da6; }

/* Branch pills */
section[data-testid="stMain"] button[kind="pills"], section[data-testid="stMain"] button[kind="pillsActive"] {
    min-height: 34px !important;
    padding: 4px 12px !important;
    border-radius: 9px !important;
    font-family: var(--mono) !important;
    transition: border-color 0.16s ease, background 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}
section[data-testid="stMain"] button[kind="pills"] {
    border: 1px solid rgba(124, 158, 220, 0.2) !important;
    background: rgba(8, 14, 27, 0.75) !important;
    color: #9cb1d0 !important;
}
section[data-testid="stMain"] button[kind="pills"]:hover {
    border-color: rgba(94, 231, 255, 0.45) !important;
    background: rgba(94, 231, 255, 0.06) !important;
    color: #dff8ff !important;
}
section[data-testid="stMain"] button[kind="pillsActive"] {
    border: 1px solid rgba(94, 231, 255, 0.48) !important;
    background: rgba(94, 231, 255, 0.11) !important;
    color: #e3faff !important;
    box-shadow: 0 0 18px rgba(94, 231, 255, 0.07) !important;
}
section[data-testid="stMain"] button[kind="pills"] p, section[data-testid="stMain"] button[kind="pillsActive"] p {
    font-family: var(--mono) !important;
    font-size: 0.66rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.045em !important;
    color: inherit !important;
}

/* ---------------- Empty states & misc ---------------- */

.empty-state {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 8px;
    min-height: 170px;
    padding: 24px 20px;
    border: 1px dashed var(--line);
    border-radius: 16px;
    background: rgba(7, 13, 25, 0.35);
}

.empty-icon {
    display: grid;
    place-items: center;
    width: 42px;
    height: 42px;
    border: 1px solid rgba(94, 231, 255, 0.18);
    border-radius: 13px;
    background: rgba(94, 231, 255, 0.055);
    color: #8deaff;
    margin-bottom: 2px;
}

.empty-state b {
    font-size: 0.88rem;
    font-weight: 500;
    color: #dbe9fb;
}

.empty-state p {
    margin: 0;
    max-width: 360px;
    font-size: 0.75rem;
    line-height: 1.55;
    color: #7c90ae;
}

.filter-caption {
    font-family: var(--mono);
    font-size: 0.58rem;
    letter-spacing: 0.08em;
    color: #6f84a4;
    text-transform: uppercase;
    margin: 2px 0 8px 0;
}

/* ---------------- Responsive ---------------- */

@media (max-width: 1280px) {
    .block-container { padding-left: 1.6rem !important; padding-right: 1.6rem !important; }
}

@media (max-width: 1160px) {
    .kpi-grid.cols-5 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}

@media (max-width: 1050px) {
    .nexus-hero { grid-template-columns: 1fr; padding: 28px 26px; }
    .hero-visual { display: none; }
    .kpi-grid, .kpi-grid.cols-5 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .insight-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}

@media (max-width: 680px) {
    .block-container { padding-left: 1rem !important; padding-right: 1rem !important; }
    .kpi-grid, .kpi-grid.cols-5, .kpi-grid.cols-3 { grid-template-columns: 1fr; }
    .result-top { flex-direction: column; align-items: flex-start; }
    .result-mini-grid { grid-template-columns: 1fr; }
    .metric-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .insight-strip { grid-template-columns: 1fr; }
    .driver-row { grid-template-columns: minmax(90px, 1fr) 64px; }
    .driver-bar { display: none; }
}

@media (prefers-reduced-motion: reduce) {
    .pulse-dot::after, .orb-svg, .gauge-progress { animation: none !important; }
    * { transition: none !important; }
}
"""


def inject_css() -> None:
    st.html(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">'
    )
    # Streamlit's HTML block parser ends a <style> block at a blank line, so
    # strip blank lines while keeping all CSS rules in one block.
    compact_css = "\n".join(line for line in CSS.splitlines() if line.strip())
    st.html(f"<style>{compact_css}</style>")


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def fmt_int(value: Any) -> str:
    return f"{int(value):,}"


def fmt_lpa(value: Any, digits: int = 1) -> str:
    return f"₹{float(value):,.{digits}f}"


def fmt_feature(feature: str, value: Any) -> str:
    if feature == "cgpa":
        return f"{float(value):.2f}"
    if feature == "branch":
        return str(value)
    return f"{int(round(float(value)))}"


# ---------------------------------------------------------------------------
# Layout components
# ---------------------------------------------------------------------------

def page_header(kicker: str, title_html: str, subtitle: str) -> str:
    return (
        f'<div class="page-head">'
        f'<div class="page-kicker">{esc(kicker)}</div>'
        f"<h1>{title_html}</h1>"
        f"<p>{subtitle}</p>"
        f"</div>"
    )


def panel_header(title: str, subtitle: str = "", eyebrow: str = "", right: str = "") -> str:
    parts = ['<div class="chart-head">']
    if eyebrow:
        parts.append(f'<div class="panel-eyebrow">{esc(eyebrow)}</div>')
    parts.append(f"<h3>{title}</h3>")
    if subtitle:
        parts.append(f"<p>{subtitle}</p>")
    parts.append("</div>")
    return "".join(parts)


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    icon: str = "spark",
    accent: str = "cyan",
    size: str = "",
) -> str:
    cls = f"kpi-value {size}".strip()
    return (
        f'<div class="kpi-card accent-{accent}">'
        f'<div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
        f'<span class="kpi-icon">{svg_icon(icon, 15)}</span></div>'
        f'<div class="{cls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def kpi_grid(cards: list[str]) -> str:
    cols = min(max(len(cards), 1), 5)
    return f'<div class="kpi-grid cols-{cols}">{"".join(cards)}</div>'


def empty_state(title: str, text: str, icon: str = "spark") -> str:
    return (
        f'<div class="empty-state"><div class="empty-icon">{svg_icon(icon, 19)}</div>'
        f"<b>{esc(title)}</b><p>{esc(text)}</p></div>"
    )


def gauge_svg(probability: float, band_key: str, color: str) -> str:
    p = min(max(float(probability), 0.0), 1.0)
    radius = 78.0
    circumference = 2.0 * math.pi * radius
    offset = circumference * (1.0 - p)
    grad_id = f"gaugeGrad_{band_key}"
    return (
        f'<div class="gauge" style="--gauge-glow: color-mix(in srgb, {color} 36%, transparent);">'
        f'<svg viewBox="0 0 200 200" role="img" aria-label="Placement probability {p * 100:.1f} percent">'
        f"<defs><linearGradient id=\"{grad_id}\" x1=\"0%\" y1=\"0%\" x2=\"100%\" y2=\"100%\">"
        f'<stop offset="0%" stop-color="{color}" stop-opacity="0.55"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="1"/>'
        f"</linearGradient></defs>"
        f'<circle class="gauge-ticks" cx="100" cy="100" r="88"/>'
        f'<circle class="gauge-ring" cx="100" cy="100" r="78"/>'
        f'<circle class="gauge-progress" cx="100" cy="100" r="78" stroke="url(#{grad_id})" '
        f'style="--circ:{circumference:.2f}; --offset:{offset:.2f};"/>'
        f"</svg>"
        f'<div class="gauge-center"><span class="gauge-value">{p * 100:.1f}<small>%</small></span>'
        f'<span class="gauge-caption">Placement probability</span></div>'
        f"</div>"
    )


def risk_pill(band: dict[str, Any]) -> str:
    return f'<span class="pill pill-{band["key"]}"><i></i>{esc(band["label"])}</span>'


def driver_rowsHtml(items: list[dict[str, Any]], kind: str) -> str:
    if not items:
        return ""
    max_abs = max(abs(item["delta"]) for item in items) or 0.01
    rows = []
    for item in items:
        width = max(6.0, min(100.0, abs(item["delta"]) / max_abs * 100.0))
        pts = item["delta"] * 100.0
        sign = "+" if pts >= 0 else "−"
        rows.append(
            f'<div class="driver-row">'
            f'<div class="driver-label"><span>{esc(item["label"])}</span>'
            f'<em>Now {esc(fmt_feature(item["feature"], item["current"]))} · typical {esc(fmt_feature(item["feature"], item["reference"]))}</em></div>'
            f'<div class="driver-bar"><span class="driver-fill {kind}" style="width:{width:.0f}%"></span></div>'
            f'<div class="driver-points {kind}">{sign}{abs(pts):.1f} pts</div>'
            f"</div>"
        )
    return "".join(rows)


def recent_predictions_html(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return empty_state(
            "No saved predictions yet",
            "Open Predict Student and submit a profile. Every saved call appears here with its probability, call and projected package.",
            "target",
        )

    rows_html = []
    for _, row in df.iterrows():
        probability = float(row["probability"])
        band_key = str(row.get("risk_band") or "moderate")
        placed = int(row["placed_prediction"]) == 1
        call_cls = "placed" if placed else "notplaced"
        call_label = "Placed" if placed else "At risk"
        band_label = {"strong": "Strong", "moderate": "Moderate", "risk": "Risk"}.get(band_key, "Moderate")
        name = row.get("student_name") or "Unnamed student"
        name = str(name)
        initials = "".join(part[0] for part in name.replace("-", " ").split()[:2]).upper() or "ST"
        try:
            when = pd.to_datetime(row["created_at"]).strftime("%d %b · %H:%M")
        except Exception:
            when = str(row["created_at"])
        branch = str(row["branch"])
        rows_html.append(
            f"<tr>"
            f'<td class="strong"><div class="student-cell"><span class="student-avatar">{esc(initials[:2])}</span><span>{esc(name[:34])}</span></div></td>'
            f'<td class="mono">{esc(branch)}</td>'
            f'<td><div class="prob-cell"><span class="prob-track"><span class="prob-fill {band_key}" style="width:{probability * 100:.0f}%"></span></span>'
            f'<span class="prob-num">{probability * 100:.1f}%</span></div></td>'
            f'<td><span class="pill pill-{call_cls}"><i></i>{call_label}</span></td>'
            f'<td class="mono">{fmt_lpa(row["projected_salary_lpa"])} LPA</td>'
            f'<td class="muted mono" style="font-size:.67rem;">{esc(when)}</td>'
            f"</tr>"
        )
    return (
        '<div class="table-scroll"><table class="data-table">'
        "<thead><tr><th>Student</th><th>Branch</th><th>Placement probability</th><th>Decision</th><th>Projected CTC</th><th>Saved</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


# ---------------------------------------------------------------------------
# Altair styling helpers
# ---------------------------------------------------------------------------

BRANCH_COLORS = ["#5ee7ff", "#6ea8ff", "#8b9cff", "#a78bfa", "#c084fc", "#f472b6"]


def style_chart(chart: alt.TopLevelMixin, height: int = 290) -> alt.TopLevelMixin:
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            grid=True,
            gridColor="rgba(124, 150, 190, 0.10)",
            gridDash=[3, 3],
            domainColor="rgba(124, 150, 190, 0.16)",
            tickColor="rgba(124, 150, 190, 0.16)",
            labelColor="#8b9dba",
            labelFont="Space Grotesk",
            labelFontSize=11,
            titleColor="#7388a8",
            titleFont="Space Grotesk",
            titleFontSize=11,
            titleFontWeight="normal",
            labelPadding=8,
            titlePadding=12,
        )
        .configure_legend(
            labelColor="#aab8cf",
            titleColor="#8b9dba",
            labelFont="Space Grotesk",
            titleFont="Space Grotesk",
            orient="top",
            direction="horizontal",
            symbolType="circle",
            labelFontSize=11,
            titleFontSize=11,
            padding=10,
            offset=4,
        )
        .configure_title(
            color="#eef4ff",
            font="Space Grotesk",
            fontSize=13,
            fontWeight=600,
            anchor="start",
            offset=10,
        )
    )


def chart_card(
    key: str,
    title: str,
    subtitle: str,
    chart: alt.TopLevelMixin,
    eyebrow: str = "",
) -> None:
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(panel_header(title, subtitle, eyebrow), unsafe_allow_html=True)
        st.altair_chart(chart, width="stretch", theme=None)
