"""Render an up-to-date, zero-overlap system architecture diagram for README.md."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = PROJECT_ROOT / "SYSTEM_ARCHITECTURE.png"

W, H = 2400, 1460
BG = "#f4f7fb"
WHITE = "#ffffff"
PANEL_BORDER = "#d2dde9"
NAVY = "#162d4c"
SUBTITLE = "#51667d"
BLUE_BG, BLUE_BORDER = "#e5f0ff", "#9ec0eb"
TEAL_BG, TEAL_BORDER = "#e2f5f1", "#89cbc0"
PURPLE_BG, PURPLE_BORDER = "#efe9ff", "#b8a3eb"
AMBER_BG, AMBER_BORDER = "#fff4dc", "#e3bd72"
SLATE_BG, SLATE_BORDER = "#eef2f7", "#c1cedc"
ARROW_MAIN = "#466382"
ARROW_RETURN = "#1c8579"
ARROW_TOOL = "#b57e1f"
ARROW_DATA = "#6a56b5"


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def rounded_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: str,
    outline: str,
    radius: int = 18,
    width: int = 2,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def text_center(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    fill: str = NAVY,
) -> None:
    draw.text((x, y), text, font=font, fill=fill, anchor="mm")


def arrow(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[int, int]],
    color: str = ARROW_MAIN,
    width: int = 4,
    head: int = 13,
) -> None:
    draw.line(points, fill=color, width=width, joint="curve")
    x0, y0 = points[-2]
    x1, y1 = points[-1]
    angle = math.atan2(y1 - y0, x1 - x0)
    p1 = (x1 - head * math.cos(angle - 0.52), y1 - head * math.sin(angle - 0.52))
    p2 = (x1 - head * math.cos(angle + 0.52), y1 - head * math.sin(angle + 0.52))
    draw.polygon([(x1, y1), p1, p2], fill=color)


def pill(
    draw: ImageDraw.ImageDraw,
    cx: int,
    cy: int,
    text: str,
    font: ImageFont.ImageFont,
    bg: str,
    border: str,
    fg: str,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 18, 8
    rounded_box(
        draw,
        (cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y),
        fill=bg,
        outline=border,
        radius=16,
        width=2,
    )
    text_center(draw, cx, cy, text, font, fg)


def step_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    step: str,
    heading: str,
    lines: list[str],
    fill: str,
    border: str,
    badge_font: ImageFont.ImageFont,
    head_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
) -> None:
    rounded_box(draw, box, fill=fill, outline=border, radius=18, width=2)
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    # Step badge in top-left inside card
    rounded_box(draw, (x1 + 16, y1 + 14, x1 + 60, y1 + 44), fill=WHITE, outline=border, radius=10, width=2)
    text_center(draw, x1 + 38, y1 + 29, step, badge_font, NAVY)
    text_center(draw, cx, y1 + 68, heading, head_font, NAVY)
    for idx, line in enumerate(lines):
        text_center(draw, cx, y1 + 105 + idx * 28, line, body_font, SUBTITLE)


def info_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    heading: str,
    lines: list[str],
    fill: str,
    border: str,
    head_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
) -> None:
    rounded_box(draw, box, fill=fill, outline=border, radius=18, width=2)
    x1, y1, x2, y2 = box
    cx = (x1 + x2) // 2
    start_y = y1 + (y2 - y1 - (len(lines) * 28 + 38)) // 2 + 16
    text_center(draw, cx, start_y, heading, head_font, NAVY)
    for idx, line in enumerate(lines):
        text_center(draw, cx, start_y + 38 + idx * 28, line, body_font, SUBTITLE)


def render() -> Path:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    f_title = load_font(46, bold=True)
    f_sub = load_font(23, bold=False)
    f_sec = load_font(21, bold=True)
    f_head = load_font(25, bold=True)
    f_body = load_font(19, bold=False)
    f_badge = load_font(16, bold=True)
    f_pill = load_font(17, bold=True)

    # Header
    d.text((70, 42), "VOICE SHOP AGENT", font=f_title, fill=NAVY, anchor="la")
    d.text(
        (72, 98),
        "How the system works  ·  WhatsApp voice calls, local CPU speech, pluggable LLM, SQLite records",
        font=f_sub,
        fill=SUBTITLE,
        anchor="la",
    )
    pill(d, 2110, 82, "4 vCPU · CPU-ONLY · GPL-3.0", f_pill, BLUE_BG, BLUE_BORDER, NAVY)

    # -----------------------------------------------------------------------
    # Band 01: Live Call Pipeline
    # -----------------------------------------------------------------------
    rounded_box(d, (55, 150, 2345, 670), fill=WHITE, outline=PANEL_BORDER, radius=24, width=2)
    d.text((88, 178), "01  THE LIVE CALL PIPELINE", font=f_sec, fill="#2255a4", anchor="la")
    d.text(
        (88, 210),
        "Greeting plays straight through Piper TTS with no LLM call. Interruptions enabled via Silero VAD turn strategies.",
        font=f_body,
        fill=SUBTITLE,
        anchor="la",
    )

    cards = [
        ((95, 265, 405, 445), "01", "Caller + Meta", ["WhatsApp Calling API", "audio + call webhooks", "2-step accept / reject"], BLUE_BG, BLUE_BORDER),
        ((465, 265, 775, 445), "02", "Caddy + FastAPI", ["HTTPS + HMAC check", "retry dedup · slot limit", "token-gated /browser"], BLUE_BG, BLUE_BORDER),
        ((835, 265, 1145, 445), "03", "SmallWebRTC", ["Pipecat transport", "direct media bridge", "no LiveKit required"], BLUE_BG, BLUE_BORDER),
        ((1205, 265, 1515, 445), "04", "Silero + Whisper", ["VAD: 0.4s stop, 0.6 vol", "Faster-Whisper base", "CPU int8 · 4 threads"], TEAL_BG, TEAL_BORDER),
        ((1575, 265, 1885, 445), "05", "LLM Adapter", ["Groq default (gpt-oss)", "OpenAI-compatible API", "stream + tool calling"], PURPLE_BG, PURPLE_BORDER),
        ((1945, 265, 2255, 445), "06", "Piper TTS", ["Local ONNX · CPU", "20 ms barge-in chunks", "commercial-safe voices"], TEAL_BG, TEAL_BORDER),
    ]
    for box, step, heading, lines, fill, border in cards:
        step_card(d, box, step, heading, lines, fill, border, f_badge, f_head, f_body)

    # Left-to-right forward arrows between step cards
    for i in range(len(cards) - 1):
        x_end = cards[i][0][2]
        x_start = cards[i + 1][0][0]
        arrow(d, [(x_end + 2, 355), (x_start - 2, 355)], color=ARROW_MAIN, width=4, head=12)

    # Dedicated return lane BELOW all cards (zero text overlap!)
    rounded_box(d, (250, 520, 2100, 615), fill=SLATE_BG, outline=TEAL_BORDER, radius=18, width=2)
    text_center(
        d,
        1175,
        554,
        "SPOKEN AUDIO RETURNS OVER THE SAME WEBRTC CONNECTION  (TARGET: 1.2 - 1.9 s)",
        f_sec,
        NAVY,
    )
    text_center(
        d,
        1175,
        588,
        "Per-turn call_id logs: STT, LLM TTFT, TTS & end-to-end latency  ·  phone numbers & addresses redacted",
        f_body,
        SUBTITLE,
    )
    # Clean orthogonal return arrows routed OUTSIDE card centers
    arrow(d, [(2100, 445), (2100, 520)], color=ARROW_RETURN, width=4, head=12)
    arrow(d, [(250, 520), (250, 445)], color=ARROW_RETURN, width=4, head=12)

    # -----------------------------------------------------------------------
    # Band 02: Business Knowledge, 13 Tools & SQLite Persistence
    # -----------------------------------------------------------------------
    rounded_box(d, (55, 725, 2345, 1085), fill=WHITE, outline=PANEL_BORDER, radius=24, width=2)
    d.text((88, 754), "02  BUSINESS LOGIC, 13 TOOLS & PERSISTENCE", font=f_sec, fill="#9a6700", anchor="la")
    d.text(
        (88, 786),
        "Deterministic Python handles all totals, policies, and lookups. Zero business data is hard-coded in Python.",
        font=f_body,
        fill=SUBTITLE,
        anchor="la",
    )

    # Clean vertical connector from LLM Adapter (05) down to 13 Tools box — routed in gutter between cards!
    arrow(d, [(1730, 445), (1730, 488), (2298, 488), (2298, 700), (1055, 700), (1055, 845)], color=ARROW_TOOL, width=4, head=13)
    pill(d, 1980, 488, "function / tool call", f_pill, AMBER_BG, AMBER_BORDER, "#7a5200")

    b_cards = [
        ((95, 845, 625, 1030), "YAML Single Source of Truth", ["personas/active_persona.yaml", "knowledge/business.yaml", "voice · scripts · catalog · policies · FAQ"], BLUE_BG, BLUE_BORDER),
        ((710, 845, 1400, 1030), "13 Deterministic Agent Tools", ["update_order · confirm_order · get_order_status · cancel_order", "get_product_detail · check_stock · check_open_status · get_offer_info", "get_delivery_info · save_order_note · log_complaint · request_refund · callback"], AMBER_BG, AMBER_BORDER),
        ((1485, 845, 1945, 1030), "SQLite (WAL Mode)", ["data/shop.db  (atomic txns)", "orders · complaints · refunds", "callbacks · processed_webhooks", "online backup + 90-day retention"], AMBER_BG, AMBER_BORDER),
        ((2030, 845, 2305, 1030), "Owner Alerts", ["Best-effort WhatsApp", "template / 24h rule", "never crashes call"], PURPLE_BG, PURPLE_BORDER),
    ]
    for box, heading, lines, fill, border in b_cards:
        info_card(d, box, heading, lines, fill, border, f_head, f_body)

    arrow(d, [(625, 938), (710, 938)], color=ARROW_RETURN, width=4, head=12)
    arrow(d, [(1400, 938), (1485, 938)], color=ARROW_TOOL, width=4, head=12)
    arrow(d, [(1945, 938), (2030, 938)], color=ARROW_DATA, width=4, head=12)

    # -----------------------------------------------------------------------
    # Band 03: Startup, Deployment & Reliability Operations
    # -----------------------------------------------------------------------
    rounded_box(d, (55, 1140, 2345, 1405), fill=SLATE_BG, outline=PANEL_BORDER, radius=24, width=2)
    d.text((88, 1168), "03  STARTUP, DEPLOYMENT & OBSERVABILITY", font=f_sec, fill="#2255a4", anchor="la")

    ops_cards = [
        ((95, 1218, 605, 1365), "Preload Once at Startup", ["persona + business.yaml + prompt", "Whisper base + Piper ONNX + LLM config", "fails fast on bad config or non-tool model"], WHITE, SLATE_BORDER),
        ((665, 1218, 1175, 1365), "Docker Compose + Caddy", ["voice-agent (4 vCPU · 4 GB · 1 worker)", "host networking for WebRTC UDP", "auto HTTPS proxy + STUN / optional TURN"], WHITE, SLATE_BORDER),
        ((1235, 1218, 1745, 1365), "Health & Readiness", ["GET /health  (liveness · 200 OK)", "GET /ready   (DB + LLM + capacity · 503)", "privacy-safe call_id JSON event logs"], WHITE, SLATE_BORDER),
        ((1805, 1218, 2305, 1365), "Models, CI & Tests", ["download_models.py (blocks lessac/ryan)", "GitHub Actions + pre-commit hook", "persona · orders · business · llm · failures"], WHITE, SLATE_BORDER),
    ]
    for box, heading, lines, fill, border in ops_cards:
        info_card(d, box, heading, lines, fill, border, f_head, f_body)

    for i in range(len(ops_cards) - 1):
        arrow(d, [(ops_cards[i][0][2] + 2, 1291), (ops_cards[i + 1][0][0] - 2, 1291)], color=ARROW_MAIN, width=4, head=12)

    im.save(OUT_PATH, optimize=True)
    return OUT_PATH


if __name__ == "__main__":
    out = render()
    print(f"Rendered {out} ({out.stat().st_size} bytes)")
