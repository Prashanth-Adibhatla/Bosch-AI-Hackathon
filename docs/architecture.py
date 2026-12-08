"""Draws docs/architecture.svg.

    python docs/architecture.py
    rsvg-convert -w 2400 docs/architecture.svg -o docs/architecture.png
"""
from html import escape
from pathlib import Path

W, H = 1600, 1190
INK, SOFT, LINE = "#1f2328", "#57606a", "#6e7781"
LLM, CODE, DATA = ("#e7f0fd", "#257de0"), ("#f3f4f6", "#8c959f"), ("#e8f6ef", "#2a9d6f")
out = []


def text(x, y, s, size=17, weight=400, color=INK, anchor="middle", mono=False):
    font = "Menlo, Consolas, monospace" if mono else "Helvetica, Arial, sans-serif"
    out.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')


def lane(y, h, title):
    out.append(f'<rect x="30" y="{y}" width="{W - 60}" height="{h}" rx="14" fill="#fbfbfa" stroke="#d8dee4"/>')
    text(50, y + 30, title, 18, 700, SOFT, "start")


def box(x, y, w, h, title, lines=(), style=CODE, tag=None):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{style[0]}" stroke="{style[1]}" stroke-width="2"/>')
    top = y + h / 2 - (len(lines) * 21 + (18 if tag else 0)) / 2 + 6
    text(x + w / 2, top, title, 19, 700)
    if tag:
        text(x + w / 2, top + 20, tag, 14, 700, style[1] if style is not CODE else SOFT)
    for k, s in enumerate(lines):
        text(x + w / 2, top + (20 if tag else 0) + 22 + k * 21, s, 15, color=SOFT)


def arrow(points, both=False, dash=False):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    out.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="2.5" marker-end="url(#a)"' + (' marker-start="url(#b)"' if both else "") + (' stroke-dasharray="7 5"' if dash else "") + "/>")


text(W / 2, 44, "LogPulse: current architecture (Milestones 1 and 2)", 28, 700)
for k, (name, s) in enumerate((("LLM agent (Gemini)", LLM), ("Code, no LLM", CODE), ("Data", DATA))):
    x = 520 + k * 210
    out.append(f'<rect x="{x}" y="62" width="20" height="20" rx="4" fill="{s[0]}" stroke="{s[1]}" stroke-width="2"/>')
    text(x + 28, 78, name, 15, color=SOFT, anchor="start")

lane(100, 190, "1  Read the log")
box(60, 150, 290, 115, "Log", ["BGL, OpenStack, JSON,", "CSV or timestamped text"], DATA)
box(430, 150, 350, 115, "Parser", ["finds format, time, component, level,", "message types (Drain3) and metrics"], tag="CODE")
box(860, 150, 290, 115, "Structured log", ["events, metrics, message types"], DATA)
box(1250, 150, 290, 115, "User", ["own limits: “CPU above 80%”", "questions in the chat"], DATA)
arrow([(350, 207), (424, 207)])
arrow([(780, 207), (854, 207)])

lane(325, 330, "2  Agents (LangGraph)")
box(60, 375, 260, 110, "Detective", ["chooses tools, investigates"], LLM, "LLM AGENT")
box(390, 375, 230, 110, "Safety check", ["runs detection if skipped"], tag="CODE")
box(690, 375, 260, 110, "Advisor", ["explains, suggests actions"], LLM, "LLM AGENT")
box(690, 525, 260, 110, "Assistant", ["answers chat questions"], LLM, "LLM AGENT")
box(1050, 375, 220, 260, "Skeptic", ["checks citations,", "numbers, times and", "names in every claim"], tag="CODE")
box(1340, 375, 200, 260, "Dashboard", ["Streamlit", "", "level, claims,", "evidence, charts"], tag="CODE")
arrow([(320, 430), (384, 430)])
arrow([(620, 430), (684, 430)])
arrow([(950, 415), (1044, 415)])
arrow([(1050, 450), (956, 450)], dash=True)
text(1000, 472, "bad claims,", 13, color=SOFT)
text(1000, 488, "once", 13, color=SOFT)
arrow([(950, 580), (1044, 580)])
arrow([(1270, 505), (1334, 505)])
text(60, 555, "Analysis: Detective, then Advisor.", 15, color=SOFT, anchor="start")
text(60, 579, "Chat: Assistant only.", 15, color=SOFT, anchor="start")
text(60, 603, "No Gemini? The same tools run in a fixed order.", 15, color=SOFT, anchor="start")
arrow([(1005, 265), (1005, 319)])
arrow([(1395, 265), (1395, 319)])

lane(715, 245, "3  Toolbox: 13 tools. Code calculates every number and sets Normal, Suspicious or Critical")
groups = [("Look", ["get_overview", "get_top_messages", "search_logs", "get_lines_around"]),
          ("Detect", ["detect_anomalies", "find_new_messages", "find_stuck_operations", "check_limit", "get_metric_trend"]),
          ("Investigate", ["explain_anomaly", "compare_components"]), ("Advise", ["find_similar_incidents", "suggest_actions"])]
for k, (name, tools) in enumerate(groups):
    x = 60 + k * 375
    out.append(f'<rect x="{x}" y="765" width="355" height="175" rx="10" fill="{CODE[0]}" stroke="{CODE[1]}" stroke-width="2"/>')
    text(x + 18, 793, name, 18, 700, anchor="start")
    for j, t in enumerate(tools):
        text(x + 18, 820 + j * 24, t, 16, anchor="start", mono=True)
arrow([(500, 661), (500, 709)], both=True)
text(516, 691, "agents call tools; every result is kept as evidence E1, E2, ...", 15, color=SOFT, anchor="start")

lane(1015, 150, "4  Prepared in advance")
for k, (name, lines) in enumerate((("Random Forest + SHAP", ["BGL, trained on days 1-90"]), ("Known messages", ["537 BGL types,", "72 routine OpenStack messages"]),
                                   ("ChromaDB", ["696 past BGL incidents"]), ("Action rules", ["written by hand"]))):
    box(60 + k * 375, 1058, 355, 90, name, lines, DATA)
arrow([(800, 1015), (800, 966)])

head = ('<marker id="{}" viewBox="0 0 10 10" refX="{}" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="{}" fill="' + LINE + '"/></marker>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><defs>' + head.format("a", 8, "M0,0 L10,5 L0,10 z") + head.format("b", 2, "M10,0 L0,5 L10,10 z")
       + f'</defs><rect width="{W}" height="{H}" fill="white"/>' + "\n".join(out) + "</svg>\n")
Path(__file__).with_name("architecture.svg").write_text(svg, encoding="utf-8")
