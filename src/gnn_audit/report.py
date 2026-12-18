"""Report rendering: terminal summary, HTML, Markdown and JSON."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .core import format_adjusted
from .core import Check, GraphData, collect_stats, normalise, run_checks

_LEVEL_ICON = {"error": "✗", "warning": "!", "info": "·"}
_LEVEL_COLOR = {"error": "#c0392b", "warning": "#d48806", "info": "#5d6d7e"}


class Report:
    """Result of :func:`gnn_audit.audit`."""

    def __init__(self, checks: list[Check], stats: dict, task: str):
        self.checks = checks
        self.stats = stats
        self.task = task

    # ------------------------------------------------------------- summary
    @property
    def errors(self) -> list[Check]:
        return [c for c in self.checks if c.level == "error"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.level == "warning"]

    @property
    def score(self) -> int:
        """Integrity score for observed checks only."""
        return max(0, 100 - sum(c.penalty for c in self.checks))

    def show(self) -> None:
        s = self.stats
        print(f"gnn-audit — {s['num_nodes']} nodes, {s['num_edges']} edges, "
              f"{s['num_features']} features")
        print(f"integrity health score {self.score}/100 · "
              f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)\n")
        for check in self.checks:
            print(f"[{_LEVEL_ICON[check.level]}] {check.group} · {check.title}: {check.message}")
            if check.examples:
                print(f"    examples: {check.examples}")
            if check.suggestion:
                print(f"    fix: {check.suggestion}")

    # --------------------------------------------------------------- files
    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "score": self.score,
            "summary": {"errors": len(self.errors),
                        "warnings": len(self.warnings),
                        "checks": len(self.checks)},
            "stats": self.stats,
            "checks": [c.to_dict() for c in self.checks],
        }

    def to_json(self, path) -> Path:
        path = Path(path)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False, allow_nan=False),
                        encoding="utf-8")
        return path

    def to_markdown(self, path) -> Path:
        s = self.stats
        lines = [
            "# Graph audit report",
            "",
            f"- Nodes: {s['num_nodes']} · Edges: {s['num_edges']} · "
            f"Features: {s['num_features']}",
            f"- Integrity health score: **{self.score}/100** "
            f"({len(self.errors)} errors, {len(self.warnings)} warnings)",
        ]
        if s["splits"]:
            lines.append("- Splits: " + ", ".join(
                f"{k} {v}" for k, v in s["splits"].items()))
        if s.get("homophily"):
            h = s["homophily"]
            lines.append(f"- Homophily: edge {h['edge']:.3f}, "
                         f"node {h['node']:.3f}, adjusted {format_adjusted(h)}")
        lines.append(f"- Mean distinct neighbours (undirected, no loops): {s['degree']['mean']:.4f}")
        lines.append("- Only integrity errors deduct points (25 each). Missing inputs limit coverage.")
        lines += ["", "| Level | Group | Check | Finding |", "|---|---|---|---|"]
        for c in self.checks:
            msg = c.message.replace("|", "\\|")
            lines.append(f"| {c.level} | {c.group} | {c.title} | {msg} |")
        lines += ["", "## Suggested fixes", ""]
        fixes = [c for c in self.checks if c.suggestion]
        if fixes:
            lines += [f"- **{c.title}** — {c.suggestion}" for c in fixes]
        else:
            lines.append("Nothing to fix. Nice graph.")
        path = Path(path)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def to_html(self, path) -> Path:
        path = Path(path)
        path.write_text(self._html(), encoding="utf-8")
        return path

    # ---------------------------------------------------------------- html
    def _html(self) -> str:
        s = self.stats
        rows = []
        for c in self.checks:
            color = _LEVEL_COLOR[c.level]
            examples = ""
            if c.examples:
                examples = (f"<div class='examples'>examples: "
                            f"{html.escape(str(c.examples))}</div>")
            fix = ""
            if c.suggestion:
                fix = f"<div class='fix'>fix: {html.escape(c.suggestion)}</div>"
            rows.append(
                f"<tr><td><span class='badge' style='background:{color}'>"
                f"{c.level}</span></td><td>{html.escape(c.group)}</td>"
                f"<td><strong>{html.escape(c.title)}</strong><br>"
                f"{html.escape(c.message)}{examples}{fix}</td>"
                f"<td class='num'>{c.count}</td></tr>")

        homophily = ""
        if s.get("homophily"):
            h = s["homophily"]
            homophily = (f"<p>Homophily — edge {h['edge']:.3f} · node "
                         f"{h['node']:.3f} · class-adjusted {format_adjusted(h)} "
                         f"(chance {h['expected_by_chance']:.3f})</p>")

        splits = ""
        if s["splits"]:
            splits = "<p>Splits — " + " · ".join(
                f"{k} {v}" for k, v in s["splits"].items()) + "</p>"

        return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Graph audit report</title>
<style>
body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif;
       margin: 2rem auto; max-width: 880px; padding: 0 1rem; color: #1c2833; }}
h1 {{ font-size: 1.5rem; }} h2 {{ font-size: 1.1rem; margin-top: 2rem; }}
.summary {{ display: flex; gap: 1rem; flex-wrap: wrap; }}
.card {{ border: 1px solid #d5dbdb; border-radius: 8px; padding: .8rem 1.2rem; }}
.card .big {{ font-size: 1.6rem; font-weight: 700; }}
table {{ border-collapse: collapse; width: 100%; font-size: .92rem; }}
th, td {{ border-bottom: 1px solid #eaeded; padding: .55rem .6rem;
          text-align: left; vertical-align: top; }}
.badge {{ color: #fff; border-radius: 4px; padding: .1rem .45rem;
          font-size: .78rem; font-weight: 600; }}
.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
.examples, .fix {{ color: #5d6d7e; font-size: .85rem; margin-top: .25rem; }}
footer {{ color: #808b96; font-size: .85rem; margin-top: 2.5rem; }}
</style></head><body>
<h1>Graph audit report</h1>
<div class="summary">
  <div class="card"><div class="big">{self.score}/100</div>integrity health score</div>
  <div class="card"><div class="big">{len(self.errors)}</div>errors</div>
  <div class="card"><div class="big">{len(self.warnings)}</div>warnings</div>
  <div class="card"><div class="big">{s['num_nodes']}</div>nodes</div>
  <div class="card"><div class="big">{s['num_edges']}</div>edges</div>
  <div class="card"><div class="big">{s['num_features']}</div>features</div>
</div>
{splits}{homophily}
<p>Only integrity errors deduct points (25 each). A perfect score covers only checks performed.</p>
<h2>Distinct neighbours per node</h2>
<p>Mean {s['degree']['mean']:.4f} · direction, loops and repeated edges ignored.</p>
{_bar_chart(s['degree']['histogram'], '#2e86c1')}
<h2>Class distribution per split</h2>
{_class_chart(s['class_distribution'])}
<h2>Checks</h2>
<table><tr><th>Level</th><th>Area</th><th>Finding</th><th>Count</th></tr>
{''.join(rows)}
</table>
<footer>Generated by gnn-audit. A clean report does not prove a benchmark is
fair — it only means the usual traps were not found.</footer>
</body></html>
"""


def _bar_chart(items, color, width=820, height=220) -> str:
    if not items:
        return "<p>No data.</p>"
    max_count = max(i["count"] for i in items) or 1
    bar_w = width / len(items)
    parts = [f"<svg width='{width}' height='{height}' "
             f"viewBox='0 0 {width} {height}' role='img'>"]
    for i, item in enumerate(items):
        h = (height - 40) * item["count"] / max_count
        x = i * bar_w + 2
        y = height - 24 - h
        parts.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w - 4:.1f}' "
            f"height='{h:.1f}' fill='{color}' rx='2'>"
            f"<title>{html.escape(item['label'])}: {item['count']}</title></rect>"
            f"<text x='{x + bar_w / 2 - 2:.1f}' y='{height - 8}' "
            f"font-size='10' text-anchor='middle' fill='#5d6d7e'>"
            f"{html.escape(item['label'])}</text>")
    parts.append("</svg>")
    return "".join(parts)


def _class_chart(distribution: dict) -> str:
    if not distribution:
        return "<p>No labelled splits to show.</p>"
    classes = sorted({c for d in distribution.values() for c in d})
    colors = ["#2e86c1", "#28b463", "#ca6f1e", "#884ea0", "#b03a2e",
              "#148f77", "#7d6608", "#616a6b"]
    items = []
    for split, dist in distribution.items():
        for i, cls in enumerate(classes):
            items.append({"label": f"{split}·{cls}",
                          "count": round(dist.get(cls, 0) * 1000),
                          "color": colors[i % len(colors)]})
    # Reuse the bar chart but with per-bar colours.
    width, height = 820, 220
    max_count = max(i["count"] for i in items) or 1
    bar_w = width / len(items)
    parts = [f"<svg width='{width}' height='{height}' "
             f"viewBox='0 0 {width} {height}' role='img'>"]
    for i, item in enumerate(items):
        h = (height - 40) * item["count"] / max_count
        x = i * bar_w + 2
        y = height - 24 - h
        pct = item["count"] / 10
        parts.append(
            f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w - 4:.1f}' "
            f"height='{h:.1f}' fill='{item['color']}' rx='2'>"
            f"<title>{html.escape(item['label'])}: {pct:.1f}%</title></rect>"
            f"<text x='{x + bar_w / 2 - 2:.1f}' y='{height - 8}' "
            f"font-size='9' text-anchor='middle' fill='#5d6d7e'>"
            f"{html.escape(item['label'])}</text>")
    parts.append("</svg>")
    return "".join(parts)


def audit(data, task: str = "node_classification") -> Report:
    """Audit a graph dataset and return a :class:`Report`.

    ``data`` may be a ``torch_geometric.data.Data`` object, a dict with keys
    ``x``, ``edge_index``, ``y``, ``train_mask``, ``val_mask``, ``test_mask``,
    or any object with those attributes. Values may be NumPy arrays, lists or
    PyTorch tensors.
    """
    graph: GraphData = normalise(data)
    checks = run_checks(graph, task=task)
    return Report(checks=checks, stats=collect_stats(graph), task=task)
