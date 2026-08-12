"""
Renders diagnostic PNG plots + a static HTML report for pipeline runs.

Palette/mark choices follow the dataviz skill's reference palette
(references/palette.md): the three analysis windows get fixed categorical
slots (never cycled), the change-point verdict gets a status color (never
a categorical slot, so it never impersonates a series), and the Stage 7
score chart uses one sequential hue since a score is a magnitude, not an
identity.
"""
import html as htmlmod
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e3e2dd"

# categorical slots 1 (blue), 4 (yellow), 5 (aqua) -- fixed order, never cycled
WINDOW_COLORS = {
    "historic": "#2a78d6",
    "analysis": "#eda100",
    "extended": "#1baf7a",
}
STATUS_GOOD = "#0ca30c"
STATUS_CRITICAL = "#d03b3b"
SEQ_BLUE_500 = "#256abf"

REGRESSION_VERDICTS = {"reported_persists", "attenuated_partial_persistence", "reported_new_pattern"}


def _verdict_status(verdict):
    return STATUS_CRITICAL if verdict in REGRESSION_VERDICTS else STATUS_GOOD


def plot_metric(name, x, index, cp_idx, hist_start, analysis_end, extended_end, verdict, out_path):
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=140)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    t = list(index) if index is not None else list(range(len(x)))
    n = len(t)

    def span(a, b, color, label):
        a, b = max(0, min(a, n - 1)), max(0, min(b, n - 1))
        if b > a:
            ax.axvspan(t[a], t[b], color=color, alpha=0.15, lw=0, label=label)

    span(hist_start, cp_idx, WINDOW_COLORS["historic"], "historic window")
    span(cp_idx, analysis_end, WINDOW_COLORS["analysis"], "analysis window")
    span(analysis_end, extended_end, WINDOW_COLORS["extended"], "extended window")

    ax.plot(t, x, color=INK_PRIMARY, lw=1.2)

    if cp_idx is not None and 0 <= cp_idx < n:
        ax.axvline(t[cp_idx], color=STATUS_CRITICAL, lw=1.5, ls="--")
        ax.annotate("change point", xy=(t[cp_idx], max(x)), color=STATUS_CRITICAL,
                    fontsize=8, xytext=(4, -4), textcoords="offset points")

    status_color = _verdict_status(verdict)
    ax.set_title(f"{name}  —  {verdict}", color=status_color, fontsize=11, loc="left")

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=3)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def plot_root_cause_scores(final_results, out_path):
    rows = []
    for g in final_results:
        cands = g["root_cause"].get("root_cause_candidates") or []
        if not cands:
            continue
        top = cands[0]
        label = ",".join(m["metric_name"] for m in g["group"]["members"])[:40]
        rows.append((label, top["change_id"], top["combined_score"]))

    if not rows:
        return None

    rows.sort(key=lambda r: r[2])
    labels = [f"{r[0]}\n→ {r[1]}" for r in rows]
    scores = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(rows) + 1.5), dpi=140)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.barh(labels, scores, color=SEQ_BLUE_500, height=0.5)
    for i, s in enumerate(scores):
        ax.text(s + 0.01, i, f"{s:.2f}", va="center", fontsize=8, color=INK_PRIMARY)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Stage 7 combined root-cause score", color=INK_SECONDARY, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    return out_path


# fixed categorical order (slots 1,2,3,6 -- skip 4/5 since they're already
# used for the historic/analysis windows above, so a group scatter and a
# window plot never clash if viewed side by side)
GROUP_COLORS = ["#2a78d6", "#008300", "#e87ba4", "#eb6834"]
OTHER_COLOR = "#9a9990"  # muted gray -- the "fold to Other" slot past 4 groups


def plot_cluster_scatter(raw_regressions, groups, out_path):
    """
    Scatter of every regression that survived stages 1-3, x=change point
    time, y=effect size, colored by its FINAL Stage 6 group (folds groups
    past the first 4 into a shared muted "Other" color per the palette's
    categorical cap), marker shape = direction. Only each group's
    highest-effect-size member is direct-labeled, to keep dense runs (dozens
    of real metrics) legible.
    """
    name_to_group = {}
    for g in groups:
        for m in g["members"]:
            name_to_group[m["metric_name"]] = g["group_id"]

    fig, ax = plt.subplots(figsize=(9, 5), dpi=140)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    label_candidate = {}
    for r in raw_regressions:
        gid = name_to_group.get(r["metric_name"])
        if gid is None:
            continue
        if gid not in label_candidate or r["effect_size"] > label_candidate[gid]["effect_size"]:
            label_candidate[gid] = r

    seen_gids = set()
    other_labeled = False
    for r in raw_regressions:
        gid = name_to_group.get(r["metric_name"])
        if gid is None:
            continue
        color = GROUP_COLORS[gid] if gid < len(GROUP_COLORS) else OTHER_COLOR
        marker = "^" if r["direction"] > 0 else "v"
        label = None
        if gid < len(GROUP_COLORS) and gid not in seen_gids:
            n_members = sum(1 for g in groups if g["group_id"] == gid for _ in g["members"])
            label = f"group {gid} ({n_members} member{'s' if n_members != 1 else ''})"
            seen_gids.add(gid)
        elif gid >= len(GROUP_COLORS) and not other_labeled:
            label = "other groups"
            other_labeled = True
        ax.scatter(r["change_point_time"], r["effect_size"], color=color, marker=marker,
                   s=60, edgecolor=SURFACE, linewidth=0.5, label=label, zorder=3)
        if label_candidate.get(gid) is r:
            ax.annotate(r["metric_name"], (r["change_point_time"], r["effect_size"]),
                        fontsize=7, color=INK_SECONDARY, xytext=(5, 5), textcoords="offset points")

    ax.set_ylabel("effect size", color=INK_SECONDARY, fontsize=9)
    ax.set_title("Stage 6 final groups  (▲ = increase, ▽ = decrease)", color=INK_PRIMARY, fontsize=11, loc="left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper left", fontsize=7, frameon=False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)


def plot_group_overlay(group, out_path):
    """
    For one Stage 6 group with >1 member: overlay each member's z-scored
    series on a shared axis (integer sample index) so it's visible that
    they move together -- this is "why" they got merged, complementing the
    scatter's "what got merged".
    """
    members = group["members"]
    if len(members) < 2:
        return None

    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=140)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    for i, m in enumerate(members[:8]):  # cap at 8 -- the palette's all-pairs scatter limit
        x = m["_series"]
        z = (x - x.mean()) / (x.std() + 1e-9)
        color = GROUP_COLORS[i] if i < len(GROUP_COLORS) else OTHER_COLOR
        ax.plot(range(len(z)), z, color=color, lw=1.2, label=m["metric_name"])

    ax.set_title(f"group {group['group_id']}: why these merged (z-scored)", color=INK_PRIMARY, fontsize=11, loc="left")
    ax.set_ylabel("z-score", color=INK_SECONDARY, fontsize=9)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(loc="upper left", fontsize=7, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    return out_path


def write_html_report(out_dir, title, image_files, tables):
    rows_html = []
    for section_title, headers, rows in tables:
        head = "".join(f"<th>{htmlmod.escape(str(h))}</th>" for h in headers)
        body = "".join(
            "<tr>" + "".join(f"<td>{htmlmod.escape(str(c))}</td>" for c in row) + "</tr>"
            for row in rows
        )
        rows_html.append(
            f"<h2>{htmlmod.escape(section_title)}</h2>"
            f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
        )

    imgs_html = "".join(
        f'<img src="{htmlmod.escape(os.path.basename(f))}" alt="{htmlmod.escape(os.path.basename(f))}">'
        for f in image_files if f
    )

    doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>{htmlmod.escape(title)}</title>
<style>
body {{ background:{SURFACE}; color:{INK_PRIMARY}; font-family: -apple-system, sans-serif; margin: 24px; }}
h1 {{ font-size: 20px; }}
h2 {{ font-size: 15px; color:{INK_SECONDARY}; margin-top: 32px; }}
img {{ max-width: 100%; display:block; margin: 8px 0 20px; border: 1px solid {GRID}; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ text-align:left; padding:6px 10px; border-bottom:1px solid {GRID}; }}
th {{ color:{INK_SECONDARY}; font-weight:600; }}
</style></head>
<body>
<h1>{htmlmod.escape(title)}</h1>
{imgs_html}
{''.join(rows_html)}
</body></html>"""

    path = os.path.join(out_dir, "report.html")
    with open(path, "w") as f:
        f.write(doc)
    return path
