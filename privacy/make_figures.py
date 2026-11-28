"""Draw the poster and report figures from the files in results/. Run from TraceDP:

    python3 -m privacy.make_figures

Needs matplotlib (pip install matplotlib); nothing else in the project does.
Every plotted number is read from results/. Nothing is typed in by hand, so
rerunning the experiments and then this script keeps the figures in step.

Output, in figures/ (each as .pdf for the report and .png):
    fig1_leak      the page-read count gives away what the noisy answer hides
    fig2_audit     claimed epsilon against audited epsilon
    fig3_cost      pages per query against table size
    fig4_cache     how much one user changes the read count, by cache size
    captions.txt   one caption per figure, with the numbers filled in
    poster/        the same charts as single panels without titles, sized for
                   the poster (the poster supplies the headings)
"""

from __future__ import annotations

import csv
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")                       # draw to files; no window needed
import matplotlib.pyplot as plt

# Muted green, brown and tan. The three differ in lightness as well as hue (checked
# against colour-blind simulations), and each series also has its own marker shape.
GREEN, BROWN, TAN = "#2F4A3A", "#9C6B3B", "#BBA35F"
INK, INK2, GRID, AXIS = "#1F2421", "#5B5A52", "#E6E3DC", "#BDB8AD"
DASH = (0, (4, 3))
SCALE = 1.0                                 # text size multiplier; the poster panels raise it

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Source Sans 3", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 12, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 1,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK2, "ytick.labelcolor": INK,
    "text.color": INK, "grid.color": GRID, "grid.linewidth": 1, "legend.frameon": False,
    "legend.fontsize": 12, "lines.linewidth": 2, "lines.markersize": 9,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.15, "pdf.fonttype": 42,
})


def load(folder: str, name: str):
    path = os.path.join(folder, name)
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}. Run reproduce.sh and postgres/run_postgres.sh first.")
    with open(path) as f:
        return list(csv.DictReader(f)) if name.endswith(".csv") else json.load(f)


def save(fig, out: str, name: str, pdf: bool = True) -> None:
    for ext in ("pdf", "png") if pdf else ("png",):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"wrote {out}/{name}" + (".pdf and .png" if pdf else ".png"))


def hbars(ax, labels, values, texts, color=GREEN, label_at=None):
    """Thin horizontal bars, first label on top, with the value written past the tip
    (or past label_at[i], when something else is drawn beyond the tip)."""
    ys = list(range(len(labels)))[::-1]
    ax.barh(ys, values, height=0.42, color=color)
    ax.set_yticks(ys, labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="y", length=0)
    for i, (y, t) in enumerate(zip(ys, texts)):
        x = label_at[i] if label_at else values[i]
        ax.annotate(t, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontweight="bold")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)


class Data:
    """Everything the figures need, read once from results/."""

    def __init__(self, folder: str):
        self.h1 = load(folder, "h1_probe.json")
        self.pg_single = load(folder, "pg_single_seed1.json")
        self.pg_cross = load(folder, "pg_cross_query_seed1.json")
        self.micro_cross = load(folder, "cross_query_seed1_in_place_canary.json")
        self.cost = load(folder, "cost_by_table_size.csv")
        self.audit = load(folder, "audit_seed1_frames32.json")
        self.runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(folder, "audit_*.json")))]
        self.runs.sort(key=lambda j: (j.get("rows", 50025), j["seed"], j["frames"]))
        # microdb, ordinary targets, user removed in place: how many change the cold read count?
        ordinary = load(folder, "cross_query_seed1_in_place.csv")
        frames = ordinary[0]["frames"]
        cold = {r["probe_song"]: (r["cold_D"], r["cold_Dp"]) for r in ordinary if r["frames"] == frames}
        self.micro_differ, self.micro_targets = sum(a != b for a, b in cold.values()), len(cold)
        self.pg_version = self.pg_single["server"]["server_version"].split()[0]


# ------------------------------------------------------------------ panels

def panel_accuracy(ax, d: Data, title: bool = True) -> None:
    h1 = d.h1
    answer, reads = 100 * h1["accuracy_noisy_answer"], 100 * h1["accuracy_read_count"]
    hbars(ax, [f"From the noisy answer\n(ε = {h1['eps_answer']})", "From the\npage-read count"],
          [answer, reads], [f"{answer:.0f}%", f"{reads:.0f}%"])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.axvline(50, color=INK2, linewidth=1.5, linestyle=DASH)
    ax.annotate("coin flip", (50, 0.5), xytext=(6, 0), textcoords="offset points", va="center",
                color=INK2, fontsize=11 * SCALE)
    ax.set_xlabel("Correct guesses")
    if title:
        ax.set_title("Guessing whether the target is in the data (microdb)")


def panel_targets(ax, d: Data, title: bool = True) -> None:
    q, n = d.pg_single["by_query"], d.pg_single["targets"]
    vals = [d.micro_differ, q["sum"]["differ_in_place"], q["count"]["differ_in_place"],
            q["count_stale"]["differ_in_place"]]
    hbars(ax, ["microdb: count", "PostgreSQL: sum", "PostgreSQL: count",
               "PostgreSQL: count,\ntable written to since VACUUM"], vals, [str(v) for v in vals])
    ax.set_xlim(0, n)
    ax.set_xticks(range(0, n + 1, 5))
    ax.set_xlabel(f"Targets (of {n}) whose removal changes the read count")
    if title:
        ax.set_title(f"Targets (of {n}) whose removal changes the read count")
        ax.set_xlabel("Targets")


def panel_setups(ax, d: Data, title: bool = True) -> None:
    res = d.audit["results"]
    names = ["Noisy answer", "Read count,\nno padding", "Read count,\nfull table scan",
             "Padded reads,\ncold cache", "Padded reads,\nshared cache"]
    vals = [r["eps_lower"] for r in res]
    past = [max(v, r["claimed_eps"] or 0) for v, r in zip(vals, res)]      # clear the claimed mark
    hbars(ax, names, vals, [f"{v:.2f}" for v in vals], label_at=past)
    ys = list(range(len(names)))[::-1]
    claimed = [(y, r["claimed_eps"]) for y, r in zip(ys, res) if r["claimed_eps"] is not None]
    ax.scatter([c for _, c in claimed], [y for y, _ in claimed], marker="|", s=520, linewidths=3,
               color=INK, zorder=3)
    ax.set_xlim(0, max(vals) * 1.14)
    ax.annotate("green bar = audited ε\nblack mark = claimed ε", (0.97, 0.3), xycoords="axes fraction",
                ha="right", va="center", color=INK2, fontsize=12 * SCALE)
    ax.set_xlabel("audited ε, 95% lower bound (larger = less private)")
    if title:
        ax.set_title(f"Every setup (seed {d.audit['seed']}, {d.audit['frames']}-page cache)")


def panel_runs(ax, d: Data, title: bool = True) -> None:
    runs = d.runs
    labels = [f"{round(j.get('rows', 50025), -3) // 1000}K rows, seed {j['seed']}, cache {j['frames']}" for j in runs]
    ys = list(range(len(runs)))[::-1]
    for y, j in zip(ys, runs):
        cold, shared = j["results"][3]["eps_lower"], j["results"][4]["eps_lower"]
        ax.plot([cold, shared], [y, y], color=AXIS, linewidth=2, zorder=1)
        ax.scatter([cold], [y], s=110, color=GREEN, edgecolor="white", linewidth=2, zorder=3)
        ax.scatter([shared], [y], s=110, color=BROWN, marker="D", edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{cold:.2f}", (cold, y), xytext=(-10, 0), textcoords="offset points", ha="right", va="center")
        ax.annotate(f"{shared:.2f}", (shared, y), xytext=(10, 0), textcoords="offset points", ha="left",
                    va="center", fontweight="bold")
    claimed = d.audit["eps_trace"]
    ax.axvline(claimed, color=INK, linewidth=1.5, linestyle=DASH, zorder=2)
    ax.annotate(f"claimed ε = {claimed:g}", (claimed, len(runs) - 0.45), xytext=(6, 0),
                textcoords="offset points", va="center", color=INK2, fontsize=11 * SCALE)
    ax.scatter([], [], s=110, color=GREEN, label="cold cache (cleared per query)")
    ax.scatter([], [], s=110, color=BROWN, marker="D", label="shared cache (after a warm-up)")
    ax.set_yticks(ys, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(runs) - 0.2)
    ax.set_xlim(0.68, 1.34)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="upper center", ncols=1, bbox_to_anchor=(0.5, -0.2))
    ax.set_xlabel("audited ε (95% lower bound)")
    if title:
        ax.set_title("Padded reads: audited ε per run")


def panel_cost(ax, d: Data, title: bool = True) -> None:
    rows = d.cost
    x = [int(r["rows"]) for r in rows]
    series = [("Full table scan", "full_scan_reads", GREEN, "o"),
              ("Index + padding", "padded_rare", BROWN, "s"),
              ("Index only (leaks)", "index_reads_rare", TAN, "^")]
    for name, key, color, marker in series:
        y = [float(r[key]) for r in rows]
        ax.plot(x, y, color=color, marker=marker, markeredgecolor="white", markeredgewidth=2, label=name)
        ax.annotate(f"{name}: {y[-1]:,.0f}", (x[-1], y[-1]), xytext=(12, 0), textcoords="offset points", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{v // 1000}K" if v < 1_000_000 else f"{v // 1_000_000}M" for v in x])
    ax.set_yticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.minorticks_off()
    ax.grid(axis="y")
    even = break_even(rows)
    ax.annotate(f"break-even near\n{int(even['rows']):,} rows", (int(even["rows"]), float(even["padded_rare"])),
                xytext=(0, 34), textcoords="offset points", ha="center", color=INK2, fontsize=11 * SCALE,
                arrowprops={"arrowstyle": "-", "color": INK2, "linewidth": 1})
    ax.set_xlabel("Rows in the table")
    ax.set_ylabel("Pages read per query")
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.3))
    ax.set_xlim(x[0] * 0.85, x[-1] * 1.12)
    if title:
        ax.set_title("Padding costs a fixed amount, so it wins on larger tables")


def break_even(rows):
    return min(rows, key=lambda r: abs(float(r["padded_rare_vs_full_scan"]) - 1))


def panels_cache(fig, axes, d: Data, legend_y: float = -0.14) -> None:
    """Two panels sharing a y-axis: microdb and PostgreSQL."""
    k = d.micro_cross["k"]
    panels = [("microdb (LRU cache)", d.micro_cross["by_frames"], False),
              (f"PostgreSQL {d.pg_version} (clock sweep)", d.pg_cross["by_buffers"], True)]
    top = max(r["max_shared_diff"] for _, data, _ in panels for r in data.values())
    for ax, (name, data, has_cleared) in zip(axes, panels):
        sizes = sorted(data, key=int)
        xs = range(len(sizes))
        ax.axhline(k, color=INK, linewidth=1.5, linestyle=DASH, zorder=1)
        if has_cleared:
            ax.plot(xs, [data[s]["max_cleared_diff"] for s in sizes], linestyle="none", marker="o", markersize=17,
                    markerfacecolor="none", markeredgecolor=TAN, markeredgewidth=3, zorder=2,
                    label="warm-up, then cache cleared")
        ax.plot(xs, [data[s]["max_cold_diff"] for s in sizes], color=GREEN, marker="o", markeredgecolor="white",
                markeredgewidth=2, zorder=3, label="cold cache")
        shared = [data[s]["max_shared_diff"] for s in sizes]
        ax.plot(xs, shared, color=BROWN, marker="s", markeredgecolor="white", markeredgewidth=2, zorder=4,
                label="shared cache (after a warm-up)")
        for xi, v in zip(xs, shared):
            if v > k:                               # label only the points past the bound
                ax.annotate(str(v), (xi, v), xytext=(0, 11), textcoords="offset points", ha="center",
                            fontweight="bold")
        ax.set_xticks(list(xs), sizes)
        ax.set_xlim(-0.4, len(sizes) - 0.6)
        ax.set_ylim(20, top + 2.5)
        ax.grid(axis="y")
        ax.set_xlabel("Cache size (pages)")
        ax.set_title(name)
    axes[0].set_ylabel("Largest change in pages read\nwhen the target is removed")
    axes[0].annotate(f"padding covers a change of up to k = {k} pages", (-0.35, k), xytext=(0, -16),
                     textcoords="offset points", color=INK2, fontsize=11 * SCALE)
    axes[1].tick_params(axis="y", length=0)
    handles, names = axes[1].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [names[i] for i in order], loc="lower center", ncols=3,
               bbox_to_anchor=(0.5, legend_y), handletextpad=0.6, columnspacing=2.2)


# ------------------------------------------------------------------ report figures

def fig1_leak(d: Data, out: str) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 0.8})
    panel_accuracy(a, d)
    panel_targets(b, d)
    save(fig, out, "fig1_leak")
    h1, q, n = d.h1, d.pg_single["by_query"], d.pg_single["targets"]
    return (f"Figure 1. The page-read count leaks what the noisy answer hides. Left: on microdb, an observer "
            f"guesses membership correctly {100 * h1['accuracy_read_count']:.0f}% of the time from the read count, "
            f"against {100 * h1['accuracy_noisy_answer']:.0f}% from the noisy answer at epsilon = {h1['eps_answer']} "
            f"({h1['targets']} targets). Right: removing one user changes the exact read count for "
            f"{d.micro_differ} of {d.micro_targets} targets on microdb and {q['sum']['differ_in_place']} of {n} on "
            f"PostgreSQL {d.pg_version} for a sum. A PostgreSQL count is answered from the index and changes for "
            f"{q['count']['differ_in_place']}, until the table has been written to since its last VACUUM "
            f"({q['count_stale']['differ_in_place']}).")


def fig2_audit(d: Data, out: str) -> str:
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"wspace": 0.85})
    panel_setups(a, d)
    panel_runs(b, d)
    save(fig, out, "fig2_audit")
    main, res = d.audit, d.audit["results"]
    colds = [j["results"][3]["eps_lower"] for j in d.runs]
    shareds = [j["results"][4]["eps_lower"] for j in d.runs]
    return (f"Figure 2. A shared cache pushes the padded read count past its claimed epsilon. Left: audited "
            f"epsilon (95% lower bound) for each setup; the unpadded read count reaches the ceiling of the test "
            f"({res[1]['eps_lower']:.1f}). Right: with padding claimed at epsilon = {main['eps_trace']:g}, all "
            f"{len(d.runs)} runs audit below the claim on a cold cache ({min(colds):.2f} to {max(colds):.2f}) and "
            f"above it on a shared cache ({min(shareds):.2f} to {max(shareds):.2f}). Worst-case target, "
            f"k = {main['k']}, delta = {main['delta']:g}.")


def fig3_cost(d: Data, out: str) -> str:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    panel_cost(ax, d)
    save(fig, out, "fig3_cost")
    rows, even = d.cost, break_even(d.cost)
    return (f"Figure 3. Padding adds about {float(rows[0]['avg_padding']):.0f} dummy reads per query whatever the "
            f"table size, so it costs more than a full scan on small tables and less on large ones. The two "
            f"meet near {int(even['rows']):,} rows; at {int(rows[-1]['rows']):,} rows the padded lookup reads "
            f"{float(rows[-1]['padded_rare_vs_full_scan']):.2f}x what a full scan reads. Rare-song lookups, one seed.")


def fig4_cache(d: Data, out: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    panels_cache(fig, axes, d)
    save(fig, out, "fig4_cache")
    micro, pg = d.micro_cross, d.pg_cross
    m, p, k = micro["by_frames"], pg["by_buffers"], micro["k"]
    over_m = [s for s in sorted(m, key=int) if m[s]["max_shared_diff"] > k]
    over_p = [s for s in sorted(p, key=int) if p[s]["max_shared_diff"] > k]
    return (f"Figure 4. A warm-up query makes the next query's read count depend on one user by more than the "
            f"padding covers, on both engines. On a cold cache the change stays within k = {k} "
            f"(microdb {max(r['max_cold_diff'] for r in m.values())}, PostgreSQL "
            f"{max(r['max_cold_diff'] for r in p.values())}). After a warm-up it reaches "
            f"{max(r['max_shared_diff'] for r in m.values())} pages on microdb (caches of {', '.join(over_m)} pages) "
            f"and {max(r['max_shared_diff'] for r in p.values())} on PostgreSQL (caches of {', '.join(over_p)}). "
            f"Clearing the cache before the query returns PostgreSQL to "
            f"{max(r['max_cleared_diff'] for r in p.values())}. Exact counts, no noise; worst-case targets, seed "
            f"{micro['seed']}; {micro['targets']} targets on microdb, {pg['targets']} on PostgreSQL. The two "
            f"engines' cache sizes are not directly comparable.")


# ------------------------------------------------------------------ poster panels

def poster(d: Data, out: str) -> None:
    """Single panels without titles, with larger text, so that the labels print
    at roughly 22 points or more on a 48 x 36 inch poster."""
    global SCALE
    os.makedirs(out, exist_ok=True)
    SCALE = 1.3
    with plt.rc_context({"font.size": 13 * SCALE, "legend.fontsize": 12 * SCALE}):
        for name, size, draw in [("targets", (6.5, 3.3), panel_targets), ("setups", (6.5, 4.6), panel_setups),
                                 ("runs", (6.5, 4.0), panel_runs), ("cost", (7.4, 4.0), panel_cost)]:
            fig, ax = plt.subplots(figsize=size)
            draw(ax, d, title=False)
            save(fig, out, name, pdf=False)
    SCALE = 1.0
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.7), sharey=True, gridspec_kw={"wspace": 0.08})
    panels_cache(fig, axes, d, legend_y=-0.24)
    save(fig, out, "cache", pdf=False)


def main(folder: str = "results", out: str = "figures") -> None:
    os.makedirs(out, exist_ok=True)
    d = Data(folder)
    captions = [f(d, out) for f in (fig1_leak, fig2_audit, fig3_cost, fig4_cache)]
    with open(os.path.join(out, "captions.txt"), "w") as f:
        f.write("\n\n".join(captions) + "\n")
    print(f"wrote {out}/captions.txt")
    poster(d, os.path.join(out, "poster"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
