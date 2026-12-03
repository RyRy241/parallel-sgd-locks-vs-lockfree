#!/usr/bin/env python3
"""Turn the Perlmutter result CSVs into tables and figures for the report.

    module load python            # on Perlmutter (pandas + matplotlib)
    python3 analysis/analyze.py results/perlmutter

Reads every CSV under the results folder (one CSV per run, written by the job
scripts) and writes to <results>/report/:
    summary.md               all tables (strong, weak, time to accuracy, lr, counters)
    strong_time.png          time per epoch vs threads
    strong_speedup.png       speedup S = T*/T(p) vs threads
    overheads.png            lock wait share (locked) and reduction share vs threads
    weak_time.png            weak scaling: time per epoch vs threads
    tta_bars.png             time to target accuracy at 16, 64, 128 threads
    tta_curves.png           test accuracy vs training time at the largest thread count
    counters.png             cache fills from other CCXs / the other socket per example
    *.csv                    the aggregated tables
Suites that have no results yet are skipped.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402

PEAK_BW_GBS = 409.6          # Perlmutter CPU node: 2 sockets x 204.8 GB/s
SOCKET_CORES = 64

# One fixed color, marker and label per version (color follows the version in every figure).
STYLE = {
    "serial":        ("serial (T*)",             "#191919", None),
    "locked":        ("locked",                  "#257de0", "o"),
    "hogwild":       ("Hogwild",                 "#f47230", "s"),
    "reduction-128": ("reduction, batch 128",    "#00b894", "^"),
    "reduction-512": ("reduction, batch 512",    "#f2a600", "v"),
    "original":      ("original (neuron-level)", "#ee7fac", "D"),
    "reduction-4p":  ("reduction, batch 4p",     "#00b894", "^"),
}
ORDER = ["locked", "hogwild", "reduction-128", "reduction-512", "reduction-4p", "original"]


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors="#444444")
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def plain_log_y(ax):
    """Log-scale y axis labelled with plain numbers (0.5, 1, 2 ...) instead of 10^x."""
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.yaxis.set_minor_formatter(NullFormatter())


def thread_axis(ax, threads):
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.set_xlabel("threads")
    if max(threads) > SOCKET_CORES:
        ax.axvline(SOCKET_CORES, color="#999999", linestyle=":", linewidth=1)
        ax.text(SOCKET_CORES * 1.05, 0.98, "2nd socket", transform=ax.get_xaxis_transform(),
                color="#666666", fontsize=8, va="top")


def md_table(df, floatfmt="%.3g"):
    """Markdown table without extra dependencies."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt % v)
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load(root):
    frames = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        if os.sep + "report" + os.sep in path:
            continue
        try:
            d = pd.read_csv(path)
        except Exception as exc:
            print("skipping %s: %s" % (path, exc))
            continue
        if d.empty or "mode" not in d.columns:
            continue
        d["run"] = os.path.relpath(path, root)
        frames.append(d)
    if not frames:
        raise SystemExit("no result CSVs found under " + root)
    df = pd.concat(frames, ignore_index=True)
    df["series"] = np.where(df["mode"] == "reduction", "reduction-" + df["batch"].astype(str), df["mode"])
    return df


def per_run(df, target):
    """One row per run."""
    rows = []
    ctr_cols = [c for c in df.columns if c.startswith("ctr_")]
    for run, d in df.groupby("run", sort=False):
        d = d.sort_values("progress")
        r = {k: d[k].iloc[0] for k in ("tag", "mode", "series", "threads", "batch", "lr", "rep", "n_train", "bind")}
        r["run"] = run
        r["time"] = d["interval_time"].sum()
        r["progress"] = d["progress"].max()
        r["epoch_time"] = r["time"] / r["progress"]
        r["examples"] = d["examples"].sum()
        r["mflops"] = d["flops_per_example"].iloc[0] * r["examples"] / r["time"] / 1e6
        r["lock_wait_share"] = d["lock_wait"].sum() / (r["threads"] * r["time"])
        r["update_share"] = d["lock_hold"].sum() / (r["threads"] * r["time"])
        r["reduce_share"] = d["reduce_time"].sum() / r["time"]
        acc = d["test_acc"]
        r["final_acc"] = acc.iloc[-1] if acc.notna().any() else np.nan
        r["best_acc"] = acc.max() if acc.notna().any() else np.nan
        hit = d[acc >= target]
        r["time_to_target"] = hit["cum_time"].iloc[0] if len(hit) else np.nan
        r["epochs_to_target"] = hit["progress"].iloc[0] if len(hit) else np.nan
        for c in ctr_cols:
            r[c] = d[c].sum()
        rows.append(r)
    return pd.DataFrame(rows)


def agg_by(runs, keys):
    g = runs.groupby(keys)
    out = g.agg(epoch_time=("epoch_time", "mean"), epoch_time_std=("epoch_time", "std"),
                reps=("epoch_time", "size"), mflops=("mflops", "mean"),
                lock_wait_share=("lock_wait_share", "mean"), reduce_share=("reduce_share", "mean"),
                final_acc=("final_acc", "mean")).reset_index()
    out["epoch_time_std"] = out["epoch_time_std"].fillna(0.0)
    return out


def plot_lines(ax, table, ycol, errcol=None):
    for key in ORDER:
        d = table[table["series"] == key].sort_values("threads")
        if d.empty:
            continue
        label, color, marker = STYLE[key]
        ax.errorbar(d["threads"], d[ycol], yerr=None if errcol is None else d[errcol], label=label,
                    color=color, marker=marker, markersize=6, linewidth=2, capsize=3,
                    markeredgecolor="white", markeredgewidth=1)


def strong(runs, out, md):
    s = runs[runs["tag"] == "strong"]
    if s.empty:
        return
    tab = agg_by(s, ["series", "threads"])
    serial = tab[tab["series"] == "serial"]
    tstar = serial["epoch_time"].mean() if len(serial) else np.nan
    tab["speedup"] = tstar / tab["epoch_time"]
    tab["efficiency"] = tab["speedup"] / tab["threads"]
    tab.to_csv(os.path.join(out, "strong.csv"), index=False)
    par = tab[tab["series"] != "serial"]
    threads = sorted(par["threads"].unique())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    style_axes(ax)
    plot_lines(ax, par, "epoch_time", "epoch_time_std")
    if not np.isnan(tstar):
        ax.axhline(tstar, color=STYLE["serial"][1], linestyle="--", linewidth=1.5, label="serial (T*)")
    ax.set_yscale("log")
    plain_log_y(ax)
    thread_axis(ax, threads)
    ax.set_ylabel("time per epoch (s), log scale")
    ax.set_title("Strong scaling: time per epoch (%s training examples)" % format(int(s["n_train"].max()), ","),
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "strong_time.png"), dpi=200)
    plt.close(fig)

    if not np.isnan(tstar):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        style_axes(ax)
        ax.plot(threads, threads, color="#999999", linestyle="--", linewidth=1, label="ideal")
        plot_lines(ax, par, "speedup")
        ax.set_yscale("log", base=2)
        plain_log_y(ax)
        thread_axis(ax, threads)
        ax.set_ylabel("speedup  S = T* / T(p), log scale")
        ax.set_title("Strong scaling: speedup over the serial version", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "strong_speedup.png"), dpi=200)
        plt.close(fig)

    # overheads: share of thread time waiting for the lock / share of wall time in the reduction
    lk = par[par["series"] == "locked"].sort_values("threads")
    rd = par[par["series"].str.startswith("reduction")]
    if len(lk) or len(rd):
        fig, ax = plt.subplots(figsize=(7, 4))
        style_axes(ax)
        if len(lk):
            ax.plot(lk["threads"], 100 * lk["lock_wait_share"], color=STYLE["locked"][1], marker="o",
                    linewidth=2, label="locked: waiting for the lock (% of thread time)")
        for key in ("reduction-128", "reduction-512"):
            d = rd[rd["series"] == key].sort_values("threads")
            if len(d):
                ax.plot(d["threads"], 100 * d["reduce_share"], color=STYLE[key][1], marker=STYLE[key][2],
                        linewidth=2, label=STYLE[key][0] + ": sum-and-apply (% of wall time)")
        thread_axis(ax, threads)
        ax.set_ylabel("% of time")
        ax.set_ylim(0, 100)
        ax.set_title("Synchronization overhead", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "overheads.png"), dpi=200)
        plt.close(fig)

    show = tab.copy()
    show["version"] = show["series"].map(lambda k: STYLE.get(k, (k,))[0])
    show = show.sort_values(["series", "threads"])
    md.append("## Strong scaling (%s training examples)\n" % format(int(s["n_train"].max()), ","))
    md.append("T* (serial time per epoch) = %.3f s\n" % tstar)
    md.append(md_table(show[["version", "threads", "reps", "epoch_time", "epoch_time_std", "speedup",
                             "efficiency", "mflops", "lock_wait_share", "reduce_share", "final_acc"]]))
    md.append("")


def weak(runs, out, md):
    w = runs[runs["tag"] == "weak"].copy()
    if w.empty:
        return
    w.loc[w["mode"] == "reduction", "series"] = "reduction-4p"
    tab = agg_by(w, ["series", "threads"])
    base = tab[tab["threads"] == 1].set_index("series")["epoch_time"]
    tab["weak_efficiency"] = tab.apply(lambda r: base.get(r["series"], np.nan) / r["epoch_time"], axis=1)
    tab.to_csv(os.path.join(out, "weak.csv"), index=False)
    par = tab[tab["series"] != "serial"]
    threads = sorted(par["threads"].unique())

    fig, ax = plt.subplots(figsize=(7, 4.5))
    style_axes(ax)
    plot_lines(ax, par, "epoch_time", "epoch_time_std")
    thread_axis(ax, threads)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("time per epoch (s)")
    ax.set_title("Weak scaling: 468 examples per thread (flat = perfect)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "weak_time.png"), dpi=200)
    plt.close(fig)

    show = tab.sort_values(["series", "threads"]).copy()
    show["version"] = show["series"].map(lambda k: STYLE.get(k, (k,))[0])
    md.append("## Weak scaling (468 examples per thread, 2 epochs)\n")
    md.append(md_table(show[["version", "threads", "reps", "epoch_time", "epoch_time_std", "weak_efficiency", "mflops"]]))
    md.append("")


def tta(runs, df, out, md, target):
    t = runs[runs["tag"] == "tta"]
    if t.empty:
        return
    g = t.groupby(["series", "threads"])
    tab = g.agg(reps=("run", "size"), reached=("time_to_target", lambda x: int(x.notna().sum())),
                time_to_target=("time_to_target", "mean"), time_to_target_std=("time_to_target", "std"),
                epochs_to_target=("epochs_to_target", "mean"), epoch_time=("epoch_time", "mean"),
                best_acc=("best_acc", "mean")).reset_index()
    tab.to_csv(os.path.join(out, "tta.csv"), index=False)
    serial = tab[tab["series"] == "serial"]
    par = tab[tab["series"] != "serial"]
    threads = sorted(par["threads"].unique())
    keys = [k for k in ORDER if k in set(par["series"])]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    style_axes(ax)
    width = 0.8 / max(1, len(keys))
    for i, key in enumerate(keys):
        label, color, _ = STYLE[key]
        for j, p in enumerate(threads):
            row = par[(par["series"] == key) & (par["threads"] == p)]
            if row.empty:
                continue
            x = j + (i - (len(keys) - 1) / 2) * width
            row = row.iloc[0]
            if row["reached"] > 0:
                ax.bar(x, row["time_to_target"], width * 0.9, color=color, label=label if j == 0 else None,
                       yerr=0 if np.isnan(row["time_to_target_std"]) else row["time_to_target_std"],
                       error_kw={"ecolor": "#444444", "capsize": 2, "linewidth": 1})
            else:
                ax.bar(x, 0, width * 0.9, color=color, label=label if j == 0 else None)
                ax.text(x, 0, "not\nreached", ha="center", va="bottom", fontsize=7, color="#444444", rotation=90)
    if len(serial) and serial["reached"].iloc[0] > 0:
        ax.axhline(serial["time_to_target"].iloc[0], color=STYLE["serial"][1], linestyle="--", linewidth=1.5,
                   label="serial (1 thread)")
    ax.set_xticks(range(len(threads)))
    ax.set_xticklabels(["%d threads" % p for p in threads])
    ax.set_ylabel("training time to %.0f%% test accuracy (s)" % (100 * target))
    ax.set_title("Time to accuracy (lower is better)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tta_bars.png"), dpi=200)
    plt.close(fig)

    # accuracy vs time at the largest thread count (first repeat), plus serial
    pmax = max(threads)
    d = df[df["tag"] == "tta"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    style_axes(ax)
    for key in ["serial"] + keys:
        sel = d[(d["series"] == key) & ((d["threads"] == pmax) | (key == "serial"))]
        if sel.empty:
            continue
        first = sorted(sel["run"].unique())[0]
        c = sel[sel["run"] == first].sort_values("cum_time")
        label, color, marker = STYLE[key]
        if key == "serial":
            label = "serial (1 thread)"
        ax.plot(c["cum_time"], c["test_acc"], color=color, marker=marker, markersize=4, linewidth=2,
                linestyle="--" if key == "serial" else "-", label=label)
    ax.axhline(target, color="#999999", linestyle=":", linewidth=1)
    ax.set_xlabel("training time (s)")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.8, 1.0)
    ax.set_title("Test accuracy vs training time (%d threads, first repeat)" % pmax, loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "tta_curves.png"), dpi=200)
    plt.close(fig)

    show = tab.sort_values(["series", "threads"]).copy()
    show["version"] = show["series"].map(lambda k: STYLE.get(k, (k,))[0])
    md.append("## Time to %.0f%% test accuracy (up to 10 epochs)\n" % (100 * target))
    md.append("time_to_target = epoch_time x epochs_to_target (training time only; evaluation excluded).\n")
    md.append(md_table(show[["version", "threads", "reps", "reached", "time_to_target", "time_to_target_std",
                             "epochs_to_target", "epoch_time", "best_acc"]]))
    md.append("")


def lr_table(runs, out, md):
    l = runs[runs["tag"] == "lr"]
    if l.empty:
        return
    l = l.copy()
    l["version"] = l["series"].map(lambda k: STYLE.get(k, (k,))[0])
    piv = l.pivot_table(index="version", columns="lr", values="final_acc", aggfunc="mean")
    piv.to_csv(os.path.join(out, "lr.csv"))
    piv = piv.reset_index()
    piv.columns = [str(c) for c in piv.columns]
    md.append("## Learning-rate tuning (test accuracy after 2 epochs; serial at 1 thread, others at 64)\n")
    md.append(md_table(piv, "%.4f"))
    md.append("")


def counters(runs, out, md):
    c = runs[runs["tag"] == "counters"].copy()
    ctr = [k for k in c.columns if k.startswith("ctr_")]
    if c.empty or not ctr:
        return
    def col(name):
        hits = [k for k in ctr if name in k]
        return c[hits[0]] if hits else pd.Series(np.nan, index=c.index)
    c["l2_miss_per_ex"] = col("ls_rd_blk_c") / c["examples"]
    c["dram_local_per_ex"] = col("mem_io_lcl") / c["examples"]
    c["dram_remote_per_ex"] = col("mem_io_rmt") / c["examples"]
    c["other_ccx_per_ex"] = col("ext_cache_lcl") / c["examples"]
    c["other_socket_cache_per_ex"] = col("ext_cache_rmt") / c["examples"]
    dram = col("mem_io_lcl").fillna(0) + col("mem_io_rmt").fillna(0)
    if col("mem_io_lcl").isna().all() and col("mem_io_rmt").isna().all():
        dram = pd.Series(np.nan, index=c.index)       # events not available
    c["dram_gbs"] = dram * 64 / c["time"] / 1e9
    c["pct_peak_bw"] = 100 * c["dram_gbs"] / PEAK_BW_GBS
    c["cycles_per_ex"] = col("cycles_not_in_halt") / c["examples"]
    c["version"] = c["series"].map(lambda k: STYLE.get(k, (k,))[0])
    cols = ["version", "threads", "bind", "epoch_time", "mflops", "dram_gbs", "pct_peak_bw", "l2_miss_per_ex",
            "dram_local_per_ex", "dram_remote_per_ex", "other_ccx_per_ex", "other_socket_cache_per_ex", "cycles_per_ex"]
    show = c.sort_values(["series", "bind", "threads"])[cols]
    show.to_csv(os.path.join(out, "counters.csv"), index=False)
    md.append("## Hardware counters (1 epoch, 1 repeat; per training example unless noted)\n")
    md.append("DRAM bandwidth is estimated from L1D fills that came from DRAM (x 64 B), a lower bound "
              "because write-backs and L2-only prefetches are not counted. Peak = %.1f GB/s per node.\n" % PEAK_BW_GBS)
    md.append(md_table(show))
    md.append("")

    # figure: coherence traffic per example (fills from another CCX + from the other socket's caches)
    cl = c[c["bind"] == "close"]
    if len(cl):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        style_axes(ax)
        cl = cl.assign(coherence=cl["other_ccx_per_ex"].fillna(0) + cl["other_socket_cache_per_ex"].fillna(0))
        tab = cl.groupby(["series", "threads"])["coherence"].mean().reset_index()
        par = tab[tab["series"] != "serial"]
        plot_lines(ax, par, "coherence")
        thread_axis(ax, sorted(par["threads"].unique()))
        ax.set_ylim(bottom=0)
        ax.set_ylabel("cache lines per example")
        ax.set_title("Cache lines filled from another core complex or socket", loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "counters.png"), dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="?", default="results/perlmutter")
    ap.add_argument("--target", type=float, default=0.95)
    args = ap.parse_args()

    out = os.path.join(args.results, "report")
    os.makedirs(out, exist_ok=True)
    df = load(args.results)
    runs = per_run(df, args.target)
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)

    md = ["# Results summary\n", "Generated by analysis/analyze.py from %d runs.\n" % len(runs)]
    lr_table(runs, out, md)
    strong(runs, out, md)
    weak(runs, out, md)
    tta(runs, df, out, md, args.target)
    counters(runs, out, md)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote " + out)
    for name in sorted(os.listdir(out)):
        print("  " + name)


if __name__ == "__main__":
    main()
