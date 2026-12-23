"""Draw Figs. 3-9 of the paper from the decomposition and the model results.

Run from the repository root after preprocessing/build_inputs.py, the GAMS model and the analysis script:
    python figures/make_figures.py
Inputs
  data/decomposition_5min.csv             preprocessing/build_inputs.py            Figs. 3, 7
  gams/Data_days_MC.xlsx                  preprocessing/build_inputs.py            Figs. 8, 9
  results/load_export_Dec11.xlsx          GAMS Part A, parameter 'report' (sheet report)   Fig. 4
  results/sensitivity_export_Dec11.xlsx   GAMS Part B (sheets sens, sens_h)        Fig. 5
  results/fflex.xlsx                      GAMS Part D (sheet by_day)               Figs. 6, 9
  results/threshold_sensitivity.csv       analysis/threshold_benchmark_analysis.py Fig. 7
  results/montecarlo_export_Dec11.xlsx    GAMS Part C (sheets mc, mc_h)            Fig. 8
Fig. 2 is a drawn schematic and is not produced here. Figures are written to figures/out/.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RES, DATA, OUT = ROOT / "results", ROOT / "data", ROOT / "figures" / "out"
OUT.mkdir(parents=True, exist_ok=True)
REP_DAY = "2021-04-10"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
                     "mathtext.fontset": "stix", "pdf.fonttype": 42})
C = dict(idle="#7f7f7f", inf="#0072B2", train="#009E73", fac="#d9d9d9", it="#56B4E9", ai="#E69F00",
         price="#D55E00", total="#000000", util="#0072B2", flex="#009E73", fix="#4d4d4d", thr="#D55E00")
MODE = "#CC79A7"


def sheet(path, *names, **kw):
    """Read the first sheet name that exists (GAMS and hand exports name sheets differently)."""
    xl = pd.ExcelFile(path)
    for n in names:
        if n in xl.sheet_names:
            return pd.read_excel(xl, sheet_name=n, **kw)
    raise KeyError(f"{path.name}: none of {names} in {xl.sheet_names}")


def first(*names):
    """First file in results/ that exists: the exports used in the paper, or the files GAMS writes."""
    for n in names:
        if (RES / n).exists():
            return RES / n
    raise FileNotFoundError(f"none of {names} in {RES}")


def letters(axes, dx=-0.17, dy=1.02):
    for i, ax in enumerate(axes):
        ax.text(dx, dy, f"({'abcdefg'[i]})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")


def fig3():
    # Methods: Fig3_power_decomposition.png
    # 1. Representative day (288 five-minute intervals): facility power and GPU utilization.
    # 2. Facility and IT power with PUE = 1.2; AI load = IT load - idle power; training = 0.34 x AI load where
    #    utilization >= 65 %, inference = the rest. (f) energy of each component over the day.
    d = pd.read_csv(DATA / "decomposition_5min.csv", parse_dates=["timestamp"])
    a = d[d.timestamp.dt.date == pd.Timestamp(REP_DAY).date()].reset_index(drop=True)
    h = np.arange(288) / 12; kW = lambda c: a[c].values / 1000
    Ptot, Pfac, PIT, PAI, Ptr, Pinf = (kW(c) for c in ("total_load_w", "facility_load_w", "total_it_load_w",
                                                        "ai_total_load_w", "ai_training_w", "ai_inference_w"))
    u = a.utilization_gpu_pct.values; Pidle = PIT - PAI
    E = lambda x: x.sum() / 12 / 1000
    Ef, Ei, En, Et, Etot = E(Pfac), E(Pidle), E(Pinf), E(Ptr), E(Ptot)
    LEG = dict(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=7, borderaxespad=0.15, handletextpad=0.4, columnspacing=1.0)
    fig = plt.figure(figsize=(7.16, 8.6))
    gs = fig.add_gridspec(6, 2, width_ratios=[0.34, 0.66], height_ratios=[1, 1, 1, 0.75, 1, 0.6],
                          hspace=0.55, wspace=0.3, left=0.02, right=0.9, top=0.96, bottom=0.06)
    boxes = [("1  Measured input", "$P_{\\rm total}(t)$: facility meter\n$u_{\\rm GPU}(t)$: GPU utilization\n5-min resolution, 24 h\n$P_{\\rm idle}$: Eq. (4)", "#9e9e9e"),
             ("2  Facility / IT split", "$P_{\\rm fac}(t)=P_{\\rm total}(t)\\,(\\mathrm{PUE}-1)/\\mathrm{PUE}$\n$P_{\\rm IT}(t)=P_{\\rm total}(t)-P_{\\rm fac}(t)$\nPUE = 1.2,  Eq. (5)", C["it"]),
             ("3  AI extraction", "$P_{\\rm AI}(t)=P_{\\rm IT}(t)-P_{\\rm idle}$\nEq. (2)", C["ai"]),
             ("4  Mode classification", "$u_{\\rm GPU}(t)\\geq 65\\%$:\ntraining + inference\n$u_{\\rm GPU}(t)<65\\%$: inference only", MODE),
             ("5  Training / inference split", "$P_{\\rm train}(t)=\\beta\\,P_{\\rm AI}(t)$,  $\\beta=0.34$\n$P_{\\rm inf}(t)=P_{\\rm AI}(t)-P_{\\rm train}(t)$\nEq. (6)", C["train"])]
    for i, (title, body, col) in enumerate(boxes):
        bx = fig.add_subplot(gs[i, 0]); bx.axis("off"); bx.set_xlim(0, 1); bx.set_ylim(0, 1)
        bx.add_patch(FancyBboxPatch((0.03, 0.04), 0.94, 0.92, boxstyle="round,pad=0.0,rounding_size=0.06", fc="white", ec=col, lw=1.4))
        bx.add_patch(FancyBboxPatch((0.03, 0.74), 0.94, 0.22, boxstyle="round,pad=0.0,rounding_size=0.06", fc=col, ec=col, lw=1.4))
        bx.text(0.5, 0.85, title, ha="center", va="center", color="white", fontweight="bold", fontsize=8)
        bx.text(0.5, 0.39, body, ha="center", va="center", fontsize=8, linespacing=1.45)
        if i < 4:
            bx.annotate("", xy=(0.5, -0.45 if i != 2 else -0.38), xytext=(0.5, 0.03), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8))
    axs = [fig.add_subplot(gs[0, 1])] + []
    for i in range(1, 5): axs.append(fig.add_subplot(gs[i, 1], sharex=axs[0]))
    ax = axs[0]; ax.plot(h, Ptot, color=C["total"], lw=0.9); ax.set_ylabel("Facility load (kW)"); ax.set_ylim(0, 1000)
    ax2 = ax.twinx(); ax2.plot(h, u, color=C["util"], lw=0.8); ax2.axhline(65, color=C["thr"], ls="--", lw=0.9)
    ax2.set_ylim(0, 100); ax2.set_ylabel("GPU util. (%)", color=C["util"]); ax2.tick_params(axis="y", colors=C["util"])
    ax.legend(handles=[Line2D([], [], color=C["total"], lw=0.9), Line2D([], [], color=C["util"], lw=0.8), Line2D([], [], color=C["thr"], ls="--", lw=0.9)],
              labels=["$P_{\\rm total}$", "$u_{\\rm GPU}$", "65% threshold"], ncol=3, **LEG)
    ax = axs[1]; ax.stackplot(h, PIT, Pfac, colors=[C["it"], C["fac"]], labels=["IT load $P_{\\rm IT}$", "Facility $P_{\\rm fac}$"], lw=0)
    ax.set_ylabel("Power (kW)"); ax.set_ylim(0, 1000); ax.legend(ncol=2, **LEG)
    ax = axs[2]; ax.stackplot(h, Pidle, PAI, colors=[C["idle"], C["ai"]], labels=["Idle $P_{\\rm idle}$", "AI load $P_{\\rm AI}$"], lw=0)
    ax.set_ylabel("IT power (kW)"); ax.set_ylim(0, 1000); ax.legend(ncol=2, **LEG)
    ax = axs[3]; mode = u >= 65; runs, start = [], 0
    for i in range(1, 289):
        if i == 288 or mode[i] != mode[start]:
            ax.axvspan(h[start], i / 12, ymin=0, ymax=0.62, color=MODE if mode[start] else "#e6e6e6", lw=0)
            if mode[start]: runs.append((start / 12, i / 12))
            start = i
    for s, e in runs:
        if e - s >= 1: ax.text((s + e) / 2, 0.31, f"{e - s:.2f} h", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
        else: ax.plot((s + e) / 2, 0.70, marker="v", color="#7a3b63", ms=4, lw=0)
    ax.text(0.99, 0.93, f"{len(runs)} training runs; {int(mode.sum())} of 288 intervals ({mode.sum()/12:.1f} h) at or above 65%",
            transform=ax.transAxes, ha="right", va="top", fontsize=7)
    ax.set_yticks([]); ax.set_ylim(0, 1); ax.set_ylabel("Mode")
    ax.legend(handles=[Patch(color=MODE), Patch(color="#e6e6e6"), Line2D([], [], marker="v", color="#7a3b63", lw=0, ms=4)],
              labels=["Training + inference ($u_{\\rm GPU}\\geq 65\\%$)", "Inference only", "Training run < 1 h"], ncol=3, **LEG)
    ax = axs[4]; ax.stackplot(h, Pidle, Pinf, Ptr, colors=[C["idle"], C["inf"], C["train"]], labels=["Idle", "Inference", "Training"], lw=0)
    ax.set_ylabel("IT power (kW)"); ax.set_ylim(0, 1000); ax.legend(ncol=3, **LEG)
    ax.set_xlabel(f"Hour of day ({pd.Timestamp(REP_DAY):%d %B %Y})"); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 4))
    for i in range(4): plt.setp(axs[i].get_xticklabels(), visible=False)
    for axx in axs + [ax2]:
        for sp in axx.spines.values(): sp.set_visible(True); sp.set_linewidth(0.8)
    letters(axs, dx=-0.13)
    bar = fig.add_subplot(gs[5, :]); left = 0
    for name, v, col, tc in [("Facility", Ef, C["fac"], "black"), ("Idle", Ei, C["idle"], "white"),
                             ("Inference", En, C["inf"], "white"), ("Training", Et, C["train"], "white")]:
        bar.barh(0, v, left=left, color=col, height=0.6, edgecolor="white", lw=0.8)
        if v / Etot > 0.08: bar.text(left + v / 2, 0, f"{name}\n{v:.2f} MWh ({100*v/Etot:.1f}%)", ha="center", va="center", color=tc, fontsize=7)
        else: bar.annotate(f"{name}: {v:.2f} MWh ({100*v/Etot:.1f}%)", xy=(left + v / 2, 0.3), xytext=(left + v / 2, 0.55), ha="center", va="bottom", fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
        left += v
    bar.set_xlim(0, Etot); bar.set_ylim(-0.45, 1.05); bar.set_yticks([])
    for sp in bar.spines.values(): sp.set_visible(True); sp.set_linewidth(0.8)
    bar.set_xlabel(f"Daily energy (MWh); total facility energy on {pd.Timestamp(REP_DAY):%d %B %Y} = {Etot:.2f} MWh")
    bar.text(-0.005, 1.02, "(f)", transform=bar.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")
    fig.savefig(OUT / "Fig3_power_decomposition.png"); plt.close(fig)


def fig4():
    # Methods: Fig4_daily_dispatch.png
    # 1. GAMS Part A report for the representative day (kW, $/kWh). Non-shiftable load = IT load - fixed and rescheduled training.
    # 2. Shaded: top quarter of the price profile. (c) shiftable training on its original schedule and as optimized.
    f = RES / "load_export_Dec11.xlsx"
    if not f.exists():
        print("Fig. 4 skipped: export the 'report' parameter of load.gdx to", f); return
    r = sheet(f, "report", index_col=0).fillna(0); h = np.arange(288) / 12
    c, sb, s, pfix, pit, ptb, pt = [r[k].values for k in ["price", "s_base", "s", "P_fix_train", "P_IT", "P_total_base", "P_total"]]
    nonshift, fac, hi = pit - pfix - s, pt - pit, c >= np.quantile(c, 0.75)
    fig, axs = plt.subplots(3, 1, figsize=(7.16, 5.8), sharex=True, gridspec_kw=dict(height_ratios=[0.8, 1.6, 0.9], hspace=0.12))
    def shade(ax):
        st = None
        for i in range(289):
            on = i < 288 and hi[i]
            if on and st is None: st = i
            if not on and st is not None: ax.axvspan(st / 12, i / 12, color=C["price"], alpha=0.08, lw=0); st = None
    handles = [Patch(color=C["inf"]), Patch(color=C["fix"]), Patch(color=C["flex"]), Patch(color=C["fac"]),
               Line2D([], [], color="black", ls="--", lw=0.8), Line2D([], [], color="black", lw=0.9),
               Line2D([], [], color="#7f7f7f", ls="--", lw=0.9), Patch(color=C["price"], alpha=0.15)]
    labels = ["Idle + inference", "Fixed training $P^{\\rm fix}_{\\rm train}$", "Rescheduled training $P^{\\rm flex}_{\\rm train}$", "Facility overhead",
              "$P_{\\rm total}$ without shifting", "$P_{\\rm total}$ optimized", "Original schedule $f_{\\rm flex}P_{\\rm train}$", "Top-quartile price"]
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.905), ncol=4, fontsize=7, columnspacing=1.2, handletextpad=0.5)
    ax = axs[0]; shade(ax); ax.step(h, c, where="post", color=C["price"], lw=0.9); ax.set_ylabel("Price ($/kWh)"); ax.margins(y=0.08)
    ax = axs[1]; shade(ax)
    ax.stackplot(h, nonshift, pfix, s, fac, step="post", colors=[C["inf"], C["fix"], C["flex"], C["fac"]], lw=0)
    ax.step(h, ptb, where="post", color="black", ls="--", lw=0.8); ax.step(h, pt, where="post", color="black", lw=0.9)
    ax.set_ylabel("Power (kW)"); ax.set_ylim(0, 1000)
    eqs = ("$P_{\\rm IT}(t)=P_{\\rm idle}+P_{\\rm AI}(t)$\n\n$P_{\\rm AI}(t)=P_{\\rm inf}(t)+P_{\\rm train}(t)$\n\n"
           "$P_{\\rm train}(t)=P^{\\rm fix}_{\\rm train}(t)+P^{\\rm flex}_{\\rm train}(t)$\n\n$P_{\\rm total}(t)=(1+\\alpha)\\,P_{\\rm IT}(t)$")
    ax.text(0.985, 0.95, eqs, transform=ax.transAxes, ha="right", va="top", fontsize=8, linespacing=1.0,
            bbox=dict(boxstyle="round,pad=0.45", fc="#f7f7f7", ec="#8b1a1a", lw=1.1))
    ax = axs[2]; shade(ax); ax.step(h, sb, where="post", color="#7f7f7f", ls="--", lw=0.9)
    ax.fill_between(h, s, step="post", color=C["flex"], alpha=0.6, lw=0)
    ax.set_ylabel("Shiftable\ntraining (kW)"); ax.set_ylim(0, max(s.max(), sb.max()) * 1.2)
    ax.set_xlabel(f"Hour of day ({pd.Timestamp(REP_DAY):%d %B %Y})"); ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 3))
    for i, axx in enumerate(axs):
        axx.text(0.008, 0.97, f"({'abc'[i]})", transform=axx.transAxes, fontsize=9, fontweight="bold", va="top")
    fig.savefig(OUT / "Fig4_daily_dispatch.png"); plt.close(fig)


def fig5():
    # Methods: Fig5_load_sensitivity.png
    # 1. GAMS Part B: training load of the representative day scaled by -50 % to +50 % (13 cases), LP re-solved for each.
    # 2. (a) daily saving, labels as a share of the day's cost; (b) saving x number of days, for five cases.
    f = first("sensitivity_export_Dec11.xlsx", "sensitivity.xlsx")
    sens = sheet(f, "sens", "daily", index_col=0).fillna(0)
    sh = sheet(f, "sens_h", "horizons", header=0); sh.columns = ["sc", "hz", "days", "saving_USD", "shifted_MWh"]; sh["sc"] = sh.sc.ffill()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.8), gridspec_kw=dict(wspace=0.38))
    a1.plot(sens.load_change * 100, sens.saving_USD_day, "o-", color=C["flex"], ms=3.5, lw=1)
    for k, (o, ha, va) in {"m50": ((8, -6), "left", "top"), "base": ((8, -6), "left", "top"), "p50": ((-8, 4), "right", "bottom")}.items():
        x, y = sens.loc[k, "load_change"] * 100, sens.loc[k, "saving_USD_day"]
        a1.annotate(f"${y:.2f}\n({sens.loc[k, 'saving_pct']:.2f}% of cost)", xy=(x, y), xytext=o, textcoords="offset points", ha=ha, va=va, fontsize=7)
    a1.set_xlabel("Change in training load (%)"); a1.set_ylabel("Daily cost saving ($)")
    a1.set_ylim(0, 65); a1.set_xticks([-50, -25, 0, 25, 50]); a1.set_xlim(-58, 58)
    a1.set_title("Saving scales almost linearly with training load")
    names = {"m50": "−50%", "m20": "−20%", "base": "base", "p20": "+20%", "p50": "+50%"}
    for k, col in zip(names, ["#9ecae1", "#6baed6", "#000000", "#2171b5", "#08306b"]):
        d = sh[sh.sc == k]
        a2.plot(d.days, d.saving_USD / 1000, "o-", color=col, ms=3, lw=1.6 if k == "base" else 1)
        a2.text(372, d.saving_USD.iloc[-1] / 1000, names[k], fontsize=7, va="center", color=col)
    a2.set_xticks([7, 30, 91, 182, 365]); a2.set_xlabel("Horizon (days)"); a2.set_ylabel("Cumulative saving (k$)")
    a2.set_xlim(0, 400); a2.margins(y=0.04); a2.set_title("Projected saving by horizon")
    letters((a1, a2)); fig.savefig(OUT / "Fig5_load_sensitivity.png"); plt.close(fig)


def fflex_table():
    d = sheet(RES / "fflex.xlsx", "by_day", "fx", header=0)
    d = d.rename(columns={d.columns[0]: "case", d.columns[1]: "day"}); d["case"] = d.case.ffill(); d["peak_cut_pct"] = d.peak_cut_pct.fillna(0)
    return d


def fig6():
    # Methods: Fig6_fflex_sensitivity.png
    # 1. GAMS Part D: f_flex = 0.1 ... 1.0, LP solved for each of the 52 real days with the base price.
    # 2. (a) mean daily saving, P5-P95 across days, and the representative day; (b) days with a lower facility peak and
    #    the median peak reduction on those days.
    d = fflex_table(); rep = pd.read_excel(ROOT / "gams" / "Data_days_MC.xlsx", sheet_name="dates")
    rep_day = rep.loc[rep.date.astype(str) == REP_DAY, "day"].iloc[0]
    rows = []
    for _, g in d.groupby("case"):
        low = g[g.peak_cut_pct > 1e-4]
        rows.append(dict(f=g.f_flex.iloc[0], mean=g.saving_USD_day.mean(), p5=np.percentile(g.saving_USD_day, 5),
                         p95=np.percentile(g.saving_USD_day, 95), rep=g.loc[g.day == rep_day, "saving_USD_day"].iloc[0],
                         days=len(low), cut=low.peak_cut_pct.median()))
    df = pd.DataFrame(rows).sort_values("f")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.16, 2.7), gridspec_kw=dict(wspace=0.55))
    a1.fill_between(df.f, df.p5, df.p95, color=C["flex"], alpha=0.2, lw=0)
    a1.plot(df.f, df["mean"], "o-", color=C["flex"], ms=3.5, lw=1.2); a1.plot(df.f, df.rep, "s--", color="#555555", ms=3, lw=0.8)
    a1.axvline(0.3, color="#999999", ls=":", lw=0.8)
    a1.set_xlabel("Shiftable fraction of training $f_{\\rm flex}$"); a1.set_ylabel("Daily cost saving ($)"); a1.set_xlim(0.05, 1.05); a1.set_ylim(0, 400)
    a1.legend(handles=[Line2D([], [], color=C["flex"], marker="o", ms=3.5), plt.Rectangle((0, 0), 1, 1, color=C["flex"], alpha=0.2),
                       Line2D([], [], color="#555555", ls="--", marker="s", ms=3)],
              labels=["Mean, 52 days", "P5–P95 across days", f"{pd.Timestamp(REP_DAY):%d %B %Y}"], loc="upper left", fontsize=7)
    a1.set_title("Saving grows linearly with $f_{\\rm flex}$")
    a2.bar(df.f, df.days, width=0.06, color=C["price"], alpha=0.7)
    a2.set_xlabel("Shiftable fraction of training $f_{\\rm flex}$"); a2.set_ylabel("Days with peak lowered (of 52)", color=C["price"])
    a2.tick_params(axis="y", colors=C["price"]); a2.set_ylim(0, 26); a2.set_xlim(0.05, 1.05)
    a2b = a2.twinx(); a2b.plot(df.f, df.cut, "o-", color="black", ms=3.5, lw=1.2); a2b.set_ylabel("Median peak reduction (%)"); a2b.set_ylim(0, 26)
    a2.axvline(0.3, color="#999999", ls=":", lw=0.8); a2.set_title("Fewer days, deeper cuts")
    for sp in list(a1.spines.values()) + list(a2.spines.values()) + list(a2b.spines.values()): sp.set_visible(True)
    a2.spines["left"].set_color(C["price"])
    letters((a1, a2), dx=-0.2); fig.savefig(OUT / "Fig6_fflex_sensitivity.png"); plt.close(fig)


def fig7():
    # Methods: Fig7_threshold_sensitivity.png
    # 1. GPU utilization of all intervals of the 52 days, as the share of intervals in 5-point ranges.
    # 2. Thresholds 55-75 %: decomposition and LP repeated for each day (f_flex = 0.3, base price);
    #    (b) mean saving with P5-P95 across days and the saving per MWh shifted.
    uu = pd.read_csv(DATA / "decomposition_5min.csv", usecols=["utilization_gpu_pct"]).utilization_gpu_pct.values
    T = pd.read_csv(RES / "threshold_sensitivity.csv"); th = T.threshold.values
    fig, (b1, b2) = plt.subplots(2, 1, figsize=(3.15, 4.0), gridspec_kw=dict(hspace=0.75))
    b1.hist(uu, bins=np.arange(0, 105, 5), weights=np.full(uu.size, 100 / uu.size), color=C["inf"], alpha=0.7, edgecolor="white", lw=0.3)
    b1.axvspan(55, 75, color="0.85", zorder=0); b1.axvline(65, color="black", lw=0.9)
    b1.set_ylim(0, 17); b1.text(65, 16.6, "65% base", fontsize=7, va="top", ha="center", bbox=dict(fc="white", ec="none", pad=0.5))
    b1.set_xlabel("GPU utilization (%)"); b1.set_ylabel("Share of intervals (%)"); b1.set_xlim(0, 100)
    b1.set_title("Utilization, 52 days; range tested shaded")
    b2.errorbar(th, T.mean_saving, yerr=[T.mean_saving - T.p5, T.p95 - T.mean_saving], fmt="o-", color=C["flex"], ms=3.5, lw=1,
                capsize=2.5, elinewidth=0.8, label="Mean saving, P5–P95")
    b2.set_xlabel("GPU utilization threshold (%)"); b2.set_ylabel("Daily saving ($)"); b2.set_xticks(th); b2.set_ylim(-5, 165)
    bt = b2.twinx(); bt.spines["right"].set_visible(True)
    bt.plot(th, T.usd_per_MWh, "s--", color="black", ms=3, lw=0.9, label="$ per MWh shifted"); bt.set_ylim(0, 110); bt.set_ylabel("Saving per MWh ($)")
    h1, l1 = b2.get_legend_handles_labels(); h2, l2 = bt.get_legend_handles_labels()
    b2.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7, ncol=2, columnspacing=0.8, handlelength=1.6, borderaxespad=0.2)
    b2.set_title("Saving falls; $ per MWh does not")
    letters((b1, b2), dx=-0.24, dy=1.04); fig.savefig(OUT / "Fig7_threshold_sensitivity.png"); plt.close(fig)


def day_training_MWh():
    dd = pd.read_excel(ROOT / "gams" / "Data_days_MC.xlsx", sheet_name="train", index_col=0)
    return dd.sum(axis=1).values / 1000 / 12 / 1000          # W x 5 min -> MWh per day


def fig8():
    # Methods: Fig8_montecarlo.png
    # 1. GAMS Part C: 1,000 trials, each a random one of the 52 real days with a +/-5 % (1 s.d.) price deviation per interval.
    # 2. (a) number of trials by daily saving (30 equal ranges; the bars hold all 1,000 trials), mean and P5/P95 lines;
    #    (b) saving against the day's training energy; (c) mean x days with P5-P95 = mean +/- 1.645 sqrt(days) s.d.
    f = first("montecarlo_export_Dec11.xlsx", "montecarlo.xlsx")
    mc = sheet(f, "mc", "trials", index_col=0); mh = sheet(f, "mc_h", "horizons", index_col=0)
    Etr = day_training_MWh(); mc["Etr"] = Etr[mc.day.astype(int).values - 1]
    mc["cut"] = (mc.peak_base_kW - mc.peak_opt_kW) > 1e-6; sv = mc.saving_USD_day; p5, p95 = np.quantile(sv, [0.05, 0.95])
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.16, 2.7), gridspec_kw=dict(wspace=0.45))
    a1.hist(sv, bins=30, color=C["flex"], alpha=0.75, edgecolor="white", lw=0.3)
    for v, ls in [(sv.mean(), "-"), (p5, "--"), (p95, "--")]: a1.axvline(v, color="black", ls=ls, lw=0.8)
    a1.set_ylim(0, 100)
    a1.text(0.98, 0.98, f"mean ${sv.mean():.1f} (solid)\nP5–P95 ${p5:.1f}–{p95:.1f} (dashed)\nn = {len(mc)} trials", transform=a1.transAxes,
            ha="right", va="top", fontsize=7, bbox=dict(fc="white", ec="none", pad=1.5))
    a1.set_xlabel("Daily cost saving ($)"); a1.set_ylabel("Number of trials"); a1.set_title("Spread across real days")
    a2.scatter(mc.Etr[~mc.cut], sv[~mc.cut], s=6, facecolors="none", edgecolors=C["inf"], lw=0.5, label="Peak unchanged")
    a2.scatter(mc.Etr[mc.cut], sv[mc.cut], s=6, color=C["price"], lw=0, label=f"Peak lowered ({mc.cut.sum()})")
    a2.set_xlabel("Training energy of the day (MWh)"); a2.set_ylabel("Daily cost saving ($)"); a2.set_ylim(-5, 205)
    a2.legend(loc="upper right", fontsize=7, handletextpad=0.1, borderaxespad=0.1); a2.set_title("Driven by training volume")
    d = mh["days"].values; m = mh["saving_mean_USD"].values / 1000
    a3.errorbar(d, m, yerr=[m - mh["saving_P5_USD"].values / 1000, mh["saving_P95_USD"].values / 1000 - m], fmt="o-", color="black",
                ms=3, lw=1, capsize=2.5, elinewidth=0.8)
    a3.text(345, m[-1] + 1.4, f"${m[-1]:.1f}k ({mh['saving_P5_USD'].iloc[-1]/1000:.1f}–{mh['saving_P95_USD'].iloc[-1]/1000:.1f}k)", ha="right", va="bottom", fontsize=7)
    a3.set_xticks([30, 91, 182, 365]); a3.set_xlabel("Horizon (days)"); a3.set_ylabel("Cumulative saving (k$)")
    a3.set_title("Projected saving, P5–P95"); a3.set_xlim(-10, 390); a3.set_ylim(0, 23)
    letters((a1, a2, a3), dx=-0.27); fig.savefig(OUT / "Fig8_montecarlo.png"); plt.close(fig)


def fig9():
    # Methods: Fig9_52_days.png
    # 1. Daily training energy of the 52 days; 2. daily saving at f_flex = 0.3 and the base price (GAMS Part D),
    #    filled where the facility peak was also lowered.
    d = fflex_table(); g = d[d.case == "f03"].copy(); g["k"] = g.day.str[1:].astype(int); g = g.sort_values("k")
    E = day_training_MWh(); xi = g.k.values; low = (g.peak_cut_pct > 1e-4).values; sav = g.saving_USD_day.values
    fig, (c1, c2) = plt.subplots(2, 1, figsize=(3.15, 3.3), sharex=True, gridspec_kw=dict(hspace=0.35))
    c1.bar(np.arange(1, len(E) + 1), E, color=C["flex"], width=0.75); c1.set_ylabel("Training (MWh/day)"); c1.set_title("Daily training energy")
    c2.bar(xi[~low], sav[~low], color="white", edgecolor=C["inf"], lw=0.6, width=0.75, label="Peak unchanged")
    c2.bar(xi[low], sav[low], color=C["price"], width=0.75, label=f"Peak lowered ({low.sum()} days)")
    c2.set_ylabel("Saving ($/day)"); c2.set_ylim(0, 205); c2.legend(loc="upper right", fontsize=7, borderaxespad=0.1)
    c2.set_title("Daily saving follows training volume")
    c2.set_xticks([1, 10, 20, 30, 40, 52]); c2.set_xlabel("Day (52 days, 12 Mar – 17 Sep 2021)"); c2.set_xlim(0, 53)
    letters((c1, c2), dx=-0.22, dy=1.04); fig.savefig(OUT / "Fig9_52_days.png"); plt.close(fig)


if __name__ == "__main__":
    for f in (fig3, fig4, fig5, fig6, fig7, fig8, fig9):
        f(); print("done:", f.__name__)
