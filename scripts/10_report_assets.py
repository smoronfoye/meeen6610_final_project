"""Report assets: test-set figures with bootstrap CIs and LaTeX tables.

Reads only results/*.csv (no data access), so it runs in seconds.

Outputs:
    figures/fig_ip_test.png          Ip NRMSE on the held-out test shots, 95% bootstrap CIs
    figures/fig_task21_signals.png   per-signal NRMSE of the full Task 2-1 model (test, all windows)
    figures/fig_campaign.png         Ip NRMSE by experimental campaign (test shots)
    report/paper/tables/*.tex        tables included by report/paper/main.tex
    results/report_numbers.csv       every number quoted in the report, with CI
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
TAB = ROOT / "report" / "paper" / "tables"
TAB.mkdir(parents=True, exist_ok=True)

# Validated categorical palette (fixed order; colour follows the entity).
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "violet": "#6a4ce2", "grey": "#8c8c8c", "text": "#191919"}
plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "savefig.dpi": 300, "font.family": "serif", "mathtext.fontset": "dejavuserif",
})
COL1, COL2 = 3.5, 7.16   # IEEE column / page width [in]

PUB = {  # TokaMark paper, Task 2-1, all windows
    "random": {"task": {"Mean": 0.8174, "CNN": 0.2751, "CNN+LSTM": 0.2197},
               "ip": {"Mean": 0.979, "CNN": 0.282, "CNN+LSTM": 0.143}},
    "temporal": {"task": {"Mean": 0.8966, "CNN": 1.757, "CNN+LSTM": 0.5597},
                 "ip": {"Mean": 0.773, "CNN": 1.293, "CNN+LSTM": 0.235}},
}
SHORT = {
    "Mean": "Mean", "Persistence": "Persistence", "ARX (ridge)": "ARX",
    "B: linear circuit": "B: circuit", "B: circuit + NBI": "B: circuit + NBI",
    "A+B: transformer circuit": "A+B", "A+B: transformer circuit + NBI": "A+B + NBI",
    "A0: plasma circuit (constant L_p, R_p), measured V_loop": "A0 (meas. $V_{loop}$)",
    "A1: plasma circuit (+ NBI-dependent resistance), measured V_loop": "A1 (meas. $V_{loop}$)",
    "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop": "A2 (meas. $V_{loop}$)",
}
RNG = np.random.default_rng(0)
numbers: list[dict] = []


def boot(x, n=5000):
    """Mean and 95% percentile-bootstrap CI over shots."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = RNG.choice(x, (n, x.size)).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def per_shot(kind, protocol, scope):
    return pd.read_csv(RES / f"{kind}_per_shot_{protocol}_test_{scope}.csv")


def record(tag, protocol, scope, model, signal, m, lo, hi):
    numbers.append(dict(tag=tag, protocol=protocol, scope=scope, model=model, signal=signal,
                        mean=m, ci_lo=lo, ci_hi=hi))


# ---------------------------------------------------------------- Ip test figure
def fig_ip_test():
    models = ["Persistence", "ARX (ridge)", "A+B: transformer circuit + NBI",
              "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop"]
    labels = ["Pers.", "ARX", "A+B*", "A*"]
    fig, axes = plt.subplots(1, 2, figsize=(COL1, 2.3), sharey=True)
    for ax, protocol in zip(axes, ["random", "temporal"]):
        x = np.arange(len(models))
        for j, (scope, col, name) in enumerate([("plasma", C["blue"], "plasma phase"),
                                                 ("all", C["orange"], "all windows")]):
            d = per_shot("nrmse", protocol, scope)
            d = d[d.signal == "ip"]
            st = [boot(d[d.model == m].nrmse) for m in models]
            for m, s in zip(models, st):
                record("ip_nrmse", protocol, scope, m, "ip", *s)
            mean = np.array([s[0] for s in st])
            err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
            ax.bar(x + (j - 0.5) * 0.4, mean, 0.38, color=col, label=name,
                   yerr=err, error_kw=dict(lw=0.8, capsize=1.5, ecolor=C["text"]))
        for k, ls in [("CNN+LSTM", "--"), ("CNN", ":")]:
            v = PUB[protocol]["ip"][k]
            if v < 0.4:
                ax.axhline(v, color=C["violet"], ls=ls, lw=1)
                ax.text(-0.45, v + 0.004, f"{k}", color=C["text"], fontsize=6,
                        ha="left", va="bottom")
        ax.set_xticks(x, labels, fontsize=6)
        ax.set_title(f"{protocol} split, test")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("$I_p$ NRMSE")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=2, loc="lower center", frameon=False)
    fig.tight_layout(pad=0.3, rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "fig_ip_test.png")
    plt.close(fig)


# ------------------------------------------------------- Task 2-1 per-signal figure
SIG_LABEL = {
    "ip": "$I_p$", "sol_current": "$I_{sol}$", "coil_current": "PF coils",
    "elongation": "$\\kappa$", "elongation_axis": "$\\kappa_{axis}$",
    "triangularity_upper": "$\\delta_{u}$", "triangularity_lower": "$\\delta_{l}$",
    "x_point_r": "$R_X$", "x_point_z": "$Z_X$", "minor_radius": "$a$",
    "magnetic_axis_r": "$R_{axis}$", "magnetic_axis_z": "$Z_{axis}$", "q95": "$q_{95}$",
    "beta_tor": "$\\beta_t$", "beta_pol": "$\\beta_p$", "beta_normal": "$\\beta_N$",
    "bvac_rmag": "$B_{vac}$", "bphi_rmag": "$B_\\phi$",
}


def fig_task21_signals():
    ours = "A+B + GBT eq. (ours)"
    sig = list(SIG_LABEL)
    fig, ax = plt.subplots(figsize=(COL2, 1.9))
    x = np.arange(len(sig))
    for j, (protocol, col) in enumerate([("random", C["blue"]), ("temporal", C["orange"])]):
        d = per_shot("task21", protocol, "all")
        st = [boot(d[(d.model == ours) & (d.signal == s)].nrmse) for s in sig]
        for s, v in zip(sig, st):
            record("task21_signal", protocol, "all", ours, s, *v)
        mean = np.array([s[0] for s in st])
        err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
        ax.bar(x + (j - 0.5) * 0.4, mean, 0.38, color=col, label=f"ours, {protocol} split",
               yerr=err, error_kw=dict(lw=0.7, capsize=1, ecolor=C["text"]))
        mean_bl = [d[(d.model == "Mean") & (d.signal == s)].nrmse.mean() for s in sig]
        ax.scatter(x + (j - 0.5) * 0.4, mean_bl, marker="_", s=40, color=C["text"], zorder=3,
                   label="Mean baseline" if j == 0 else None)
    ax.axvline(2.5, color=C["grey"], lw=0.8)
    ax.text(1, 1.36, "currents (A+B)", ha="center", fontsize=7)
    ax.text(10.5, 1.36, "equilibrium (gradient boosting on magnetics)", ha="center", fontsize=7)
    ax.set_xticks(x, [SIG_LABEL[s] for s in sig])
    ax.set_ylim(0, 1.45)
    ax.set_ylabel("NRMSE (test)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_task21_signals.png")
    plt.close(fig)


# ---------------------------------------------------------------- campaign figure
def fig_campaign():
    p = pd.read_csv(RES / "posthoc_campaign_shift_per_shot.csv")
    p = p[p.split == "test"]
    models = [("ARX (ridge)", "ARX", C["orange"]),
              ("A+B: transformer circuit + NBI", "A+B (ours)", C["blue"]),
              ("A1: plasma circuit (+ NBI-dependent resistance), measured V_loop",
               "A1, meas. $V_{loop}$ (ours)", C["aqua"])]
    groups = [("random", c) for c in ["M5", "M6", "M7", "M8", "M9"]] + \
             [("temporal", c) for c in ["M8", "M9"]]
    fig, ax = plt.subplots(figsize=(COL1, 2.1))
    x = np.arange(len(groups)) + np.array([0] * 5 + [0.6] * 2)
    for j, (m, lab, col) in enumerate(models):
        st = []
        for prot, camp in groups:
            v = p[(p.model == m) & (p.protocol == prot) & (p.campaign == camp)].nrmse
            st.append(boot(v))
            record("ip_by_campaign", prot, f"plasma/{camp}", m, "ip", *st[-1])
        mean = np.array([s[0] for s in st])
        err = np.array([[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]])
        ax.bar(x + (j - 1) * 0.27, mean, 0.25, color=col, label=lab, yerr=err,
               error_kw=dict(lw=0.6, capsize=1, ecolor=C["text"]))
    n = [p[(p.protocol == a) & (p.campaign == b)].shot.nunique() for a, b in groups]
    ax.set_xticks(x, [f"{b}\n{'rand.' if a == 'random' else 'temp.'}\nn={k}"
                      for (a, b), k in zip(groups, n)], fontsize=6)
    ax.axvline(4.8, color=C["grey"], lw=0.8)
    ax.set_ylabel("$I_p$ NRMSE (plasma phase)")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0), fontsize=6)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / "fig_campaign.png")
    plt.close(fig)


# ------------------------------------------------------------------- LaTeX tables
def f3(v):
    return "--" if v is None or not np.isfinite(v) else f"{v:.3f}"


def tab_currents():
    """Ip / solenoid / PF-coil NRMSE on the test shots (both protocols, both scopes)."""
    rows = ["Mean", "Persistence", "ARX (ridge)", "B: linear circuit",
            "A+B: transformer circuit + NBI",
            "A2: plasma circuit (+ NBI + l_i-dependent inductance), measured V_loop"]
    cols = [(p, s) for p in ["random", "temporal"] for s in ["plasma", "all"]]
    data = {p: pd.read_csv(RES / f"nrmse_{p}_test.csv", header=[0, 1], index_col=0) for p in ["random", "temporal"]}
    best = {}
    for sig in ["ip", "sol_current", "coil_current"]:
        for p, s in cols:
            col = data[p][(s, sig)].reindex(rows).drop(index=rows[-1] if sig != "ip" else [])
            best[(sig, p, s)] = col.min()
    out = [r"\begin{tabular}{l" + "cccc" * 1 + "}", r"\toprule",
           r" & \multicolumn{2}{c}{random split} & \multicolumn{2}{c}{temporal split}\\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"Model & plasma & all & plasma & all\\", r"\midrule"]
    for sig, name in [("ip", "$I_p$"), ("sol_current", "$I_{sol}$"), ("coil_current", "PF coils (mean of 10)")]:
        out.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{name}}}}}\\")
        for r in rows:
            vals = []
            for p, s in cols:
                v = data[p][(s, sig)].get(r, np.nan)
                txt = f3(v)
                if np.isfinite(v) and abs(v - best[(sig, p, s)]) < 1e-12:
                    txt = rf"\textbf{{{txt}}}"
                vals.append(txt)
            if all(v == "--" for v in vals):
                continue
            out.append(f"\\quad {SHORT[r]} & " + " & ".join(vals) + r"\\")
        if sig == "ip":
            out.append(r"\quad CNN+LSTM \cite{tokamark} & -- & " + f3(PUB['random']['ip']['CNN+LSTM'])
                       + " & -- & " + f3(PUB['temporal']['ip']['CNN+LSTM']) + r"\\")
        if sig == "sol_current":
            out.append(r"\quad CNN+LSTM \cite{tokamark} & -- & 0.088 & -- & 0.200\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_currents.tex").write_text("\n".join(out) + "\n")


def tab_task21():
    out = [r"\begin{tabular}{lcc}", r"\toprule", r"Model & random & temporal\\", r"\midrule"]
    t = {p: pd.read_csv(RES / f"task21_{p}_test.csv") for p in ["random", "temporal"]}
    for k in ["Mean", "CNN", "CNN+LSTM"]:
        out.append(f"{k} \\cite{{tokamark}} & {f3(PUB['random']['task'][k])} & {f3(PUB['temporal']['task'][k])}\\\\")
    out.append(r"\midrule")
    names = [("Mean", "Mean (ours, check)"), ("ARX + ridge eq.", "ARX + ridge"),
             ("ARX + GBT eq.", "ARX + GBT"), ("A+B + ridge eq. (ours)", "A+B + ridge (ours)"),
             ("A+B + GBT eq. (ours)", "A+B + GBT (ours)")]
    for m, lab in names:
        v = [t[p][(t[p].model == m) & (t[p].scope == "all")]["TASK (18 signals)"].iloc[0] for p in ["random", "temporal"]]
        for p, x in zip(["random", "temporal"], v):
            d = per_shot("task21", p, "all")
            d = d[d.model == m].groupby("shot").nrmse.mean()
            record("task_nrmse", p, "all", m, "TASK", *boot(d))
        out.append(f"{lab} & {f3(v[0])} & {f3(v[1])}\\\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_task21.tex").write_text("\n".join(out) + "\n")


def tab_closed_loop():
    s = pd.read_csv(RES / "closed_loop_test_summary.csv")
    pr = pd.read_csv(RES / "closed_loop_test_paired.csv")
    fam = [("Adaptive (Lyapunov)", "Adaptive"), ("Fixed-parameter", "Fixed"), ("PID", "PID")]
    sc = [("nominal", "nom."), ("drift", "drift"), ("step", "step")]
    out = [r"\begin{tabular}{llccc}", r"\toprule",
           r"Budget & Controller & " + " & ".join(b for _, b in sc) + r"\\", r"\midrule"]
    for b in [0.25, 0.5, 1.0]:
        for i, (f, lab) in enumerate(fam):
            vals = []
            for scn, _ in sc:
                r = s[(s.budget == b) & (s.scenario == scn)]
                v = r[r.family == f].rms_err_kA.iloc[0]
                txt = f"{v:.2f}"
                if v == r.rms_err_kA.min():
                    txt = rf"\textbf{{{txt}}}"
                if f != "Adaptive (Lyapunov)":
                    q = pr[(pr.budget == b) & (pr.scenario == scn) & (pr.versus == f)].iloc[0]
                    txt += f" ({100 * q.frac_adaptive_better:.0f}\\%)"
                vals.append(txt)
            first = rf"\multirow{{3}}{{*}}{{{b:g}}}" if i == 0 else ""
            out.append(f"{first} & {lab} & " + " & ".join(vals) + r"\\")
        if b != 1.0:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_closed_loop.tex").write_text("\n".join(out) + "\n")


def tab_online():
    o = pd.read_csv(RES / "online_test.csv")
    out = [r"\begin{tabular}{llcccc}", r"\toprule",
           r" & & \multicolumn{2}{c}{A+B} & \multicolumn{2}{c}{A1 (meas. $V_{loop}$)}\\",
           r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
           r"Split & Horizon & fixed & adaptive & fixed & adaptive\\", r"\midrule"]
    for _, r in o.iterrows():
        a = [r["A+B: transformer circuit + NBI"], r["A+B adaptive (Lyapunov observer)"],
             r["A1: plasma circuit (+ NBI-dependent resistance), measured V_loop"],
             r["A1 adaptive (Lyapunov observer), measured V_loop"]]
        cells = []
        for i in (0, 2):
            fx, ad = a[i], a[i + 1]
            cells += [f3(fx), rf"\textbf{{{f3(ad)}}}" if ad < fx else f3(ad)]
        out.append(f"{r.protocol} & {r.horizon_ms} ms & " + " & ".join(cells) + r"\\")
    out += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_online.tex").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    fig_ip_test()
    fig_task21_signals()
    fig_campaign()
    tab_currents()
    tab_task21()
    tab_closed_loop()
    tab_online()
    pd.DataFrame(numbers).to_csv(RES / "report_numbers.csv", index=False)
    print(pd.DataFrame(numbers).query("tag in ['ip_nrmse','task_nrmse']").round(4).to_string())
