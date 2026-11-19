"""Figures 3 and 4, using the archived three-qubit estimates."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from .coefficient_errors import relative_error_data, plot_error_comparison, write_error_table
import numpy as np


def frequency_data(result):
    terms = result["model"]["terms"]
    records = [result["frequency"][term["label"]] for term in terms]
    true_frequency = np.array([term["omega"] for term in terms])
    estimate = np.array([record["omega_hat"] for record in records])
    absolute_error = np.abs(estimate - true_frequency)
    error_bound = np.array([record["frequency_error_bound"] for record in records])
    return true_frequency, estimate, absolute_error, error_bound


def relative_errors(coefficient, result, phase):
    values = []
    for term in result["model"]["terms"]:
        label = term["label"]
        truth = term[coefficient]
        if phase == "before":
            estimate = result["coefficients"][label][f"{coefficient}_hat"]
        else:
            estimate = result["refinement"][label][coefficient]["estimate"]
        values.append(100 * abs(estimate - truth) / abs(truth))
    return np.array(values)


def coefficient_error_data(result):
    terms = result['model']['terms']
    names = [(term['label'],kind) for term in terms for kind in ('B','C')]
    truth = [term[kind] for term in terms for kind in ('B','C')]
    initial = [result['coefficients'][lab][kind+'_hat'] for lab,kind in names]
    final = [result['refinement'][lab][kind]['estimate'] for lab,kind in names]
    bounds = [result['refinement'][lab][kind]['error_bound'] for lab,kind in names]
    return names, relative_error_data(truth, initial, final, bounds)


def plot_frequency(baseline, output, font):
    terms = baseline['model']['terms']
    names = [term['label'] for term in terms]

    plt.rcParams.update({
        "font.family": font,
        "font.size": 10.3,
        "mathtext.fontset": "stix",
        "axes.linewidth": 0.72,
        "axes.unicode_minus": True,
        "xtick.major.width": 0.72,
        "ytick.major.width": 0.72,
        "savefig.facecolor": "white",
    })
    blue = ("#2587a7", "#19647e")
    gold = ("#efb34c", "#98641c")
    ink = "#25282a"
    dash = (0, (3.5, 2.3))


    def bars(ax, x, y, width, style, **kwargs):
        face, edge = style
        return ax.bar(x, y, width, color=face, edgecolor=edge, linewidth=0.55, **kwargs)


    def key(style, label):
        face, edge = style
        return Patch(facecolor=face, edgecolor=edge, linewidth=0.55, label=label)


    def style_panel(ax, panel):
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="y", length=3, pad=3.5)
        ax.tick_params(axis="x", length=0, pad=5)
        ax.text(0, 1.055, f"({panel})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=10.7, weight="bold")


    def truth_lines(ax, x, values, half_width):
        for center, value in zip(x, values):
            ax.hlines(value, center-half_width, center+half_width,
                      color=ink, linestyles=dash, linewidth=1.0, zorder=5)


    def save(fig, name):
        for extension in ('png','pdf','svg'):
            fig.savefig(output / f"{name}.{extension}", dpi=600)
        plt.close(fig)


    x = np.arange(len(names))
    true_frequency, est_frequency, freq_abs, freq_bound = frequency_data(baseline)
    freq_abs *= 1e3
    freq_bound *= 1e3
    truth_key = Line2D([], [], color=ink, linestyle=dash, lw=1.0, label="True value")

    fig, (freq_ax, err_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(4.95, 4.0), gridspec_kw={"height_ratios": [1, 1]}
    )
    fig.subplots_adjust(left=0.174, right=0.969, bottom=0.112, top=0.88, hspace=0.45)
    style_panel(freq_ax, "a")
    style_panel(err_ax, "b")
    bars(freq_ax, x, est_frequency, 0.18, blue)
    truth_lines(freq_ax, x, true_frequency, 0.18)
    for center, estimated in zip(x, est_frequency):
        freq_ax.text(center, estimated+0.06, f"{estimated:#.4g}",
                     ha="center", va="bottom", fontsize=9.4)
    freq_ax.set_ylabel("Frequency", labelpad=8)
    freq_ax.set_yticks([0, 0.5, 1, 1.5])
    freq_ax.set_ylim(0, 1.71)
    freq_ax.legend(handles=[key(blue, "Estimate"), truth_key], loc="lower center",
                   bbox_to_anchor=(0.56, 1.09), ncol=2, frameon=False, fontsize=9.7,
                   handlelength=1.55, columnspacing=1.35, borderaxespad=0)
    for offset, vals, color in ((-0.11, freq_abs, blue), (0.11, freq_bound, gold)):
        bars(err_ax, x+offset, vals, 0.15, color)
        for center, v in zip(x+offset, vals):
            err_ax.text(center, v+0.86, f"{v:#.4g}",
                        ha="center", va="bottom", color=color[1], fontsize=9.3)
    err_ax.set_ylabel(r"Frequency error ($\times 10^{-3}$)", labelpad=7)
    err_ax.set_yticks([0, 10, 20, 30])
    err_ax.set_ylim(0, 30.6)
    err_ax.set_xlim(-0.54, len(x)-0.46)
    err_ax.set_xticks(x, names)
    err_ax.set_xlabel("Pauli term", labelpad=3)
    err_ax.legend(handles=[key(blue, "Absolute error"), key(gold, "Error bound")],
                  loc="lower center", bbox_to_anchor=(0.56, 1.09), ncol=2,
                  frameon=False, fontsize=9.7, handlelength=1.55,
                  columnspacing=1.35, borderaxespad=0)
    save(fig, "three_qubit_frequency_bars")

def plot_coefficients(baseline, output, font):
    if baseline['model']['ramsey_shots_per_quadrature'] != 10**9:
        raise ValueError('Paper coefficient figures use one finite 10^9-shot run.')
    coefficient_names, data = coefficient_error_data(baseline)
    labels = ['$'+rf'{kind}_{{\mathrm{{{lab}}}}}'+'$' for lab,kind in coefficient_names]
    plot_error_comparison(data, labels, output / 'three_qubit_coefficient_bars.png', font,
                          figsize=(4.8,4.7))
    write_error_table(data, [f'{kind}_{lab}' for lab,kind in coefficient_names],
                      output / 'three_qubit_error_comparison.csv')


def plot_three_qubit(baseline, output, font):
    """Compatibility entry point that explicitly creates Figures 3 and 4."""
    plot_frequency(baseline, output, font)
    plot_coefficients(baseline, output, font)
