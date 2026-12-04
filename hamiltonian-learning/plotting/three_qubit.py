"""Figures 3 and 4, using the archived three-qubit estimates."""
import csv

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from .coefficient_errors import (BLUE, GOLD, GRAY, relative_error_data, plot_error_comparison,
                                 write_error_table)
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


def _plot_absolute_frequency_errors(ax, baseline):
    names = [term['label'] for term in baseline['model']['terms']]
    x = np.arange(len(names))
    _, _, absolute_errors, bounds = frequency_data(baseline)
    scaled_errors = 1e3 * absolute_errors
    scaled_bounds = 1e3 * bounds
    error_bars = ax.bar(x-.145, scaled_errors, .21, color=BLUE[0],
                        edgecolor=BLUE[1], linewidth=.55, label='Absolute error')
    bound_bars = ax.bar(x+.145, scaled_bounds, .21, color=GOLD[0],
                        edgecolor=GOLD[1], linewidth=.55, label='Error bound')
    extent = max(30, 10*np.ceil(max(scaled_errors.max(), scaled_bounds.max())/10))
    ax.set_ylim(0, extent)
    ax.set_xlim(-.55, len(names)-.45)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.set_xticks(x, names)
    ax.set_ylabel(r'Frequency error ($\times 10^{-3}$)', labelpad=5)
    return error_bars, bound_bars


def plot_frequency(baseline, output, font):
    names = [term['label'] for term in baseline['model']['terms']]
    x = np.arange(len(names))
    truth, estimates, _, _ = frequency_data(baseline)
    dash = (0, (3, 2))
    ink = '#25282a'

    with plt.rc_context({
        'font.family': font, 'font.size': 8, 'mathtext.fontset': 'stix',
        'axes.linewidth': .95, 'axes.edgecolor': 'black', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }):
        fig, (freq_ax, err_ax) = plt.subplots(2, 1, sharex=True, figsize=(3.40, 3.36))
        fig.subplots_adjust(left=.183, right=.977, bottom=.12, top=.91, hspace=.55)
        for ax, letter in zip((freq_ax, err_ax), 'ab'):
            ax.tick_params(axis='y', length=2.5, pad=3)
            ax.tick_params(axis='x', length=2.5, pad=4)
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#d7dce0', linewidth=.55)
            ax.text(0, 1.045, f'({letter})', transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=9, weight='bold')

        freq_ax.hlines(truth, x-.24, x+.24, colors=ink, linestyles=dash, lw=1.05)
        freq_ax.plot(x, estimates, 'o', color=BLUE[0], markeredgecolor=BLUE[1],
                     markeredgewidth=.45, markersize=4.4, zorder=4)
        for center, estimated, reference in zip(x, estimates, truth):
            freq_ax.annotate(f'{estimated:#.4g}', (center, max(estimated, reference)),
                             xytext=(0, 5), textcoords='offset points',
                             ha='center', va='bottom', color=BLUE[1], fontsize=7.7)
        lower = np.floor(min(truth.min(), estimates.min()) * 10) / 10
        upper = np.ceil(max(truth.max(), estimates.max()) * 10) / 10 + .07
        freq_ax.set_ylim(lower, upper)
        freq_ax.set_yticks(np.arange(lower, upper, .1))
        freq_ax.set_ylabel('Frequency', labelpad=5)

        freq_keys = [Line2D([], [], marker='o', linestyle='none', markersize=4.4,
                            markeredgewidth=.45, markerfacecolor=BLUE[0],
                            markeredgecolor=BLUE[1], label='Estimate'),
                     Line2D([], [], color=ink, linestyle=dash, lw=1.05, label='True value')]
        error_keys = _plot_absolute_frequency_errors(err_ax, baseline)
        err_ax.set_xlabel('Pauli term', labelpad=3)
        for ax, handles in ((freq_ax, freq_keys), (err_ax, error_keys)):
            ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.56, 1.033),
                      ncol=2, frameon=False, fontsize=7.65, handlelength=1.4, columnspacing=1.3)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'three_qubit_frequency_bars.{extension}', dpi=600)
        plt.close(fig)


def plot_coefficients(baseline, output, font):
    if baseline['model']['ramsey_shots_per_quadrature'] != 10**9:
        raise ValueError('Paper coefficient figures use one finite 10^9-shot run.')
    coefficient_names, data = coefficient_error_data(baseline)
    labels = ['$'+rf'{kind}_{{\mathrm{{{lab}}}}}'+'$' for lab,kind in coefficient_names]
    plot_error_comparison(data, labels, output / 'three_qubit_coefficient_bars.png', font)
    write_error_table(data, [f'{kind}_{lab}' for lab,kind in coefficient_names],
                      output / 'three_qubit_error_comparison.csv')


def plot_combined_three_qubit(baseline, output, font):
    """Plot absolute frequency errors and the two coefficient comparisons."""
    if baseline['model']['ramsey_shots_per_quadrature'] != 10**9:
        raise ValueError('Paper coefficient figures use one finite 10^9-shot run.')
    names, data = coefficient_error_data(baseline)
    labels = [rf'${kind}_{{\mathrm{{{term}}}}}$' for term, kind in names]
    refined = data['final_relative_error']
    initial = data['initial_relative_error']
    theoretical = data['theoretical_relative_bound']
    positive = np.concatenate((refined, initial, theoretical))
    positive = positive[positive > 0]
    floor = positive.min() / 1.7 if positive.size else 1e-6
    limit = positive.max() * 5.2 if positive.size else 1

    with plt.rc_context({
        'font.family': font, 'font.size': 8, 'mathtext.fontset': 'stix',
        'axes.linewidth': .95, 'axes.edgecolor': 'black', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    }):
        fig, (frequency_ax, bound_ax, comparison_ax) = plt.subplots(
            3, 1, figsize=(3.40, 6.20), gridspec_kw={'height_ratios': (.73, 1, 1)},
        )
        fig.subplots_adjust(left=.19, right=.97, bottom=.065, top=.94, hspace=.53)
        for ax, letter in zip((frequency_ax, bound_ax, comparison_ax), 'abc'):
            ax.set_axisbelow(True)
            ax.tick_params(axis='both', length=2.5, pad=3)
            ax.text(0, 1.035, f'({letter})', transform=ax.transAxes,
                    ha='left', va='bottom', fontsize=9, weight='bold')

        terms = [term['label'] for term in baseline['model']['terms']]
        truth, estimates, _, _ = frequency_data(baseline)
        frequency_ax.grid(axis='y', color='#d7dce0', linewidth=.55)
        _plot_absolute_frequency_errors(frequency_ax, baseline)
        frequency_ax.set_ylabel('Frequency error\n'+r'($\times 10^{-3}$)', labelpad=5)
        frequency_ax.legend(loc='lower center', bbox_to_anchor=(.56, 1.016), ncol=2,
                            frameon=False, fontsize=7.65, columnspacing=1.25)

        x = np.arange(len(labels))
        for ax, pair in (
            (bound_ax, ((refined, BLUE, 'Refined error'), (theoretical, GOLD, 'Theory bound'))),
            (comparison_ax, ((initial, GRAY, 'Initial'), (refined, BLUE, 'Refined'))),
        ):
            ax.set_yscale('log')
            ax.set_ylim(floor, limit)
            ax.set_xlim(-.50, len(labels)-.50)
            ax.set_xticks(x, labels)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis='y', which='minor', length=0)
            ax.grid(axis='y', color='#d7dce0', linewidth=.55)
            for separator in np.arange(1.5, len(labels)-1, 2):
                ax.axvline(separator, color='#e1e4e6', linewidth=.55, zorder=1)
            for offset, (values, (face, edge), label) in zip((-.205, .205), pair):
                displayed = np.maximum(values, floor)
                ax.bar(x+offset, displayed-floor, bottom=floor, width=.30,
                       color=face, edgecolor=edge, linewidth=.55, label=label)
            ax.legend(loc='lower center', bbox_to_anchor=(.56, 1.016), ncol=2,
                      frameon=False, fontsize=7.65, columnspacing=1.25)
            ax.set_ylabel('Relative error (%)', labelpad=5)
        for extension in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'three_qubit_learning_combined.{extension}', dpi=600)
        plt.close(fig)
    with (output/'three_qubit_frequency_table.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('Pauli term', 'True frequency', 'Estimated frequency'))
        writer.writerows((term, f'{true:#.4g}', f'{estimate:#.4g}')
                         for term, true, estimate in zip(terms, truth, estimates))
    write_error_table(data, [f'{kind}_{term}' for term, kind in names],
                      output/'three_qubit_error_comparison.csv')


def plot_three_qubit(baseline, output, font):
    """Compatibility entry point that explicitly creates Figures 3 and 4."""
    plot_frequency(baseline, output, font)
    plot_coefficients(baseline, output, font)
