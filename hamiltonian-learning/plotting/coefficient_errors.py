"""Comparable actual errors and reported bounds for numerical benchmarks."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, FuncFormatter
import numpy as np


BLUE = ('#2587a7', '#19647e')
GOLD = ('#efb34c', '#98641c')
GRAY = ('#aeb6bd', '#65717c')


def relative_error_data(truth, initial, final, absolute_bounds):
    """Use the same true-value denominator for actual errors and bounds."""
    truth, initial, final, bounds = [np.asarray(x, dtype=float) for x in
                                      (truth, initial, final, absolute_bounds)]
    if (not (truth.shape == initial.shape == final.shape == bounds.shape)
            or not all(np.isfinite(x).all() for x in (truth, initial, final, bounds))
            or np.any(truth == 0) or np.any(bounds < 0)):
        raise ValueError('Relative comparisons require finite nonzero true coefficients and nonnegative bounds.')
    denominator = np.abs(truth)
    return dict(truth=truth, initial=initial, final=final,
                initial_relative_error=100*np.abs(initial-truth)/denominator,
                final_relative_error=100*np.abs(final-truth)/denominator,
                theoretical_relative_bound=100*bounds/denominator,
                absolute_bound=bounds)


def write_error_table(data, names, path):
    fields = ['coefficient', 'truth', 'initial', 'final', 'initial_relative_error',
              'final_relative_error', 'theoretical_relative_bound', 'absolute_bound']
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, name in enumerate(names):
            writer.writerow(dict(coefficient=name, **{k:float(data[k][index]) for k in fields[1:]}))


def plot_error_comparison(data, labels, output, font, *, significant_digits=None,
                          figsize=(3.40, 3.36), bar_width=.22):
    """Two panels: refined error/bound and initial/refined actual errors."""
    with plt.rc_context({
        'font.family':font, 'font.size':8, 'mathtext.fontset':'stix',
        'axes.linewidth':.95, 'axes.edgecolor':'black', 'axes.unicode_minus':True,
        'savefig.facecolor':'white', 'pdf.fonttype':42, 'ps.fonttype':42,
    }):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize)
        fig.subplots_adjust(left=.183, right=.977, top=.91, bottom=.091, hspace=.59)
        x = np.arange(len(labels), dtype=float)
        values = (data['initial_relative_error'], data['final_relative_error'],
                  data['theoretical_relative_bound'])
        positive = np.concatenate([v[v>0] for v in values])
        floor = positive.min()/2.4 if positive.size else 1e-6
        headroom = 4.5 if significant_digits else 2.3
        peak = positive.max()*headroom if positive.size else 1.
        for ax, letter, series, legend_labels, styles in (
            (axes[0], 'a', (values[1],values[2]), ('Refined error','Theory bound'), (BLUE,GOLD)),
            (axes[1], 'b', (values[0],values[1]), ('Initial','Refined'), (GRAY,BLUE)),
        ):
            offset = .215 if significant_digits else .15
            tied_values = series[0] == series[1]
            for dx, y, colors, label in zip((-offset, offset), series, styles, legend_labels):
                displayed = np.maximum(y, floor)
                patches = ax.bar(x+dx, displayed-floor, width=bar_width, bottom=floor,
                                 color=colors[0], edgecolor=colors[1], linewidth=.55, label=label)
                if significant_digits:
                    labels_at_bars = [f'{value:#.{significant_digits}g}' if value else ''
                                      for value in y]
                    annotations = ax.bar_label(patches, labels=labels_at_bars, padding=3,
                                               fontsize=7.15, color=colors[1])
                    for same_value, annotation in zip(tied_values, annotations):
                        if same_value:
                            annotation.set_position((np.copysign(3, dx), 3))
                # Exact zero cannot be placed on a log axis: mark and label it explicitly.
                for location, value in zip(x+dx, y):
                    if value == 0:
                        ax.plot(location,floor,marker='v',ms=4,color=colors[1],clip_on=False)
                        ax.annotate('0',(location,floor),xytext=(0,4),textcoords='offset points',
                                    ha='center',fontsize=8,color=colors[1])
            ax.set_yscale('log')
            ax.set_ylim(floor, peak)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis='x',length=2.5,pad=4)
            ax.tick_params(axis='y',length=2.5,pad=3)
            ax.tick_params(axis='y',which='minor',length=0)
            ax.set_axisbelow(True)
            ax.grid(axis='y',which='major',color='#d7dce0',linewidth=.55)
            ax.set_ylabel('Relative error (%)',labelpad=5)
            ax.text(0,1.045,f'({letter})',transform=ax.transAxes,
                    fontsize=9,weight='bold',ha='left',va='bottom')
            ax.legend(loc='lower center',bbox_to_anchor=(.56,1.033),ncol=2,
                      frameon=False,fontsize=7.65,handlelength=1.35,columnspacing=1.4)
            ax.set_xlim(-.62,len(labels)-.38)
        for ax in axes:
            ax.set_xticks(x,labels)
            ax.tick_params(axis='x',labelbottom=True,labelsize=8.3)
        for extension in ('png','pdf','svg'):
            fig.savefig(Path(output).with_suffix('.'+extension),dpi=600)
        plt.close(fig)
