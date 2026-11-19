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


def plot_error_comparison(data, labels, output, font, *, numeric_labels=False, figsize=(4.8, 4.7), bar_width=.29):
    """Two panels: refined error/bound and initial/refined actual errors."""
    with plt.rc_context({
        'font.family':font, 'font.size':9.4, 'mathtext.fontset':'stix',
        'axes.linewidth':.7, 'axes.unicode_minus':True,
        'savefig.facecolor':'white', 'pdf.fonttype':42, 'ps.fonttype':42,
    }):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=figsize)
        fig.subplots_adjust(left=.17, right=.985, top=.89, bottom=.115, hspace=.57)
        x = np.arange(len(labels), dtype=float)
        values = (data['initial_relative_error'], data['final_relative_error'],
                  data['theoretical_relative_bound'])
        positive = np.concatenate([v[v>0] for v in values])
        floor = positive.min()/2.4 if positive.size else 1e-6
        peak = positive.max()*2.6 if positive.size else 1.
        for ax, letter, series, legend_labels, styles in (
            (axes[0], 'a', (values[1],values[2]), ('Refined error','Theory bound'), (BLUE,GOLD)),
            (axes[1], 'b', (values[0],values[1]), ('Initial','Refined'), (GRAY,BLUE)),
        ):
            for offset, y, colors, label in zip((-.18,.18), series, styles, legend_labels):
                displayed = np.maximum(y, floor)
                patches = ax.bar(x+offset, displayed-floor, width=bar_width, bottom=floor,
                                 color=colors[0], edgecolor=colors[1], linewidth=.55, label=label)
                if numeric_labels:
                    ax.bar_label(patches, labels=[f'{value:.3g}' if value else '' for value in y],
                                 padding=3, fontsize=8.1, color=colors[1])
                # Exact zero cannot be placed on a log axis: mark and label it explicitly.
                for location, value in zip(x+offset, y):
                    if value == 0:
                        ax.plot(location,floor,marker='v',ms=4,color=colors[1],clip_on=False)
                        ax.annotate('0',(location,floor),xytext=(0,4),textcoords='offset points',
                                    ha='center',fontsize=8,color=colors[1])
            ax.set_yscale('log')
            ax.set_ylim(floor, peak)
            ax.yaxis.set_major_locator(LogLocator(base=10))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p: f'{v:g}'))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.spines[['top','right']].set_visible(False)
            ax.tick_params(axis='x',length=0,pad=6)
            ax.tick_params(axis='y',which='minor',length=0)
            ax.set_axisbelow(True)
            ax.grid(axis='y',which='major',color='#d7dce0',linewidth=.55)
            ax.set_ylabel('Relative error (%)',labelpad=7)
            ax.text(0,1.045,f'({letter})',transform=ax.transAxes,
                    fontsize=10.6,weight='bold',ha='left',va='bottom')
            ax.legend(loc='lower center',bbox_to_anchor=(.57,1.025),ncol=2,
                      frameon=False,fontsize=9,handlelength=1.5,columnspacing=1.5)
            ax.set_xlim(-.62,len(labels)-.38)
        for ax in axes:
            ax.set_xticks(x,labels)
            ax.tick_params(axis='x',labelbottom=True,labelsize=9.3)
        for extension in ('png','pdf','svg'):
            fig.savefig(Path(output).with_suffix('.'+extension),dpi=600)
        plt.close(fig)
