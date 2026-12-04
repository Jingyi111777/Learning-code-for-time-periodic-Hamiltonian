"""Generate the current paper figures from archived results or fresh simulations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, rc_context
import numpy as np
from PIL import __version__ as pillow_version
import scipy

from plotting.single_qubit import plot_single_qubit
from plotting.three_qubit import plot_combined_three_qubit, plot_coefficients

ROOT=Path(__file__).resolve().parent
FIGURES={2:'single_qubit_coefficient_bars.png',3:'three_qubit_learning_combined.png',
         4:'three_qubit_coefficient_bars.png',5:'three_qubit_attenuation_curves.png'}


def choose_font():
    try:
        font_manager.findfont('Liberation Serif',fallback_to_default=False)
        return 'Liberation Serif'
    except ValueError:
        print('Using DejaVu Serif; install Liberation Serif to match the paper typography.')
        return 'DejaVu Serif'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reproduce(output, *, rerun=False, include_attenuation=True, figures=None):
    selected=sorted(set(figures if figures is not None else
                        (2,3,5) if include_attenuation else (2,3)))
    if not selected or any(number not in FIGURES for number in selected):
        raise ValueError('Select one or more of Figures 2, 3, 4 and 5.')
    output=Path(output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    paths={}
    jobs=[]
    if 2 in selected:
        jobs.append(('single',ROOT/'1-qubit/results.json','single_qubit.json',
                     ('--shots','1000000000')))
    if 3 in selected or 4 in selected:
        jobs.append(('three',ROOT/'3-qubits/results_detuned.json','three_qubit.json',
                     ('--frequency-case','detuned','--shots','1000000000')))
    for key,archived,name,options in jobs:
        target=archived
        if rerun:
            target=output/'simulation_results'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            subprocess.run([sys.executable,'run_all.py',*options,'--output',str(target)],
                           cwd=archived.parent,env=env,check=True)
        paths[key]=target
    records={key:json.loads(path.read_text(encoding='utf-8')) for key,path in paths.items()}
    font=choose_font()
    figure_inputs={}
    with rc_context():
        if 2 in selected:
            plot_single_qubit(records['single'],output/FIGURES[2],font)
            figure_inputs[2]=[paths['single']]
        if 3 in selected:
            plot_combined_three_qubit(records['three'],output,font)
            figure_inputs[3]=[paths['three']]
        if 4 in selected:
            plot_coefficients(records['three'],output,font)
            figure_inputs[4]=[paths['three']]
    if 5 in selected:
        folder=ROOT/'3-qubits/lambda_three_results_detuned'
        if rerun:
            folder=output/'simulation_results/attenuation'
            subprocess.run([sys.executable,'lambda_three_values_standalone.py','--output',str(folder)],
                           cwd=ROOT/'3-qubits',env=env,check=True)
        report=json.loads((folder/'details.json').read_text(encoding='utf-8'))
        renderer=runpy.run_path(str(ROOT/'3-qubits/lambda_three_values_standalone.py'))
        renderer['make_paper_curves'](report['summary'],output)
        figure_inputs[5]=[folder/name for name in ('details.json','summary.csv','trials.csv')]

    def relative_path(path):
        if path.is_relative_to(output):return str(path.relative_to(output))
        if path.is_relative_to(ROOT):return str(path.relative_to(ROOT))
        return str(path)

    manifest=dict(
        code_version=(ROOT/'VERSION').read_text(encoding='utf-8').strip(),
        input_mode='rerun' if rerun else 'archived',
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                         matplotlib=matplotlib.__version__,pillow=pillow_version,font=font),
        figures={},
    )
    for number in selected:
        path=output/FIGURES[number]
        if not path.is_file() or path.stat().st_size==0:
            raise RuntimeError(f'Figure {number} was not generated: {path}')
        record=dict(number=number,sha256=sha256(path),
                    inputs=[dict(path=relative_path(item),sha256=sha256(item))
                            for item in figure_inputs[number]])
        if number==3:
            record.update(panels=dict(a='absolute frequency errors and bounds',
                                      b='refined relative coefficient errors and bounds',
                                      c='initial and refined relative coefficient errors'),
                          frequency_table='three_qubit_frequency_table.csv')
        if number==5:
            record.update(error_bars='sample standard deviation (ddof=1); conditional on shared preliminary estimates',
                          panels=dict(a='relative frequency, B and C errors and frequency error bound',
                                      b='total frequency-search ESU evolution time'))
        manifest['figures'][FIGURES[number]]=record
        print(f'Figure {number}: {path}')
    (output/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    return manifest


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'figures')
    parser.add_argument('--rerun',action='store_true',help='Rerun the simulations required for the selected figures.')
    parser.add_argument('--figures',type=int,nargs='+',choices=(2,3,4,5),
                        help='Select 2 (single qubit), 3 (combined), 4 (separate coefficient plot), or 5 (attenuation). Default: 2 3 5.')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--include-attenuation',action='store_true',help='Compatibility option; Figure 5 is included by default.')
    group.add_argument('--skip-attenuation',action='store_true',help='Generate only Figures 2 and 3 unless --figures is given.')
    args=parser.parse_args()
    selected=args.figures
    if selected is not None and args.include_attenuation:selected=[*selected,5]
    reproduce(args.output_dir,rerun=args.rerun,include_attenuation=not args.skip_attenuation,figures=selected)
