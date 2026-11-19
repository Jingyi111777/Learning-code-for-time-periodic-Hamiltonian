"""Independent entry point for Figure 3; creates PNG, PDF and SVG."""
import argparse
import json
from pathlib import Path
from matplotlib import rc_context

from reproduce_figures import ROOT, choose_font
from plotting.three_qubit import plot_frequency


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=ROOT/'3-qubits/results_detuned.json')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'figures')
    args=parser.parse_args()
    output=args.output_dir.resolve()
    output.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.input.read_text(encoding='utf-8'))
    with rc_context():plot_frequency(data,output,choose_font())
    for extension in ('png','pdf','svg'):
        path=output/f'three_qubit_frequency_bars.{extension}'
        if not path.is_file():raise RuntimeError(f'Figure 3 output missing: {path}')
        print(f'Figure 3 ({extension}): {path}')


if __name__=='__main__':
    main()
