"""Check the paper's plotted values against the packaged numerical records."""
import csv
import json
from pathlib import Path
import unittest
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from plotting.single_qubit import coefficient_data, coefficient_error_data as single_error_data
from plotting.three_qubit import frequency_data, relative_errors, coefficient_error_data as three_error_data
from plotting.coefficient_errors import relative_error_data


ROOT = Path(__file__).resolve().parent
THREE = ROOT / '3-qubits'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


class PaperData(unittest.TestCase):
    def test_single_qubit_uses_unrounded_estimates(self):
        data = read_json(ROOT / '1-qubit' / 'results.json')
        truth, initial, final = coefficient_data(data)
        np.testing.assert_allclose(truth, [.8, .3, .1])
        self.assertEqual(data['run_metadata']['ramsey_shots_per_quadrature'], 10**9)
        self.assertEqual(final[0], initial[0])
        self.assertNotEqual(final[0], truth[0])
        self.assertLessEqual(abs(final[0]-truth[0]), data['X']['error_bound'])
        np.testing.assert_allclose(100 * (initial[1:] - truth[1:]) / truth[1:],
                                   [.12858039626508, -.52318839219298], rtol=.01)
        np.testing.assert_allclose(100 * (final[1:] - truth[1:]) / truth[1:],
                                   [.00541503, .35297185], rtol=.01)

    def test_all_paper_parameter_runs_have_finite_measurement_metadata(self):
        for name in ('results.json', 'results_detuned.json', 'results_detuned_1e9.json',
                     'results_detuned_1e10.json', 'results_detuned_hierarchical.json'):
            data = read_json(THREE / name)
            shots = data['model']['ramsey_shots_per_quadrature']
            self.assertIsInstance(shots, int)
            self.assertGreater(shots, 0)
            for coefficient in data['coefficients'].values():
                for measurement in coefficient['short_measurements']:
                    np.testing.assert_allclose([measurement['R'], measurement['S']],
                                               2*(np.array(measurement['counts_plus'])/shots)-1,
                                               rtol=0, atol=0)
        for folder in ('lambda_three_results', 'lambda_three_results_detuned'):
            scan = read_json(THREE / folder / 'details.json')
            self.assertEqual(scan['shots'], 10**9)
        benchmark = read_json(THREE / 'hierarchy_benchmark.json')
        self.assertEqual(benchmark['ramsey_shots_per_quadrature'], 10**9)

    def test_relative_bounds_use_the_same_true_magnitude_as_actual_errors(self):
        single = read_json(ROOT / '1-qubit' / 'results.json')
        data = single_error_data(single)
        expected_bounds = [single['X']['error_bound'], single['refinement']['B']['error_bound'],
                           single['refinement']['C']['error_bound']]
        np.testing.assert_allclose(data['theoretical_relative_bound'],
                                   100*np.array(expected_bounds)/np.abs(data['truth']))
        three = read_json(THREE / 'results_detuned.json')
        names, data_three = three_error_data(three)
        expected = [100*three['refinement'][label][kind]['error_bound']/abs(three['model']['terms'][i//2][kind])
                    for i,(label,kind) in enumerate(names)]
        np.testing.assert_allclose(data_three['theoretical_relative_bound'], expected)
        for record in (data, data_three):
            self.assertTrue(np.all(record['final_relative_error'] <= record['theoretical_relative_bound']+1e-12))
        signed = relative_error_data([-2., .5], [-1.8, .6], [-2.02, .49], [.04, .02])
        np.testing.assert_allclose(signed['final_relative_error'], [1., 2.])
        np.testing.assert_allclose(signed['theoretical_relative_bound'], [2., 4.])
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            relative_error_data([0.], [.1], [.01], [.02])

    def test_three_qubit_frequency_errors_and_bounds(self):
        data = read_json(THREE / 'results_detuned.json')
        truth, estimate, errors, bounds = frequency_data(data)
        records = [data['frequency'][term['label']] for term in data['model']['terms']]
        np.testing.assert_array_equal(errors, np.abs(estimate - truth))
        np.testing.assert_allclose(errors, [record['absolute_error'] for record in records])
        np.testing.assert_allclose(
            bounds,
            [record['design']['r_out'] / record['design']['T_total'] for record in records],
        )

    def test_three_qubit_relative_coefficient_errors(self):
        for name in ('results_detuned.json', 'results_detuned_1e9.json', 'results_detuned_1e10.json'):
            data = read_json(THREE / name)
            for coefficient in ('B', 'C'):
                for phase in ('before', 'after'):
                    expected = [
                        100 * data['refinement'][term['label']]['diagnostics'][f'{coefficient}_error_{phase}']
                        / abs(term[coefficient])
                        for term in data['model']['terms']
                    ]
                    np.testing.assert_allclose(relative_errors(coefficient, data, phase), expected)

    def test_relative_frequency_and_total_time_statistics_match_raw_trials(self):
        folder=THREE/'lambda_three_results_detuned'
        report=read_json(folder/'details.json')
        with (folder/'trials.csv').open(encoding='utf-8-sig',newline='') as stream:
            trials=list(csv.DictReader(stream))
        for summary in report['summary']:
            rows=[row for row in trials if float(row['lambda'])==summary['lambda']
                  and row['success']=='True' and row['status']=='ok']
            relative=np.array([100*abs(float(row['omega_hat'])-float(row['omega_true']))
                               /abs(float(row['omega_true'])) for row in rows])
            bounds=np.array([100*float(row['omega_bound'])/abs(float(row['omega_true'])) for row in rows])
            total=np.array([float(row['T_ESU'])*float(row['ESU_queries']) for row in rows])
            self.assertAlmostEqual(summary['omega_relative_error_mean'],relative.mean(),places=12)
            self.assertAlmostEqual(summary['omega_relative_error_std'],relative.std(ddof=1),places=12)
            self.assertAlmostEqual(summary['omega_relative_bound_mean'],bounds.mean(),places=12)
            np.testing.assert_allclose([float(row['omega_relative_error']) for row in rows],relative)
            np.testing.assert_allclose(summary['frequency_sensing_time_mean'],total.mean(),rtol=1e-13)
            np.testing.assert_allclose(summary['frequency_sensing_time_std'],total.std(ddof=1),rtol=1e-13)
            np.testing.assert_allclose(summary['frequency_sensing_time_std'],
                                       summary['T_ESU']*summary['ESU_queries_std'],rtol=1e-13)
            self.assertTrue(np.all(relative<=bounds))

    def test_default_plotting_creates_all_figures_and_independent_figure3(self):
        from reproduce_figures import reproduce, FIGURES
        with TemporaryDirectory() as directory:
            output=Path(directory)
            manifest=reproduce(output)
            selected = (2, 3, 5)
            self.assertEqual({row['number'] for row in manifest['figures'].values()}, set(selected))
            for number in selected:
                for suffix in ('.png','.pdf','.svg'):
                    target=(output/FIGURES[number]).with_suffix(suffix)
                    self.assertTrue(target.is_file(),str(target))
                    self.assertGreater(target.stat().st_size,0)
            separate=output/'figure3_only'
            result=subprocess.run([sys.executable,str(ROOT/'plot_figure3.py'),
                                   '--output-dir',str(separate)],check=True,capture_output=True,
                                  text=True,timeout=60)
            self.assertIn('Figure 3 (png)',result.stdout)
            self.assertEqual((output/FIGURES[3]).read_bytes(),(separate/FIGURES[3]).read_bytes())
            self.assertEqual((output/'three_qubit_frequency_table.csv').read_bytes(),
                             (separate/'three_qubit_frequency_table.csv').read_bytes())

    def test_combined_frequency_bars_start_at_zero(self):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure
        from reproduce_figures import choose_font
        from plotting.three_qubit import plot_combined_three_qubit

        data = read_json(THREE / 'results_detuned.json')
        _, _, errors, bounds = frequency_data(data)
        with TemporaryDirectory() as directory, patch.object(Figure, 'savefig'), patch.object(plt, 'close'):
            plot_combined_three_qubit(data, Path(directory), choose_font())
            fig = plt.gcf()
            frequency_ax = fig.axes[0]
            self.assertEqual(frequency_ax.get_ylim()[0], 0)
            error_bars, bound_bars = frequency_ax.containers
            np.testing.assert_allclose(error_bars.datavalues, 1e3*errors)
            np.testing.assert_allclose(bound_bars.datavalues, 1e3*bounds)
            self.assertTrue(all(bar.get_y() == 0 for bar in frequency_ax.patches))
            self.assertTrue(all(len(ax.texts) == 1 for ax in fig.axes))
        plt.close(fig)

    def test_attenuation_relative_errors_from_successful_trials(self):
        data = THREE / 'lambda_three_results_detuned'
        with (data / 'trials.csv').open(encoding='utf-8-sig', newline='') as stream:
            trials = list(csv.DictReader(stream))
        with (data / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            summaries = list(csv.DictReader(stream))
        self.assertEqual([float(row['lambda']) for row in summaries],
                         [.05,.075,.1,.15,.2,.3,.4,.6])
        for summary in summaries:
            matches = [row for row in trials if float(row['lambda']) == float(summary['lambda'])]
            successful = [row for row in matches if row['success'] == 'True']
            self.assertEqual(len(successful), int(summary['successful_trials']))
            self.assertEqual(len(matches) - len(successful), int(summary['failed_trials']))
            queries = [float(row['ESU_queries']) for row in successful]
            self.assertAlmostEqual(float(summary['ESU_queries_std']), float(np.std(queries, ddof=1)), places=12)
            self.assertEqual(len(matches), 10)
            for coefficient in ('B', 'C'):
                values = [
                    100 * abs(float(row[f'{coefficient}_hat_ref']) - float(row[f'{coefficient}_true']))
                    / abs(float(row[f'{coefficient}_true']))
                    for row in successful
                ]
                self.assertAlmostEqual(float(summary[f'{coefficient}_relative_error_mean']),
                                       float(np.mean(values)), places=13)
                self.assertAlmostEqual(float(summary[f'{coefficient}_relative_error_std']),
                                       float(np.std(values, ddof=1)), places=13)
