"""Figure 2: relative errors and theoretical relative error bounds."""
import numpy as np
from .coefficient_errors import relative_error_data, plot_error_comparison, write_error_table


def coefficient_data(result):
    model = result["model"]
    truth = np.array([model[key] for key in ("A", "B", "C")])
    coarse = np.array([result["X"]["A_hat"], result["BC"]["B_hat"], result["BC"]["C_hat"]])
    final = np.array([coarse[0], result["refinement"]["B"]["estimate"],
                      result["refinement"]["C"]["estimate"]])
    return truth, coarse, final



def coefficient_error_data(result):
    truth, initial, final = coefficient_data(result)
    bounds = [result['X']['error_bound'], result['refinement']['B']['error_bound'],
              result['refinement']['C']['error_bound']]
    return relative_error_data(truth, initial, final, bounds)


def plot_single_qubit(result, output, font):
    data = coefficient_error_data(result)
    plot_error_comparison(data, ['$A$', '$B$', '$C$'], output, font, significant_digits=4,
                          bar_width=.18)
    write_error_table(data, ['A','B','C'], output.with_name('single_qubit_error_comparison.csv'))
