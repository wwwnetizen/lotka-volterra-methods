# A Comparative Numerical Study of Euler, Taylor and Runge–Kutta Methods for Malthusian, Logistic and Lotka–Volterra Population Models

**Author:** Bolortsetseg Tserendorj (Ulaanbaatar, Mongolia)
**Date:** 23 December 2026
**Type:** Technical report

## Contents

| File | Description |
| --- | --- |
| `lotka_volterra_two_column.pdf` | The report (5 pages) |
| `lotka_volterra_note.py` | Python script that reproduces every figure and table in the report |
| `lotka_volterra_two_column.tex`, `figs/` | LaTeX source of the report and its figures |
| `requirements.txt` | Python packages needed |

## Summary

Forward Euler, second-order Taylor and classical fourth-order Runge–Kutta (RK4)
methods are compared on Malthusian, logistic and Lotka–Volterra models.
Observed convergence orders are 1, 2 and 4, as theory predicts. For the
Lotka–Volterra system, RK4 with step h = 0.05 keeps the first integral
V(x, y) constant to within 5 × 10⁻⁷ over nine periods, while forward Euler
produces an outward-spiralling orbit.

## Reproducing the results

```bash
pip install -r requirements.txt
python3 lotka_volterra_note.py
```

The script prints Tables 2 and 3 and the numbers quoted in the text, and writes the figures to
`figs/` (PNG and PDF). It runs in a few seconds. Tested with Python 3,
NumPy 2.5, SciPy 1.18 and Matplotlib 3.11.

To rebuild the PDF: `pdflatex lotka_volterra_two_column.tex` (run twice; needs REVTeX 4-2).

## Licence

The report text and figures are released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the code under the
MIT licence (see `LICENSE`).

## Acknowledgements

The author thanks Prof. Khenmedekh Lochin for suggesting the topic and for guidance.
