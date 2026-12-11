"""Run synthetic feature-refreshing experiments from a single directory.

Python 3.10+. Dependencies: numpy, scipy>=1.9, matplotlib>=3.6.
Run "python run.py --help" for the experiments and "python run.py NAME --help"
for the experiment's input, output and optional arguments.
"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

# Each tuple contains an importable Python module, its optional subcommand and
# the result it reproduces. Native entry points can also be called with python -m.
EXPERIMENTS = {
    "policy-table": ("policy_comparison.benchmark", ("table",),
                     "Compare scheduling policies at the representative operating point."),
    "policy-sweeps": ("policy_comparison.benchmark", ("sweeps",),
                      "Compare policies as sensitivity, variability and channel reliability vary."),
    "perturb-linear": ("controlled_score_perturbations.linear", (),
                       "Measure reward error and action agreement under controlled score perturbations."),
    "perturb-nonlinear": ("controlled_score_perturbations.nonlinear", (),
                          "Perturb analytic nonlinear scores and evaluate the trajectory benchmark."),
    "random-walk": ("linear_random_walk.validate", (),
                    "Compare the empirical prediction discrepancy with the analytic residual risk."),
    "budget-control": ("budget_control.sweep", (),
                       "Measure discrepancy, cost and virtual queue across V and budget levels."),
    "learned-scores": ("learned_score_validation.run", ("heterogeneity",),
                       "Evaluate learned score errors and the priced trajectory benchmark."),
    "bound-terms": ("learned_score_validation.run", ("v-sweep",),
                    "Compare the two reward-gap bound terms across V for the learned scheduler."),
    "estimate-rho": ("growth_estimation.compare", (),
                     "Compare known and training-estimated AR(1) growth coefficients."),
}


def main():
    commands = "\n".join(f"  {name:18} {description}"
                         for name, (_, _, description) in EXPERIMENTS.items())
    parser = argparse.ArgumentParser(
        description="Synthetic feature-refreshing experiments",
        epilog=(commands + "\n\nExamples:\n  python run.py policy-table\n"
                "  python run.py policy-sweeps --save-csv\n"
                "  python run.py learned-scores --smoke\n"
                "PDFs and experiment data are written under outputs/ by default.\n"
                "For the paper figures, install Times New Roman (math uses bundled STIX fonts).\n"
                "Use NAME --help for options. Install dependencies with:\n"
                '  python -m pip install numpy "scipy>=1.9" "matplotlib>=3.6"'),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("experiment", choices=EXPERIMENTS, metavar="NAME")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Options passed to the experiment.")
    if len(sys.argv) == 1:
        parser.print_help()
        return 0
    args = parser.parse_args()
    module, subcommand, _ = EXPERIMENTS[args.experiment]
    return subprocess.call([sys.executable, "-m", module, *subcommand, *args.options], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
