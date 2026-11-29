import re
import os
from contextlib import redirect_stdout
from pathlib import Path
import matplotlib.pyplot as plt
from PyFoam.Execution.BasicRunner import BasicRunner
from PyFoam.Applications.PlotWatcher import PlotWatcher

_RESIDUAL_RE = re.compile(
    r"Solving for (\w+),\s*Initial residual\s*=\s*([0-9.eE+-]+)"
)

def parse_residuals(log_path: Path) -> dict[str, list[float]]:
    """Extracts initial residual histories per field from an OpenFOAM solver log."""
    residuals: dict[str, list[float]] = {}
    for line in log_path.read_text(errors="ignore").splitlines():
        match = _RESIDUAL_RE.search(line)
        if match:
            field, val = match.group(1), float(match.group(2))
            residuals.setdefault(field, []).append(val)
    return residuals

def plot_residuals(log_path: Path, output_path: Path, aoa_label: str) -> Path | None:
    """Plots semi-log initial residual curves from an OpenFOAM log using Matplotlib."""
    residuals = parse_residuals(log_path)
    if not residuals:
        return None

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    for field, values in residuals.items():
        iterations = range(1, len(values) + 1)
        ax.semilogy(iterations, values, linewidth=1.6, label=field)

    ax.set_title(f"Residual Convergence — AoA = {aoa_label} deg", pad=10)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Initial Residual [-]")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=9)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    
    return output_path

def run_study(study_folder: str | Path) -> dict[str, bool]:
    """Executes simpleFoam and exports headless convergence plots for each AoA case."""
    study_path = Path(study_folder)
    results: dict[str, bool] = {}

    for item in sorted(study_path.iterdir()):
        if not item.is_dir() or not (item / "system" / "controlDict").exists():
            continue

        print(f"Running simpleFoam for AoA = {item.name} deg...")
        log_base = f"simpleFoam_{item.name}"

        runner = BasicRunner(
            argv=["simpleFoam", "-case", str(item)],
            silent=True,
            logname=log_base,
        )
        runner.start()
        success = runner.runOK()
        results[item.name] = success

        # PyFoam writes logs to the current working directory prefixed with 'PyFoamRunner.'
        root_log = Path(f"{log_base}.logfile")
        case_log = item / root_log.name
        if root_log.is_file():
            root_log.replace(case_log)

        if case_log.is_file():
            plot_residuals(
                log_path=case_log,
                output_path=item / f"residuals_{item.name}.png",
                aoa_label=item.name,
            )

        status = "CONVERGED" if success else "FAILED"
        print(f"[{status}] AoA = {item.name} deg")

    return results