from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_cl_and_cd(
    study_folder: str | Path,
    alpha_mesh_deg: float = 0.0,
    avg_last_n: int = 50,
) -> tuple[list[float], list[float], list[float]]:
    """Extracts converged Cl and Cd values and applies the built-in mesh AoA correction."""
    study_path = Path(study_folder)
    records: list[tuple[float, float, float, float]] = []

    cols = [
        "Time", "Cd", "Cd(f)", "Cd(r)",
        "Cl", "Cl(f)", "Cl(r)",
        "CmPitch", "CmRoll", "CmYaw",
        "Cs", "Cs(f)", "Cs(r)",
    ]

    for item in study_path.iterdir():
        coefs_dat = item / "postProcessing" / "forceCoeffs1" / "0" / "coefficient.dat"
        if not item.is_dir() or not coefs_dat.is_file():
            continue

        df = pd.read_csv(coefs_dat, sep=r"\s+", names=cols, comment="#")

        aoa_inlet = float(item.name)
        aoa_eff = aoa_inlet + alpha_mesh_deg
        cd = float(df["Cd"].iloc[-avg_last_n:].mean())
        cl = float(df["Cl"].iloc[-avg_last_n:].mean())

        records.append((aoa_eff, aoa_inlet, cl, cd))

    # Sort numerically by effective Angle of Attack
    records.sort(key=lambda r: r[0])

    summary_df = pd.DataFrame(records, columns=["AoA_eff_deg", "AoA_inlet_deg", "Cl", "Cd"])
    summary_df["L_D"] = summary_df["Cl"] / summary_df["Cd"]
    summary_df.to_csv(study_path / "aerodynamic_polar_summary.csv", index=False)

    for _, row in summary_df.iterrows():
        print(
            f"AoA_eff: {row['AoA_eff_deg']:5.2f} deg (inlet: {row['AoA_inlet_deg']:4.1f} deg) "
            f"-> Cl = {row['Cl']:.4f}, Cd = {row['Cd']:.5f}, L/D = {row['L_D']:.1f}"
        )

    return (
        summary_df["AoA_eff_deg"].tolist(),
        summary_df["Cl"].tolist(),
        summary_df["Cd"].tolist(),
    )


def plot_graphs(
    study_folder: str | Path,
    aoa: list[float],
    cl: list[float],
    cd: list[float],
    exp_df: pd.DataFrame | None = None,
    re_number: float | None = None,
) -> Path:
    """Generates and saves high-DPI Lift Curve (Cl vs alpha) and Drag Polar (Cl vs Cd)."""
    study_path = Path(study_folder)
    aoa_arr = np.asarray(aoa, dtype=float)
    cl_arr = np.asarray(cl, dtype=float)
    cd_arr = np.asarray(cd, dtype=float)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Lift Curve (Cl vs Effective AoA)
    ax1.plot(
        aoa_arr, cl_arr,
        color="#1f77b4", marker="o", markersize=6,
        linewidth=2.2, label="OpenFOAM (simpleFoam)"
    )

    # Restrict thin airfoil theory to the linear regime (-10 deg to +10 deg)
    alpha_min_lin = max(float(aoa_arr.min()), -10.0)
    alpha_max_lin = min(float(aoa_arr.max()), 10.0)
    if alpha_max_lin > alpha_min_lin:
        alpha_lin = np.linspace(alpha_min_lin, alpha_max_lin, 50)
        cl_theory = 2.0 * np.pi * np.radians(alpha_lin)
        ax1.plot(
            alpha_lin, cl_theory,
            color="#7f7f7f", linestyle="--", linewidth=1.4,
            label=r"Thin Airfoil Theory ($2\pi\alpha$)"
        )

    ax1.axhline(0, color="black", linewidth=0.8, alpha=0.4)
    ax1.axvline(0, color="black", linewidth=0.8, alpha=0.4)
    ax1.set_title(r"Lift Curve ($C_l \times \alpha_{\mathrm{eff}}$)", pad=12)
    ax1.set_xlabel(r"Effective Angle of Attack, $\alpha_{\mathrm{eff}}$ [deg]")
    ax1.set_ylabel(r"Lift Coefficient, $C_l$ [-]")
    ax1.grid(True, linestyle=":", alpha=0.6)

    # Panel 2: Drag Polar (Cl vs Cd)
    ax2.plot(
        cd_arr, cl_arr,
        color="#d95f02", marker="s", markersize=6,
        linewidth=2.2, label="CFD Drag Polar"
    )

    # Focus X-axis on pre-stall/stall drag range so extreme post-stall Cd does not squish the polar
    cd_max = float(np.nanmax(cd_arr))
    x_upper = min(cd_max * 1.15, 0.095) if cd_max > 0.095 else cd_max * 1.15
    ax2.set_xlim(0.0, max(x_upper, 0.02))

    for a, d, l in zip(aoa_arr, cd_arr, cl_arr):
        if d <= x_upper:
            ax2.annotate(
                f"{a:.1f}°",
                xy=(d, l),
                xytext=(6, -3),
                textcoords="offset points",
                fontsize=8.5,
                color="#333333"
            )

    valid_mask = cd_arr > 0
    if np.any(valid_mask):
        ld_ratio = np.where(valid_mask, cl_arr / cd_arr, -np.inf)
        best_idx = int(np.argmax(ld_ratio))
        ax2.scatter(
            [cd_arr[best_idx]], [cl_arr[best_idx]],
            color="#2ca02c", s=95, zorder=5,
            label=f"Max $(L/D)$ = {ld_ratio[best_idx]:.1f} at {aoa_arr[best_idx]:.1f}°"
        )

    ax2.set_title(r"Aerodynamic Drag Polar ($C_l \times C_d$)", pad=12)
    ax2.set_xlabel(r"Drag Coefficient, $C_d$ [-]")
    ax2.set_ylabel(r"Lift Coefficient, $C_l$ [-]")
    ax2.grid(True, linestyle=":", alpha=0.6)

    re_label = f" (Re: {re_number:.2e})" if re_number is not None else ""
    fig.suptitle(
        f"Automated Aerodynamic Polar Analysis{re_label} — OpenFOAM & PyFoam",
        fontsize=14, fontweight="bold", y=1.02
    )

    # Add experimental data if available (supports both 'aoa_deg' and 'alpha' column names)
    if exp_df is not None and not exp_df.empty:
        aoa_col = "aoa_deg" if "aoa_deg" in exp_df.columns else "alpha"
        exp_sorted = exp_df.sort_values(by=aoa_col)

        # Keep experimental points within simulated AoA envelope (+2 deg margin)
        aoa_margin = 2.0
        exp_lift = exp_sorted[
            (exp_sorted[aoa_col] >= float(aoa_arr.min()) - aoa_margin)
            & (exp_sorted[aoa_col] <= float(aoa_arr.max()) + aoa_margin)
        ]

        ax1.scatter(
            exp_lift[aoa_col],
            exp_lift["cl"],
            facecolors="none",
            edgecolors="#111111",
            marker="^",
            s=65,
            linewidths=1.5,
            zorder=6,
            label="Experimental Data",
        )

        # Drop missing Cd rows only for the Drag Polar panel
        exp_polar = exp_lift.dropna(subset=["cd"])
        if not exp_polar.empty:
            ax2.scatter(
                exp_polar["cd"],
                exp_polar["cl"],
                facecolors="none",
                edgecolors="#111111",
                marker="^",
                s=65,
                linewidths=1.5,
                zorder=6,
                label="Experimental Data",
            )

    ax1.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")
    ax2.legend(frameon=True, facecolor="white", framealpha=0.9, loc="center right")

    plt.tight_layout()

    save_path = study_path / "aerodynamic_polar.png"
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Polar plot saved to: {save_path}")
    return save_path