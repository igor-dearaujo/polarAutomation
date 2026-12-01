import argparse
import json
from pathlib import Path
from PyFoam.Execution.UtilityRunner import UtilityRunner
from src import case_builder, solver_runner, post_processor, mesh_generator, experimental_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated NACA 0012 aerodynamic polar sweep with OpenFOAM and PyFoam."
    )
    parser.add_argument(
        "--aoa",
        nargs="+",
        type=float,
        default=[-18, -16, -14, -12, -10, -6, -2, 2, 6, 10, 12, 14, 16, 18],
        help="List of Angles of Attack in degrees (e.g. --aoa -2 0 2 4 6 8)",
    )
    parser.add_argument(
        "--u-inf",
        type=float,
        default=51.4815,
        help="Freestream velocity magnitude in m/s (default: 51.4815)",
    )
    parser.add_argument(
        "--base-case",
        type=Path,
        default=Path("baseCase"),
        help="Path to the OpenFOAM base case directory (default: baseCase)",
    )
    parser.add_argument(
        "--exp-csv",
        type=Path,
        default=Path("data/abbott_naca0012_re6e6.csv"),
        help="Optional path to experimental polar CSV file",
    )
    parser.add_argument(
        "--post-only",
        action="store_true",
        help="Skip mesh generation and OpenFOAM simulation; run only post-processing and plotting.",
    )
    parser.add_argument(
        "--study-dir",
        type=Path,
        default=None,
        help="Existing study directory to post-process (used with --post-only). "
             "If omitted, uses the most recently modified study folder.",
    )
    parser.add_argument(
        "--alpha-mesh",
        type=float,
        default=0.0,
        help="Fallback built-in mesh AoA in degrees for --post-only when metadata is absent (default: 0.0)",
    )
    return parser.parse_args()


def find_latest_study_folder(base_case: Path, search_root: Path = Path(".")) -> Path:
    """Finds the most recently modified study directory containing forceCoeffs results."""
    base_resolved = base_case.resolve()
    study_dirs: set[Path] = set()

    for coef_file in search_root.rglob("postProcessing/forceCoeffs1/0/coefficient.dat"):
        resolved = coef_file.resolve()
        case_dir = resolved.parents[3]   # <study_dir>/<aoa>
        study_dir = resolved.parents[4]  # <study_dir>
        if case_dir != base_resolved:
            study_dirs.add(study_dir)

    if not study_dirs:
        raise FileNotFoundError(
            "No existing study folder with OpenFOAM results found. "
            "Specify one explicitly with --study-dir."
        )

    return max(study_dirs, key=lambda p: p.stat().st_mtime)


def main(args: argparse.Namespace) -> None:
    if args.post_only:
        study_folder = (
            args.study_dir
            if args.study_dir is not None
            else find_latest_study_folder(args.base_case)
        )
        if not study_folder.is_dir():
            raise FileNotFoundError(f"Study directory not found: {study_folder}")

        print(f"[POST-ONLY] Re-running post-processing on: {study_folder}")

        meta_file = study_folder / "study_metadata.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            re_number = meta.get("re_number")
            alpha_mesh_deg = float(meta.get("alpha_mesh_deg", args.alpha_mesh))
        else:
            re_number = case_builder.get_reynolds_number(args.u_inf, args.base_case)
            alpha_mesh_deg = args.alpha_mesh
    else:
        aoa_list = args.aoa
        u_inf = args.u_inf
        re_number = case_builder.get_reynolds_number(u_inf, args.base_case)

        # 1. Build symmetric C-grid mesh in baseCase
        #mesh_generator.generate_naca0012_blockmesh(args.base_case)
        #block_mesh = UtilityRunner(argv=["blockMesh", "-case", str(args.base_case)], silent=True)
        #block_mesh.start()

        # 2. Clone cases and configure AoA + forceCoeffs
        study_folder = case_builder.create_study_folder(aoa_list)
        case_builder.clone_subfolders(aoa_list, study_folder, base_case=args.base_case)
        geom = case_builder.update_all_aoa(study_folder, aoa_list, u_inf, base_case=args.base_case)
        alpha_mesh_deg = float(geom["alpha_mesh_deg"])

        # Save run metadata so --post-only can reload exact Re and mesh AoA later
        metadata = {
            "u_inf": u_inf,
            "re_number": re_number,
            "alpha_mesh_deg": alpha_mesh_deg,
            "aoa_list": aoa_list,
        }
        (study_folder / "study_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        # 3. Run simpleFoam sweep
        solver_runner.run_study(study_folder)

    # 4. Extract CFD coefficients
    aoa_eff, cl, cd = post_processor.get_cl_and_cd(
        study_folder,
        alpha_mesh_deg=alpha_mesh_deg,
    )

    # 5. Compare with experimental data if available and plot
    exp_df = (
        experimental_data.load_experimental_polar(args.exp_csv)
        if args.exp_csv and args.exp_csv.is_file()
        else None
    )

    if exp_df is not None:
        metrics = experimental_data.compute_cfd_vs_exp_metrics(aoa_eff, cl, cd, exp_df)
        print("CFD vs. Experimental metrics:", metrics)

    post_processor.plot_graphs(
        study_folder, aoa_eff, cl, cd, exp_df=exp_df, re_number=re_number
    )


if __name__ == "__main__":
    main(parse_args())