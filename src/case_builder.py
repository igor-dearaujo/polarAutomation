import re
from pathlib import Path
import numpy as np
from PyFoam.RunDictionary.SolutionDirectory import SolutionDirectory
from PyFoam.RunDictionary.ParsedParameterFile import ParsedParameterFile
from PyFoam.Basics.DataStructures import Vector


def get_mesh_airfoil_geometry(case_dir: str | Path, patch_name: str = "airfoil") -> dict[str, float]:
    """Extracts exact chord, Y-span, reference area, and built-in mesh AoA from polyMesh (X-Z plane)."""
    poly_dir = Path(case_dir) / "constant" / "polyMesh"

    boundary_txt = (poly_dir / "boundary").read_text()
    pattern = rf"{patch_name}\s*\{{[^}}]*?nFaces\s+(\d+)\s*;[^}}]*?startFace\s+(\d+)\s*;"
    match = re.search(pattern, boundary_txt, re.DOTALL)
    if not match:
        raise ValueError(f"Patch '{patch_name}' not found in {poly_dir / 'boundary'}")

    n_faces = int(match.group(1))
    start_face = int(match.group(2))

    faces_lines = (poly_dir / "faces").read_text().splitlines()
    face_entries = [line.strip() for line in faces_lines if "(" in line and ")" in line]
    wall_faces = face_entries[start_face : start_face + n_faces]

    point_indices = set()
    for face in wall_faces:
        inside = face.split("(", 1)[1].rsplit(")", 1)[0]
        point_indices.update(int(idx) for idx in inside.split())

    points_lines = (poly_dir / "points").read_text().splitlines()
    coord_entries = [
        line.strip() for line in points_lines
        if line.strip().startswith("(") and line.strip().endswith(")")
    ]

    wall_coords = np.array([
        [float(v) for v in coord_entries[idx].strip("()").split()]
        for idx in point_indices
    ])

    y_min = float(np.min(wall_coords[:, 1]))
    y_max = float(np.max(wall_coords[:, 1]))
    span_y = y_max - y_min

    plane_pts = wall_coords[np.isclose(wall_coords[:, 1], y_min)]
    le_idx = int(np.argmin(plane_pts[:, 0]))
    te_idx = int(np.argmax(plane_pts[:, 0]))

    x_le, _, z_le = plane_pts[le_idx]
    x_te, _, z_te = plane_pts[te_idx]

    dx = x_te - x_le
    dz = z_le - z_te

    chord = float(np.hypot(dx, dz))
    alpha_mesh_deg = float(np.degrees(np.arctan2(dz, dx)))
    aref = chord * span_y

    return {
        "chord": chord,
        "span_z": span_y,  # mantido como 'span_z' para compatibilidade com o resto do código
        "Aref": aref,
        "alpha_mesh_deg": alpha_mesh_deg,
    }


def create_study_folder(aoa_list: list[float], results_root: str | Path = "results") -> Path:
    """Creates a timestamped or descriptive study directory inside results_root."""
    tag = "_".join(f"{a:g}" for a in aoa_list)
    study_path = Path(results_root) / f"sweep_{tag}"
    study_path.mkdir(parents=True, exist_ok=True)
    return study_path


def clone_subfolders(aoa_list: list[float], study_folder: str | Path, base_case: str | Path = "baseCase") -> None:
    """Clones the base OpenFOAM case for each Angle of Attack using SolutionDirectory."""
    base_dir = SolutionDirectory(str(base_case), archive=None, paraviewLink=False)
    for aoa in aoa_list:
        target_path = Path(study_folder) / f"{aoa:.1f}"
        if not target_path.exists():
            base_dir.cloneCase(str(target_path))


def update_aoa_in_case(
    case_dir: str | Path,
    aoa_deg: float,
    u_mag: float,
    chord: float,
    aref: float,
) -> None:
    """Updates velocity components in 0/U and forceCoeffs directions/references in system/controlDict (X-Z plane)."""
    case_path = Path(case_dir)
    rad = np.radians(aoa_deg)

    # Freestream velocity decomposition in X-Z plane (+X aft, +Z up, Y span)
    ux = u_mag * np.cos(rad)
    uz = u_mag * np.sin(rad)
    vel_str = f"uniform ({ux:.6f} 0 {uz:.6f})"

    # Aerodynamic force projection axes (Lift perpendicular, Drag parallel to flow)
    lx, lz = -np.sin(rad), np.cos(rad)
    dx, dz = np.cos(rad), np.sin(rad)

    # 1. Update system/controlDict
    control_dict = ParsedParameterFile(str(case_path / "system" / "controlDict"))
    fc = control_dict["functions"]["forceCoeffs1"]
    fc["liftDir"] = Vector(float(lx), 0.0, float(lz))
    fc["dragDir"] = Vector(float(dx), 0.0, float(dz))
    fc["pitchAxis"] = Vector(0.0, 1.0, 0.0)
    fc["magUInf"] = float(u_mag)
    fc["lRef"] = float(chord)
    fc["Aref"] = float(aref)
    control_dict.writeFile()

    # 2. Update 0/U (internalField and outer boundary patches)
    u_dict = ParsedParameterFile(str(case_path / "0" / "U"))
    u_dict["internalField"] = vel_str

    for patch_name, patch_data in u_dict["boundaryField"].items():
        if isinstance(patch_data, dict):
            if "freestreamValue" in patch_data:
                patch_data["freestreamValue"] = vel_str
            if "value" in patch_data and patch_data.get("type") in (
                "fixedValue", "inletOutlet", "freestream", "freestreamVelocity"
            ):
                patch_data["value"] = vel_str

    u_dict.writeFile()


def update_all_aoa(
    study_folder: str | Path,
    aoa_list: list[float],
    u_mag: float,
    base_case: str | Path = "baseCase",
) -> dict[str, float]:
    """Audits baseCase mesh geometry and configures every AoA subfolder."""
    geom = get_mesh_airfoil_geometry(base_case)
    print(
        f"Mesh audit -> Chord: {geom['chord']:.4f} m | "
        f"Span: {geom['span_z']:.4f} m | Aref: {geom['Aref']:.4f} m^2 | "
        f"Built-in mesh AoA: {geom['alpha_mesh_deg']:.4f} deg"
    )

    for aoa in aoa_list:
        case_path = Path(study_folder) / f"{aoa:.1f}"
        update_aoa_in_case(
            case_dir=case_path,
            aoa_deg=aoa,
            u_mag=u_mag,
            chord=geom["chord"],
            aref=geom["Aref"],
        )

    return geom


def get_reynolds_number(u_mag: float, base_case: str | Path = "baseCase") -> float:
    """Returns the reynolds number based in a baseCase path."""
    case_path = Path(base_case)

    transport_props = ParsedParameterFile(str(case_path / "constant" / "transportProperties"))
    nu = float(transport_props["nu"])

    control_dict = ParsedParameterFile(str(case_path / "system" / "controlDict"))
    ref_length = float(control_dict["functions"]["forceCoeffs1"]["lRef"])

    reynolds: float = ref_length * u_mag / nu

    return reynolds