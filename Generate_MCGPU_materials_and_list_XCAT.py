"""Generate .mcgpu cross-section files and a MC-GPU material list for the XCAT pipeline.

Each Schneider HU section is split into --n-partitions equal-width parts; each
part gets its own voxelId and a density from the Schneider HU->density curve at
the part's HU midpoint. All parts of a section share one .mcgpu file.
Use the same --n-partitions as Convert_XCAT_phantom_to_HU_VoxelIDS.py.

Prerequisites
-------------
PENELOPE .mat files must already exist — run Generate_PENELOPE_materials_XCAT.py
first. The .mat directory must hold only the Schneider .mat files, since every
.mat file in it is converted.

Usage example
-------------
python Generate_MCGPU_materials_and_list_XCAT.py \\
    --PENELOPE-mat-dir pendbase/material_inputs_xcat/ \\
    --mcgpu-output-dir MC-GPU_materials_xcat/ \\
    --mcgpu-exe        MC-GPU_create_material_data.x \\
    --n-partitions     3

Writes material_list_xcat.txt in the current directory.
"""

import argparse
from pathlib import Path

import schneider_materials_db as db
from Utils_Materials import run_mcgpu_material_creation, write_material_list
from Utils_XCAT import build_voxel_materials, check_dir_only_has


def main(
    mat_input_dir,
    mcgpu_output_dir,
    mcgpu_exe,
    n_partitions=3,
    e_min_keV=5,
    e_max_keV=150,
    n_points=1495,
):
    names = {m["name"] for m in db.MATERIALS}
    check_dir_only_has(mat_input_dir, "*.mat", names)

    voxel_materials = build_voxel_materials(n_partitions)
    n_total = len(voxel_materials)
    print(f"Loaded {len(db.MATERIALS)} materials from schneider_materials_db")
    print(f"{len(db.MATERIALS)} HU sections x {n_partitions} partitions = {n_total} voxelIds")
    for vid in [0, n_total // 2, n_total - 1]:
        e = voxel_materials[vid]
        print(f"  voxelId {vid:>3d} (HU~{e['hu_center']:>8.1f}) -> "
              f"{e['name']}, density={e['density_g_cm3']:.4f}")

    run_mcgpu_material_creation(
        mat_input_dir=mat_input_dir,
        mcgpu_output_dir=mcgpu_output_dir,
        mcgpu_exe=mcgpu_exe,
        e_min_keV=e_min_keV,
        e_max_keV=e_max_keV,
        n_points=n_points,
    )

    write_material_list(
        voxel_materials,
        mcgpu_output_dir=mcgpu_output_dir,
        material_list_path=Path.cwd() / "material_list_xcat.txt",
        material_prefix="",
        e_min_keV=e_min_keV,
        e_max_keV=e_max_keV,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--PENELOPE-mat-dir",
        dest="mat_input_dir",
        required=True,
        help="Directory containing the Schneider PENELOPE .mat files",
    )
    parser.add_argument(
        "--mcgpu-output-dir",
        required=True,
        help="Directory to write .mcgpu cross-section files",
    )
    parser.add_argument(
        "--mcgpu-exe",
        required=True,
        help="Path to MC-GPU_create_material_data.x executable",
    )
    parser.add_argument(
        "--n-partitions",
        type=int,
        default=3,
        help="Number of partitions per HU section (default: 3)",
    )
    parser.add_argument(
        "--e-min-keV",
        type=int,
        default=5,
        help="Minimum energy in keV for MC-GPU material data (default: 5)",
    )
    parser.add_argument(
        "--e-max-keV",
        type=int,
        default=150,
        help="Maximum energy in keV for MC-GPU material data (default: 150)",
    )
    parser.add_argument(
        "--n-points",
        type=int,
        default=1495,
        help="Number of energy points for MC-GPU material data (default: 1495)",
    )
    args = parser.parse_args()
    main(
        mat_input_dir=args.mat_input_dir,
        mcgpu_output_dir=args.mcgpu_output_dir,
        mcgpu_exe=args.mcgpu_exe,
        n_partitions=args.n_partitions,
        e_min_keV=args.e_min_keV,
        e_max_keV=args.e_max_keV,
        n_points=args.n_points,
    )
