"""Generate .in and .mat files for PENELOPE material.x from the Schneider database (XCAT pipeline).

Material data is imported directly from schneider_materials_db — no text-file
parsing at runtime. Each of the Schneider compositions becomes one named
material (Schneider01 ... SchneiderNN).

Use a dedicated output directory: the material.x runner processes every .in
file it finds there, so sharing a directory with the Bern/GATE inputs would
re-run them. The script refuses to run if it finds foreign .in files.

Usage example
-------------
python Generate_PENELOPE_materials_XCAT.py \\
    --output-dir   pendbase/material_inputs_xcat/ \\
    --pendbase-dir pendbase/
"""

import argparse
from pathlib import Path

from Utils_Materials import run_material_creation, write_named_material_input
from Utils_XCAT import build_penelope_materials, check_dir_only_has


def main(output_dir, pendbase_dir):
    if Path(output_dir).resolve() == Path(pendbase_dir).resolve():
        raise RuntimeError("--output-dir must not be the pendbase directory itself.")

    materials = build_penelope_materials()
    print(f"Loaded {len(materials)} materials from schneider_materials_db")

    check_dir_only_has(output_dir, "*.in", {m["name"] for m in materials})

    sample = materials[0]
    print(
        f"Example: {sample['name']} "
        f"(density={sample['density_g_cm3']:.4f} g/cm3, "
        f"elements={len(sample['elements'])})"
    )

    write_named_material_input(output_dir=output_dir, materials=materials)

    run_material_creation(
        input_dir=output_dir,
        output_dir=output_dir,
        pendbase_dir=pendbase_dir,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write .in and .mat files (dedicated to XCAT)",
    )
    parser.add_argument(
        "--pendbase-dir",
        required=True,
        help="Directory containing material.x and PENELOPE data files",
    )
    args = parser.parse_args()
    main(output_dir=args.output_dir, pendbase_dir=args.pendbase_dir)
