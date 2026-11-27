"""Convert XCAT phantom attenuation data to HU and voxelId maps using Schneider material sections.

Usage example
-------------
python Convert_XCAT_phantom_to_HU_VoxelIDS.py \\
    --input XCAT/whole_body_phantom_atn_1.bin \\
    --log   XCAT/whole_body_phantom_log \\
    --n-partitions 3

Writes <stem>_HU.bin (int16), <stem>_voxelId.bin (uint8) and <stem>_blank.bin
(all-zero uint8) next to the input. Use the same --n-partitions for
Generate_MCGPU_materials_and_list_XCAT.py.
"""

import argparse
from pathlib import Path

import numpy as np

from Utils_XCAT import hu_to_voxel_ids, parse_xcat_log


def main(input_path, log_path, n_partitions=3):
    input_path = Path(input_path)
    output_path = input_path.with_name(input_path.stem + "_HU.bin")
    output_voxel_path = input_path.with_name(input_path.stem + "_voxelId.bin")
    output_blank_path = input_path.with_name(input_path.stem + "_blank.bin")

    # Read imaging parameters from XCAT log
    xcat = parse_xcat_log(log_path)
    nx = ny = xcat["array_size"]
    nz = xcat["n_slices"]
    voxdimx = voxdimy = xcat["pixel_width"]   # cm
    voxdimz = xcat["slice_width"]             # cm
    att_water = xcat["att_water"]             # 1/cm

    raw = np.fromfile(input_path, dtype=np.float32)
    if raw.size != nx * ny * nz:
        raise ValueError(
            f"Unexpected file size. Read {raw.size} float32 values, "
            f"but expected {nx * ny * nz} for shape ({nz}, {ny}, {nx})."
        )
    att = raw.reshape((nz, ny, nx)) / voxdimx  # 1/pixel -> 1/cm

    print(f"Loaded: {input_path.name}")
    print(f"Att range: [{att.min():.4g}, {att.max():.4g}] 1/cm, water = {att_water} 1/cm")
    print(f"Image dimensions (z, y, x): {nz, ny, nx}")
    print(f"Voxel dimensions (z, y, x): {voxdimz, voxdimy, voxdimx} cm")
    print("Sim_config values for a phantom centred at the origin:")
    print(f"  PHANTOM_NX = {nx}, PHANTOM_NY = {ny}, PHANTOM_NZ = {nz}")
    print(f"  VOXEL_SIZE_X = {voxdimx}, VOXEL_SIZE_Y = {voxdimy}, VOXEL_SIZE_Z = {voxdimz}")
    print(f"  PHANTOM_OFFSET_X = {-nx * voxdimx / 2:.5f}, "
          f"PHANTOM_OFFSET_Y = {-ny * voxdimy / 2:.5f}, "
          f"PHANTOM_OFFSET_Z = {-nz * voxdimz / 2:.5f}")

    # Attenuation -> HU
    CT_HU = 1000 * (att - att_water) / att_water
    print(f"HU range: [{CT_HU.min():.4g}, {CT_HU.max():.4g}]")

    # HU -> voxelId (out-of-range HU is clamped to the first/last voxelId)
    voxel_ids = hu_to_voxel_ids(CT_HU, n_partitions)
    print(f"VoxelId range: [{voxel_ids.min()}, {voxel_ids.max()}], unique: {len(np.unique(voxel_ids))}")

    voxel_ids.tofile(output_voxel_path)
    print(f"Saved uint8 voxelId file to: {output_voxel_path}")

    CT_HU_int16 = np.clip(np.rint(CT_HU), -32768, 32767).astype(np.int16)
    CT_HU_int16.tofile(output_path)
    print(f"Saved int16 HU file to: {output_path}")

    # Blank (all-zero) phantom of same shape, for normalization
    np.zeros(CT_HU.shape, dtype=np.uint8).tofile(output_blank_path)
    print(f"Saved blank (all-zero) phantom to: {output_blank_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", type=Path, required=True, help="Path to the XCAT attenuation .bin file")
    parser.add_argument("--log", type=Path, required=True, help="Path to the XCAT log file")
    parser.add_argument("--n-partitions", type=int, default=3, help="Number of partitions per HU section (default: 3)")
    args = parser.parse_args()
    main(args.input, args.log, n_partitions=args.n_partitions)
