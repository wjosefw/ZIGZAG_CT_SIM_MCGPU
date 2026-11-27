# Utils_XCAT.py
# XCAT-specific helpers: log parsing, Schneider HU->density, HU partitioning.
# Generic material tooling (PENELOPE/MC-GPU runners, material list writer)
# lives in Utils_Materials.py and is shared with the Bern pipeline.

from pathlib import Path

import numpy as np

import schneider_materials_db as db

# voxelIds are stored as uint8 in the MC-GPU phantom file
MAX_VOXEL_IDS = 256


def parse_xcat_log(log_path):
    """Parse an XCAT phantom log file and return imaging parameters (lengths in cm)."""
    lines = Path(log_path).read_text().splitlines()
    params = {}

    in_cm_section = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("pixel width"):
            params["pixel_width"] = float(stripped.split("=")[1].split("(")[0])
        elif stripped.startswith("slice width"):
            params["slice_width"] = float(stripped.split("=")[1].split("(")[0])
        elif stripped.startswith("array_size"):
            params["array_size"] = int(stripped.split("=")[1])
        elif stripped.startswith("starting slice number"):
            params["start_slice"] = int(stripped.split("=")[1])
        elif stripped.startswith("ending slice number"):
            params["end_slice"] = int(stripped.split("=")[1])
        elif "Attenuation Coefficients (1/cm)" in stripped:
            in_cm_section = True
        elif "Attenuation Coefficients (1/pixel)" in stripped:
            in_cm_section = False
        elif in_cm_section and stripped.startswith("Body (water)") and "att_water" not in params:
            params["att_water"] = float(stripped.split("=")[1])

    required = ["pixel_width", "slice_width", "array_size", "start_slice", "end_slice", "att_water"]
    missing = [k for k in required if k not in params]
    if missing:
        raise ValueError(f"XCAT log {log_path} is missing: {missing}")

    params["n_slices"] = params["end_slice"] - params["start_slice"] + 1
    return params

# ---------------------------------------------------------------------------

def hu_to_density_schneider(hu):
    """Convert HU to density [g/cm3] using the Schneider curve in schneider_materials_db."""
    hu = np.asarray(hu, dtype=np.float32)
    density = np.zeros_like(hu, dtype=np.float32)

    sections = db.DENSITY_HU_SECTIONS
    n = len(db.DENSITY_OFFSET)
    for i in range(n):
        lower, upper = sections[i], sections[i + 1]
        if i < n - 1:
            mask = (hu >= lower) & (hu < upper)
        else:
            mask = (hu >= lower) & (hu <= upper)
        density[mask] = db.DENSITY_OFFSET[i] + db.DENSITY_FACTOR[i] * (db.DENSITY_FACTOR_OFFSET[i] + hu[mask])

    corrections = np.asarray(db.DENSITY_CORRECTION, dtype=np.float32)
    hu_index = np.clip(np.rint(hu).astype(np.int32), -1000, 2995) + 1000
    density *= corrections[hu_index]

    return density

# ---------------------------------------------------------------------------

def partition_edges(n_partitions):
    """HU edges of all voxelId bins: each Schneider section split into n_partitions equal parts.

    voxelId i covers HU in [edges[i], edges[i+1]). Returns an array of length
    len(MATERIALS) * n_partitions + 1.
    """
    if n_partitions < 1:
        raise ValueError("n_partitions must be >= 1")
    n_ids = len(db.MATERIALS) * n_partitions
    if n_ids > MAX_VOXEL_IDS:
        raise ValueError(
            f"{len(db.MATERIALS)} materials x {n_partitions} partitions = {n_ids} voxelIds, "
            f"more than the {MAX_VOXEL_IDS} that fit in uint8."
        )

    hu_sections = db.HU_SECTIONS
    edges = [float(hu_sections[0])]
    for i in range(len(hu_sections) - 1):
        sub = np.linspace(hu_sections[i], hu_sections[i + 1], n_partitions + 1)
        edges.extend(sub[1:].tolist())
    return np.asarray(edges, dtype=np.float64)


def hu_to_voxel_ids(hu, n_partitions):
    """Map HU to uint8 voxelIds.

    HU below the first edge goes to voxelId 0 (air) and HU above the last edge
    goes to the last voxelId, so no out-of-range voxel is silently made air.
    """
    edges = partition_edges(n_partitions)
    n_ids = len(edges) - 1
    # digitize on the interior edges: bins[i-1] <= x < bins[i] -> i
    ids = np.digitize(hu, edges[1:-1])
    return np.clip(ids, 0, n_ids - 1).astype(np.uint8)


def build_voxel_materials(n_partitions):
    """One entry per voxelId, in voxelId order, for Utils_Materials.write_material_list.

    Each entry reuses its Schneider composition's name (so all partitions of a
    section share one .mcgpu file) with the density at the partition's HU midpoint.
    """
    edges = partition_edges(n_partitions)
    entries = []
    for vid in range(len(edges) - 1):
        material = db.MATERIALS[vid // n_partitions]
        hu_center = (edges[vid] + edges[vid + 1]) / 2.0
        entries.append({
            "name": material["name"],
            "density_g_cm3": float(hu_to_density_schneider(hu_center)),
            "hu_center": float(hu_center),
        })
    return entries


def build_penelope_materials():
    """Schneider compositions with a nominal density (at the section's HU midpoint) for material.x.

    MC-GPU rescales each voxel with the density in the material list, so this
    value only sets the nominal density stored in the .mat/.mcgpu files.
    """
    hu_sections = db.HU_SECTIONS
    materials = []
    for i, material in enumerate(db.MATERIALS):
        hu_mid = (hu_sections[i] + hu_sections[i + 1]) / 2.0
        materials.append({
            "name": material["name"],
            "elements": material["elements"],
            "density_g_cm3": float(hu_to_density_schneider(hu_mid)),
        })
    return materials


def check_dir_only_has(directory, pattern, allowed_stems):
    """Refuse to run if *directory* holds *pattern* files that are not ours.

    The shared Utils_Materials runners process every matching file in a
    directory, so mixing in Bern/GATE/other files would re-run (and overwrite) them.
    """
    directory = Path(directory)
    if not directory.exists():
        return
    foreign = sorted(p.name for p in directory.glob(pattern) if p.stem not in allowed_stems)
    if foreign:
        shown = ", ".join(foreign[:5]) + (" ..." if len(foreign) > 5 else "")
        raise RuntimeError(
            f"{directory} contains {len(foreign)} {pattern} file(s) not from the Schneider "
            f"database ({shown}). Use a dedicated directory for the XCAT materials."
        )
