# ================================================================
# COMPLETE ACDC DATASET + TOPOLOGICAL VALIDATION
# Dataset: ACDC_preprocessed
# HDF5 keys: image, label
# Labels: BG=0, RV=1, MYO=2, LV=3
# ================================================================

import os
import h5py
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import ndimage as ndi
from collections import Counter

# ------------------------------------------------
# 1. CONFIGURATION
# ------------------------------------------------

DATA_ROOT = "/kaggle/input"

EXPECTED_COUNTS = {
    "ACDC_training_slices": 1912,
    "ACDC_training_volumes": 200,
    "ACDC_testing_volumes": 100
}

BG, RV, MYO, LV = 0, 1, 2, 3
VALID_LABELS = {BG, RV, MYO, LV}

TAU_ENCLOSURE = 0.05

S4 = ndi.generate_binary_structure(2, 1)
S8 = ndi.generate_binary_structure(2, 2)

print("=" * 75)
print("             ACDC DATASET VALIDATION")
print("=" * 75)


# ------------------------------------------------
# 2. AUTOMATICALLY LOCATE DATASET
# ------------------------------------------------

def find_acdc_root(search_root=DATA_ROOT):

    for root, dirs, files in os.walk(search_root):
        if "ACDC_training_slices" in dirs:
            return Path(root)

    raise FileNotFoundError(
        "ACDC_preprocessed directory not found under /kaggle/input"
    )


acdc_root = find_acdc_root()

print("\n[1] DATASET LOCATION")
print("-" * 75)
print("ACDC root:", acdc_root)

folders = {
    name: acdc_root / name
    for name in EXPECTED_COUNTS
}

for name, folder in folders.items():
    print(f"{name}: {'FOUND' if folder.is_dir() else 'MISSING'}")


# ------------------------------------------------
# 3. CONNECTED COMPONENT AND HOLE DETECTION
# ------------------------------------------------

def n_components(mask):

    return int(
        ndi.label(mask, structure=S4)[1]
    )


def n_holes(mask):

    background_labels, n_background = ndi.label(
        ~mask, structure=S8
    )

    if n_background == 0:
        return 0

    border_labels = np.unique(
        np.concatenate([
            background_labels[0, :],
            background_labels[-1, :],
            background_labels[:, 0],
            background_labels[:, -1]
        ])
    )

    border_labels = set(border_labels.tolist())
    border_labels.discard(0)

    return sum(
        1 for i in range(1, n_background + 1)
        if i not in border_labels
    )


# ------------------------------------------------
# 4. TOPOLOGICAL VIOLATION COUNTER
# ------------------------------------------------

def violations(lab, tau=TAU_ENCLOSURE):

    lab = np.asarray(lab)

    if lab.ndim != 2:
        raise ValueError("Topology check requires a 2D mask.")

    unexpected = set(np.unique(lab).tolist()) - VALID_LABELS

    if unexpected:
        raise ValueError(f"Unexpected labels: {unexpected}")

    out = {}

    for name, class_id in [
        ("RV", RV),
        ("MYO", MYO),
        ("LV", LV)
    ]:

        mask = lab == class_id

        out[f"cc_{name}"] = max(
            0, n_components(mask) - 1
        )

        allowed_holes = 1 if name == "MYO" else 0

        out[f"hole_{name}"] = max(
            0, n_holes(mask) - allowed_holes
        )

    lv = lab == LV
    rv = lab == RV
    myo = lab == MYO

    # LV-RV direct adjacency
    out["adj_LV_RV_px"] = int(
        (ndi.binary_dilation(lv, structure=S8) & rv).sum()
    )

    # LV boundary background fraction
    lv_boundary = (
        ndi.binary_dilation(lv, structure=S4) & ~lv
    )

    if lv_boundary.any():

        out["lv_bg_frac"] = float(
            ((lab == BG) & lv_boundary).sum()
            / lv_boundary.sum()
        )

    else:
        out["lv_bg_frac"] = 0.0

    # LV should not exist without MYO
    out["lv_without_myo"] = int(
        lv.any() and not myo.any()
    )

    out["V_cc"] = (
        out["cc_RV"] +
        out["cc_MYO"] +
        out["cc_LV"]
    )

    out["V_hole"] = (
        out["hole_RV"] +
        out["hole_MYO"] +
        out["hole_LV"]
    )

    out["V_adj"] = int(
        out["adj_LV_RV_px"] > 0
    )

    out["V_enc"] = int(
        out["lv_bg_frac"] > tau
    )

    out["V_total"] = (
        out["V_cc"] +
        out["V_hole"] +
        out["V_adj"] +
        out["V_enc"] +
        out["lv_without_myo"]
    )

    return out


# ------------------------------------------------
# 5. INSPECT ALL HDF5 FILES
# ------------------------------------------------

def inspect_h5_file(file_path):

    result = {
        "file": file_path.name,
        "valid": False,
        "keys_valid": False,
        "shape_valid": False,
        "image_shape": None,
        "label_shape": None,
        "image_dtype": None,
        "label_dtype": None,
        "labels": [],
        "error": None
    }

    try:

        with h5py.File(file_path, "r") as h5:

            keys = list(h5.keys())

            if not {"image", "label"}.issubset(keys):

                result["error"] = (
                    f"Missing image/label keys. Found: {keys}"
                )

                return result

            result["keys_valid"] = True

            image = h5["image"][:]
            label = h5["label"][:]

            result["image_shape"] = image.shape
            result["label_shape"] = label.shape

            result["image_dtype"] = str(image.dtype)
            result["label_dtype"] = str(label.dtype)

            result["shape_valid"] = (
                image.shape == label.shape
            )

            result["labels"] = np.unique(label).tolist()

            unexpected = (
                set(result["labels"]) - VALID_LABELS
            )

            if unexpected:

                result["error"] = (
                    f"Unexpected label IDs: {unexpected}"
                )

                return result

            if not np.isfinite(image).all():

                result["error"] = "Image contains NaN or Inf."

                return result

            if not np.isfinite(label).all():

                result["error"] = "Label contains NaN or Inf."

                return result

            if not result["shape_valid"]:

                result["error"] = "Image and label shapes differ."

                return result

            result["valid"] = True

    except Exception as e:

        result["error"] = str(e)

    return result


# ------------------------------------------------
# 6. VALIDATE ALL THREE DATASET FOLDERS
# ------------------------------------------------

folder_results = {}
all_file_results = []

print("\n\n[2] HDF5 FILE VALIDATION")
print("-" * 75)

for folder_name, folder_path in folders.items():

    print(f"\nChecking: {folder_name}")

    if not folder_path.is_dir():

        folder_results[folder_name] = {
            "found": False,
            "count": 0,
            "valid": 0,
            "invalid": 0
        }

        print("WARNING: Folder not found.")
        continue

    files = sorted(folder_path.glob("*.h5"))

    valid_count = 0
    invalid_count = 0

    for file_path in files:

        result = inspect_h5_file(file_path)

        result["folder"] = folder_name

        all_file_results.append(result)

        if result["valid"]:
            valid_count += 1
        else:
            invalid_count += 1

    folder_results[folder_name] = {
        "found": True,
        "count": len(files),
        "valid": valid_count,
        "invalid": invalid_count
    }

    expected = EXPECTED_COUNTS[folder_name]

    print(f"Expected files : {expected}")
    print(f"Actual files   : {len(files)}")
    print(f"Valid files    : {valid_count}")
    print(f"Invalid files  : {invalid_count}")

    if len(files) == expected and invalid_count == 0:

        print("STATUS: PASS - File count and HDF5 validation successful.")

    elif len(files) == 0:

        print("STATUS: FAIL - No HDF5 files found.")

    else:

        print("STATUS: WARNING - Check file count or invalid files.")


# ------------------------------------------------
# 7. INSPECT SAMPLE HDF5 STRUCTURE
# ------------------------------------------------

print("\n\n[3] HDF5 STRUCTURE INSPECTION")
print("-" * 75)

sample_file = None

for folder_name in [
    "ACDC_training_slices",
    "ACDC_training_volumes",
    "ACDC_testing_volumes"
]:

    folder_path = folders[folder_name]

    if folder_path.is_dir():

        sample_files = sorted(folder_path.glob("*.h5"))

        if sample_files:
            sample_file = sample_files[0]
            break


if sample_file is not None:

    with h5py.File(sample_file, "r") as h5:

        print("Sample file:", sample_file.name)
        print("HDF5 keys:", list(h5.keys()))
        print("Attributes:", dict(h5.attrs))

        for key in ["image", "label"]:

            if key in h5:

                print(
                    f"{key}: shape={h5[key].shape}, "
                    f"dtype={h5[key].dtype}"
                )

else:

    print("No sample HDF5 file available.")


# ------------------------------------------------
# 8. LABEL DISTRIBUTION AND TOPOLOGY AUDIT
#    ON ALL TRAINING SLICES
# ------------------------------------------------

print("\n\n[4] TRAINING SLICE LABEL AUDIT")
print("-" * 75)

slice_dir = folders["ACDC_training_slices"]

class_pixels = Counter()
class_presence = Counter()
slice_topology_results = []

total_pixels = 0
valid_slices = 0
empty_masks = 0
topology_error_count = 0

if slice_dir.is_dir():

    slice_files = sorted(slice_dir.glob("*.h5"))

    for file_path in slice_files:

        try:

            with h5py.File(file_path, "r") as h5:

                if not {"image", "label"}.issubset(h5.keys()):
                    continue

                image = h5["image"][:]
                label = h5["label"][:]

            if image.ndim != 2 or label.ndim != 2:
                continue

            if image.shape != label.shape:
                continue

            if not np.isfinite(image).all():
                continue

            if not np.isfinite(label).all():
                continue

            if not np.all(np.equal(label, np.round(label))):
                continue

            label = label.astype(np.int64)

            if not set(np.unique(label)).issubset(VALID_LABELS):
                continue

            valid_slices += 1

            total_pixels += label.size

            for class_id in VALID_LABELS:

                pixels = int((label == class_id).sum())

                class_pixels[class_id] += pixels

                if pixels > 0:
                    class_presence[class_id] += 1

            if not np.any(label != BG):
                empty_masks += 1

            topo = violations(label)

            topo["file"] = file_path.name

            slice_topology_results.append(topo)

            if topo["V_total"] > 0:
                topology_error_count += 1

        except Exception as e:

            print(f"ERROR in {file_path.name}: {e}")


# ------------------------------------------------
# 9. LABEL DISTRIBUTION REPORT
# ------------------------------------------------

print("Total HDF5 slice files:", len(list(slice_dir.glob("*.h5"))))
print("Valid 2D slices:", valid_slices)
print("Empty segmentation masks:", empty_masks)

print("\nClass-wise pixel distribution:")

class_names = {
    BG: "Background",
    RV: "Right Ventricle",
    MYO: "Myocardium",
    LV: "Left Ventricle"
}

for class_id in [BG, RV, MYO, LV]:

    pixels = class_pixels[class_id]

    percentage = (
        100 * pixels / total_pixels
        if total_pixels else 0
    )

    print(
        f"{class_names[class_id]:20s} "
        f"Pixels={pixels:12,d} "
        f"Percentage={percentage:7.3f}% "
        f"Slices present={class_presence[class_id]}"
    )


# ------------------------------------------------
# 10. TOPOLOGICAL VIOLATION SUMMARY
# ------------------------------------------------

print("\n\n[5] TOPOLOGICAL VIOLATION ANALYSIS")
print("-" * 75)

if slice_topology_results:

    df_topology = pd.DataFrame(slice_topology_results)

    violation_columns = [
        "V_cc",
        "V_hole",
        "V_adj",
        "V_enc",
        "lv_without_myo",
        "V_total"
    ]

    print("Total slices evaluated:", len(df_topology))

    print(
        "Slices with at least one violation:",
        topology_error_count
    )

    print(
        "Slices satisfying all implemented rules:",
        valid_slices - topology_error_count
    )

    print("\nViolation-wise summary:")

    for col in violation_columns:

        affected = int((df_topology[col] > 0).sum())

        percentage = (
            100 * affected / len(df_topology)
        )

        total_magnitude = int(df_topology[col].sum())

        print(
            f"{col:18s} "
            f"Affected slices={affected:5d} "
            f"({percentage:6.2f}%) "
            f"Total magnitude={total_magnitude}"
        )

    print("\nClass-specific component and hole summary:")

    for key in [
        "cc_RV", "cc_MYO", "cc_LV",
        "hole_RV", "hole_MYO", "hole_LV"
    ]:

        print(
            f"{key:15s}: "
            f"{int(df_topology[key].sum())}"
        )

    print(
        "\nMean LV boundary background fraction:",
        round(df_topology["lv_bg_frac"].mean(), 5)
    )

    print(
        "Maximum LV boundary background fraction:",
        round(df_topology["lv_bg_frac"].max(), 5)
    )

    print("\nTop 10 slices with the highest violations:")

    display(
        df_topology.sort_values(
            "V_total", ascending=False
        ).head(10)
    )

else:

    print("WARNING: No valid training slices available.")


# ------------------------------------------------
# 11. FINAL AUTOMATED INTERPRETATION
# ------------------------------------------------

print("\n\n[6] FINAL VALIDATION INTERPRETATION")
print("=" * 75)

all_folders_found = all(
    folder_results[name]["found"]
    for name in EXPECTED_COUNTS
)

all_expected_counts = all(
    folder_results[name]["count"] == EXPECTED_COUNTS[name]
    for name in EXPECTED_COUNTS
)

all_h5_valid = all(
    folder_results[name]["invalid"] == 0
    for name in EXPECTED_COUNTS
    if folder_results[name]["found"]
)

if not all_folders_found:

    print("DATASET STATUS: INCOMPLETE")
    print("Interpretation: One or more required dataset folders are missing.")

elif not all_expected_counts:

    print("DATASET STATUS: WARNING")
    print("Interpretation: Actual file counts differ from expected counts.")

elif not all_h5_valid:

    print("DATASET STATUS: WARNING")
    print("Interpretation: One or more HDF5 files contain structural or data errors.")

else:

    print("DATASET STATUS: PASS")
    print("Interpretation: All three folders have the expected file counts.")
    print("All inspected HDF5 files passed structural validation.")

if valid_slices == 0:

    print("\nSEGMENTATION STATUS: FAIL")
    print("Interpretation: No valid 2D training slices were processed.")

elif valid_slices != EXPECTED_COUNTS["ACDC_training_slices"]:

    print("\nSEGMENTATION STATUS: WARNING")
    print("Interpretation: Some training slices were not suitable for the 2D audit.")

else:

    print("\nSEGMENTATION STATUS: PASS")
    print("Interpretation: All expected training slices were processed.")


if valid_slices > 0:

    if empty_masks > 0:

        print("\nLABEL STATUS: WARNING")
        print("Interpretation: Some slices have no foreground segmentation.")

    elif class_presence[RV] == 0 or class_presence[MYO] == 0 or class_presence[LV] == 0:

        print("\nLABEL STATUS: WARNING")
        print("Interpretation: At least one anatomical class is absent from the entire dataset.")

    else:

        print("\nLABEL STATUS: PASS")
        print("Interpretation: All three anatomical classes are represented.")

if slice_topology_results:

    if topology_error_count == 0:

        print("\nTOPOLOGY STATUS: PASS")
        print("Interpretation: No violations of the implemented rules were detected.")

    else:

        print("\nTOPOLOGY STATUS: REVIEW REQUIRED")

        print(
            f"Interpretation: {topology_error_count} slices "
            "have at least one topological violation."
        )

        print(
            "Inspect the individual masks before deciding whether "
            "these are annotation errors or valid anatomical variations."
        )

print("\n" + "=" * 75)
print("             VALIDATION PROCESS COMPLETED")
print("=" * 75)

# Keep detailed results available for subsequent notebook cells.
df_file_audit = pd.DataFrame(all_file_results)

if slice_topology_results:
    df_topology = pd.DataFrame(slice_topology_results)