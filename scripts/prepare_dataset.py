"""Dataset structure and integrity checker for LDAF Net.

Usage:
    python scripts/prepare_dataset.py

This script verifies that:
  1. All required directories exist.
  2. Image directories are non-empty.
  3. Every image has a matching label file (and vice versa).
  4. RGB and IR splits have the same number of files with matching stems.
  5. Label files contain valid YOLO-format annotations.
"""

from pathlib import Path
import sys

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}


def _stems(directory: Path) -> set:
    """Return a set of file stems (without extension) in *directory*."""
    return {p.stem for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}


def _label_stems(directory: Path) -> set:
    """Return a set of label file stems in *directory*."""
    return {p.stem for p in directory.iterdir() if p.is_file() and p.suffix == '.txt'}


def _validate_label_file(label_path: Path, num_classes: int) -> list:
    """Check a single YOLO-format label file. Returns a list of error strings."""
    errors = []
    try:
        with open(label_path, 'r') as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"  Line {line_no}: expected 5 values, got {len(parts)}")
                    continue
                try:
                    cls_id = int(parts[0])
                    values = [float(v) for v in parts[1:]]
                except ValueError:
                    errors.append(f"  Line {line_no}: non-numeric values")
                    continue
                if cls_id < 0 or cls_id >= num_classes:
                    errors.append(f"  Line {line_no}: class_id {cls_id} out of range [0, {num_classes - 1}]")
                for i, v in enumerate(values):
                    if v < 0.0 or v > 1.0:
                        errors.append(f"  Line {line_no}: value[{i + 1}] = {v} not in [0, 1]")
    except Exception as e:
        errors.append(f"  Cannot read file: {e}")
    return errors


def check_dataset_structure(dataset_name: str, root: Path, num_classes: int):
    """Run all checks for one dataset and return the total error count."""
    splits = ['train', 'val']
    modalities = ['rgb', 'ir']
    total_errors = 0

    print(f"\n{'=' * 70}")
    print(f"  Checking {dataset_name} dataset at: {root}")
    print(f"{'=' * 70}")

    if not root.exists():
        print(f"\n[FAIL] Dataset root does not exist: {root}")
        print(f"       Please download the dataset and place it here.")
        return 1

    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            print(f"\n[FAIL] Missing split directory: {split_dir}")
            total_errors += 1
            continue

        # Collect stems per modality for cross-check
        modality_stems = {}

        for modality in modalities:
            img_dir = split_dir / modality / 'images'
            lbl_dir = split_dir / modality / 'labels'

            print(f"\n--- {dataset_name} / {split} / {modality} ---")

            # Check directory existence
            for d, desc in [(img_dir, 'images'), (lbl_dir, 'labels')]:
                if not d.exists():
                    print(f"[FAIL] Missing directory: {d}")
                    total_errors += 1
                    continue

            if not img_dir.exists() or not lbl_dir.exists():
                continue

            # Check non-empty
            img_stems = _stems(img_dir)
            lbl_stems_set = _label_stems(lbl_dir)

            if len(img_stems) == 0:
                print(f"[FAIL] No images found in {img_dir}")
                total_errors += 1
            else:
                print(f"[OK]   {len(img_stems)} images found")

            if len(lbl_stems_set) == 0:
                print(f"[FAIL] No labels found in {lbl_dir}")
                total_errors += 1
            else:
                print(f"[OK]   {len(lbl_stems_set)} label files found")

            # Check image ↔ label pairing
            imgs_without_labels = img_stems - lbl_stems_set
            labels_without_imgs = lbl_stems_set - img_stems

            if imgs_without_labels:
                n = len(imgs_without_labels)
                samples = sorted(imgs_without_labels)[:5]
                print(f"[WARN] {n} image(s) have no matching label: {samples}{'...' if n > 5 else ''}")
                total_errors += n

            if labels_without_imgs:
                n = len(labels_without_imgs)
                samples = sorted(labels_without_imgs)[:5]
                print(f"[WARN] {n} label(s) have no matching image: {samples}{'...' if n > 5 else ''}")
                total_errors += n

            if not imgs_without_labels and not labels_without_imgs and img_stems:
                print(f"[OK]   All images and labels are properly paired")

            # Validate a sample of label files
            sample_labels = sorted(lbl_dir.glob('*.txt'))[:20]
            label_errors = 0
            for lbl_file in sample_labels:
                errs = _validate_label_file(lbl_file, num_classes)
                if errs:
                    label_errors += len(errs)
                    if label_errors <= 5:  # only print first few
                        print(f"[WARN] Label format issues in {lbl_file.name}:")
                        for e in errs:
                            print(e)
            if label_errors == 0 and sample_labels:
                print(f"[OK]   Label format validated (sampled {len(sample_labels)} files)")
            elif label_errors > 0:
                total_errors += label_errors
                print(f"[WARN] {label_errors} label format issue(s) found in sampled files")

            modality_stems[modality] = img_stems

        # Cross-check RGB ↔ IR file counts and stems
        if 'rgb' in modality_stems and 'ir' in modality_stems:
            rgb_s = modality_stems['rgb']
            ir_s = modality_stems['ir']

            print(f"\n--- {dataset_name} / {split} / RGB ↔ IR cross-check ---")

            if len(rgb_s) != len(ir_s):
                print(f"[WARN] RGB has {len(rgb_s)} images but IR has {len(ir_s)} images")
                total_errors += 1

            rgb_only = rgb_s - ir_s
            ir_only = ir_s - rgb_s

            if rgb_only:
                n = len(rgb_only)
                samples = sorted(rgb_only)[:5]
                print(f"[WARN] {n} image(s) in RGB but not in IR: {samples}{'...' if n > 5 else ''}")
                total_errors += n
            if ir_only:
                n = len(ir_only)
                samples = sorted(ir_only)[:5]
                print(f"[WARN] {n} image(s) in IR but not in RGB: {samples}{'...' if n > 5 else ''}")
                total_errors += n

            if not rgb_only and not ir_only and rgb_s:
                print(f"[OK]   RGB and IR images are fully paired ({len(rgb_s)} pairs)")

    return total_errors


def main():
    project_root = Path(__file__).resolve().parents[1]
    datasets_root = project_root / 'datasets'

    print("LDAF Net — Dataset Integrity Checker")
    print(f"Looking for datasets in: {datasets_root}\n")

    total = 0
    total += check_dataset_structure('FLIR', datasets_root / 'FLIR', num_classes=3)
    total += check_dataset_structure('M3FD', datasets_root / 'M3FD', num_classes=6)

    print(f"\n{'=' * 70}")
    if total == 0:
        print("All checks passed. The datasets are ready for training.")
    else:
        print(f"{total} issue(s) found. Please fix them before training.")
    print(f"{'=' * 70}")

    sys.exit(0 if total == 0 else 1)


if __name__ == '__main__':
    main()
