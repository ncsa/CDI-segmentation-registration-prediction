#!/usr/bin/env python3
"""Inventory paired QPI/H&E TIFFs without reading image pixel arrays.

Requires: tifffile. Image paths in samples.tsv are absolute.
Only single-plane YX images (with an optional channel/sample axis) are accepted.
Exit 0: no blocking issues; exit 1: inspect manifest_issues.tsv; exit 2: CLI error.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


ROI_PATTERN = re.compile(r"(?:^|[_-])ROI(\d+)(?=[_.-]|$)", re.IGNORECASE)
FIELDS = ["sample_id", "roi_id", "pair_id", "qpi_path", "he_path",
          "width", "height", "dimensions_match", "coordinate_mapping", "pixel_size_x_um", "pixel_size_y_um"]
META_FIELDS = ["width", "height", "channels", "dtype", "axes", "shape",
               "series_count", "pixel_size_x_um", "pixel_size_y_um", "scale_source"]
FIELDS += [f"{mod}_{field}" for mod in ("qpi", "he") for field in META_FIELDS]


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError("must be finite and greater than zero")
    return number


def ome_scale(xml):
    if not xml:
        return None
    units = {"µm": 1, "μm": 1, "um": 1, "nm": .001, "mm": 1000,
             "cm": 10000, "m": 1000000}
    root = ET.fromstring(xml)
    pixels = next((item for item in root.iter() if item.tag.split("}")[-1] == "Pixels"), None)
    if pixels is None:
        return None
    result = []
    for axis in ("X", "Y"):
        value = pixels.get(f"PhysicalSize{axis}")
        unit = pixels.get(f"PhysicalSize{axis}Unit", "µm")
        if value is None or unit not in units:
            return None
        result.append(positive(value) * units[unit])
    return result


def inspect_tiff(path, tifffile):
    with tifffile.TiffFile(path) as tif:
        if not tif.series:
            raise ValueError("no image series")
        series = tif.series[0]
        axes, shape = series.axes, series.shape
        dimensions = dict(zip(axes, shape))
        if "Y" not in dimensions or "X" not in dimensions:
            raise ValueError(f"cannot identify spatial axes: {axes}, {shape}")
        if any(size > 1 and axis not in "YXCS" for axis, size in zip(axes, shape)):
            raise ValueError(f"unsupported non-singleton stack axis: {axes}, {shape}")
        if dimensions.get("C", 1) > 1 and dimensions.get("S", 1) > 1:
            raise ValueError("multiple channel and sample axes require explicit handling")
        meta = dict(width=dimensions["X"], height=dimensions["Y"],
                    channels=dimensions.get("C", 1) * dimensions.get("S", 1),
                    dtype=str(series.dtype), axes=axes, shape=json.dumps(list(shape)),
                    series_count=len(tif.series), pixel_size_x_um="",
                    pixel_size_y_um="", scale_source="unknown")
        scale = ome_scale(tif.ome_metadata)
        if scale:
            meta.update(pixel_size_x_um=scale[0], pixel_size_y_um=scale[1], scale_source="OME")
        else:
            tags = series.pages[0].tags
            unit = tags.get("ResolutionUnit")
            factor = {2: 25400, 3: 10000}.get(int(unit.value)) if unit else None
            if factor and all(key in tags for key in ("XResolution", "YResolution")):
                values = []
                for key in ("XResolution", "YResolution"):
                    value = tags[key].value
                    resolution = value[0] / value[1] if isinstance(value, tuple) else float(value)
                    values.append(factor / positive(resolution))
                meta.update(pixel_size_x_um=values[0], pixel_size_y_um=values[1],
                            scale_source="TIFF resolution tags (verify acquisition scale)")
        return meta


def write_tsv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-dir", type=Path, required=True, help="Input directory; relative paths resolve from the current working directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for manifest files")
    parser.add_argument("--pixel-size-um", type=positive, help="Explicit isotropic scale override for ALL images; use only if known")
    args = parser.parse_args()
    try:
        import tifffile
    except ImportError:
        parser.exit(2, "Missing dependency: install tifffile in the environment used by $PYTHON.\n")
    inputs = args.inputs_dir.resolve()
    output = args.output_dir.resolve()
    if not inputs.is_dir():
        parser.error(f"input directory does not exist: {inputs}")
    issues, rows = [], []

    def issue(severity, sample, roi, path, message):
        issues.append(dict(severity=severity, sample_id=sample, roi_id=roi,
                           path=str(path), message=message))

    samples = sorted(p for p in inputs.iterdir() if p.is_dir() and not p.name.startswith("."))
    if not samples:
        issue("ERROR", "", "", inputs, "No sample directories found")
    for sample in samples:
        candidates = {"qpi": {}, "he": {}}
        for mod, directory in (("qpi", "QPI"), ("he", "HE")):
            folder = sample / directory
            if not folder.is_dir():
                issue("ERROR", sample.name, "", folder, "Missing modality directory")
                continue
            for path in sorted(folder.iterdir()):
                if not path.is_file() or path.suffix.lower() not in (".tif", ".tiff"):
                    continue
                if mod == "qpi" and re.search(r"_L(?:405|477)$", path.stem, re.IGNORECASE):
                    issue("INFO", sample.name, "", path, "Excluded wavelength image")
                    continue
                matches = ROI_PATTERN.findall(path.name)
                if len(matches) != 1:
                    issue("ERROR", sample.name, "", path, "Expected exactly one ROI number")
                    continue
                roi = int(matches[0])
                candidates[mod].setdefault(roi, []).append(path)
        all_rois = sorted(set(candidates["qpi"]) | set(candidates["he"]))
        if not all_rois:
            issue("ERROR", sample.name, "", sample, "No eligible ROI images")
        for roi in all_rois:
            roi_id = f"ROI{roi}"
            paths = {mod: candidates[mod].get(roi, []) for mod in candidates}
            if any(len(value) > 1 for value in paths.values()):
                issue("ERROR", sample.name, roi_id, "", "Ambiguous duplicate candidates: " +
                      json.dumps({mod: [str(p) for p in value] for mod, value in paths.items()}))
                continue
            if any(not value for value in paths.values()):
                missing = ", ".join(mod for mod, value in paths.items() if not value)
                issue("WARNING", sample.name, roi_id, "", f"Unpaired ROI excluded; missing {missing}")
                continue
            metadata = {}
            for mod in paths:
                path = paths[mod][0]
                try:
                    metadata[mod] = inspect_tiff(path, tifffile)
                except Exception as exc:
                    issue("ERROR", sample.name, roi_id, path, f"Cannot inspect TIFF: {exc}")
            if len(metadata) != 2:
                continue
            qpi, he = metadata["qpi"], metadata["he"]
            dimensions_match = (qpi["width"], qpi["height"]) == (he["width"], he["height"])
            if not dimensions_match:
                issue("WARNING", sample.name, roi_id, "",
                      f"QPI/H&E dimensions differ: QPI={qpi['width']}x{qpi['height']}, "
                      f"HE={he['width']}x{he['height']}; pair retained; coordinate mapping unresolved")
            if qpi["channels"] != 1 or he["channels"] != 3:
                issue("ERROR", sample.name, roi_id, "", f"Expected single-channel QPI and 3-channel H&E; found {qpi['channels']} and {he['channels']}")
                continue
            for mod, meta in metadata.items():
                if meta["series_count"] > 1:
                    issue("WARNING", sample.name, roi_id, paths[mod][0], "Multiple TIFF series; manifest uses series 0 only")
                if args.pixel_size_um is not None:
                    meta.update(pixel_size_x_um=args.pixel_size_um, pixel_size_y_um=args.pixel_size_um,
                                scale_source="CLI override")
            scale = {}
            for axis in ("x", "y"):
                key = f"pixel_size_{axis}_um"
                a, b = qpi[key], he[key]
                if a != "" and b != "" and not math.isclose(a, b, rel_tol=.01):
                    issue("WARNING", sample.name, roi_id, "", f"Different {axis} pixel sizes: QPI={a}, H&E={b} um; pair retained; verify scale before cropping")
                scale[key] = a if a != "" and b != "" and math.isclose(a, b, rel_tol=.01) else ""
            if any(value == "" for value in scale.values()):
                issue("WARNING", sample.name, roi_id, "", "Common pixel size unavailable or inconsistent; use modality-specific metadata; no scale inferred")
            if any(meta["scale_source"].startswith("TIFF") for meta in metadata.values()):
                issue("WARNING", sample.name, roi_id, "", "TIFF resolution may describe display/printing; verify physical scale before micron-based scoring")
            row = dict(sample_id=sample.name, roi_id=roi_id, pair_id=f"{sample.name}_{roi_id}",
                       qpi_path=str(paths["qpi"][0]),
                       he_path=str(paths["he"][0]),
                       width=qpi["width"] if dimensions_match else "",
                       height=qpi["height"] if dimensions_match else "",
                       dimensions_match=str(dimensions_match).lower(),
                       coordinate_mapping="unverified" if dimensions_match else "unresolved", **scale)
            row.update({f"{mod}_{key}": value for mod, meta in metadata.items() for key, value in meta.items()})
            rows.append(row)
    if not rows:
        issue("ERROR", "", "", "", "No usable pairs found")
    output.mkdir(parents=True, exist_ok=True)
    write_tsv(output / "samples.tsv", FIELDS, rows)
    write_tsv(output / "manifest_issues.tsv", ["severity", "sample_id", "roi_id", "path", "message"], issues)
    errors = sum(item["severity"] == "ERROR" for item in issues)
    summary = dict(sample_directories=len(samples), paired_samples=len({r["sample_id"] for r in rows}),
                   usable_pairs=len(rows), errors=errors,
                   warnings=sum(item["severity"] == "WARNING" for item in issues),
                   inputs_dir=str(inputs), output_dir=str(output), status="blocked" if errors else "inventory_complete",
                   path_base="absolute", tiff_series=0, pixel_size_override_um=args.pixel_size_um)
    (output / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {len(rows)} paired ROIs from {summary['paired_samples']} samples to {output}")
    print(f"{errors} errors, {summary['warnings']} warnings; see manifest_issues.tsv")
    if errors:
        print("Manifest contains valid pairs only. Resolve errors before downstream processing.", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
