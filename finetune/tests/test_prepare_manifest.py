"""Run with the same interpreter as prepare_manifest.py; requires numpy, tifffile."""
import csv
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tifffile

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_manifest.py"


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def image(self, sample, modality, filename, shape=None, **kwargs):
        path = self.root / "inputs" / sample / modality / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        if shape is None:
            shape = (12, 16, 3) if modality == "HE" else (12, 16)
        tifffile.imwrite(path, np.zeros(shape, dtype=np.uint8), **kwargs)

    def run_manifest(self, *extra):
        result = subprocess.run([sys.executable, str(SCRIPT), "--inputs-dir", str(self.root / "inputs"),
                                 "--output-dir", str(self.root / "manifests"), *extra],
                                cwd=self.root, capture_output=True, text=True)
        with (self.root / "manifests" / "samples.tsv").open() as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        with (self.root / "manifests" / "manifest_issues.tsv").open() as handle:
            issues = list(csv.DictReader(handle, delimiter="\t"))
        return result, rows, issues

    def test_pairing_exclusions_and_unknown_scale(self):
        for sample, qpi, he in [
            ("AA21248_1", "AA21248-1_ROI1.tif", "AA21248-1_ROI1_HE.tif"),
            ("AA21254-1", "AA21254-1_ROI1_QPI.tif", "AA21254-1_ROI1_Composite_normalized.tif")]:
            self.image(sample, "QPI", qpi)
            self.image(sample, "HE", he)
        for wavelength in (405, 477):
            self.image("AA21254-1", "QPI", f"AA21254-1_ROI1_L{wavelength}.tif")
        self.image("AA21226-1", "QPI", "AA21226-1_ROI8.tif")
        (self.root / "inputs" / "AA21226-1" / "HE").mkdir()
        result, rows, issues = self.run_manifest()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["sample_id"], "AA21248_1")
        self.assertTrue(Path(rows[0]["qpi_path"]).is_absolute())
        self.assertTrue(Path(rows[0]["qpi_path"]).is_file())
        self.assertEqual(rows[0]["pixel_size_x_um"], "")
        self.assertEqual(sum(i["message"] == "Excluded wavelength image" for i in issues), 2)
        self.assertTrue(any("Unpaired ROI" in i["message"] for i in issues))

    def test_duplicate_is_blocking(self):
        self.image("sample", "QPI", "sample_ROI1.tif")
        self.image("sample", "HE", "sample_ROI1.tif")
        self.image("sample", "HE", "sample_ROI1_HE.tif")
        result, rows, issues = self.run_manifest()
        self.assertEqual(result.returncode, 1)
        self.assertFalse(rows)
        self.assertTrue(any("Ambiguous" in i["message"] for i in issues))

    def test_dimension_mismatch_is_retained(self):
        self.image("sample", "QPI", "sample_ROI1.tif", shape=(10, 16))
        self.image("sample", "HE", "sample_ROI1.tif")
        result, rows, issues = self.run_manifest()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(rows[0]["qpi_height"], "10")
        self.assertEqual(rows[0]["he_height"], "12")
        self.assertEqual(rows[0]["height"], "")
        self.assertEqual(rows[0]["coordinate_mapping"], "unresolved")
        self.assertTrue(any("dimensions differ" in i["message"] for i in issues))

    def test_ome_scale_and_planar_rgb(self):
        for modality, shape, axes in [("QPI", (12, 16), "YX"), ("HE", (3, 12, 16), "CYX")]:
            self.image("sample", modality, "sample_ROI1.ome.tif", shape=shape,
                       ome=True, photometric="minisblack" if modality == "QPI" else "rgb",
                       metadata={"axes": axes, "PhysicalSizeX": .25, "PhysicalSizeY": .25})
        result, rows, issues = self.run_manifest()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(rows[0]["pixel_size_x_um"], "0.25")
        self.assertEqual(rows[0]["he_channels"], "3")

    def test_scale_conflict_and_explicit_override(self):
        for modality, scale in [("QPI", .25), ("HE", .5)]:
            self.image("sample", modality, "sample_ROI1.ome.tif", ome=True,
                       metadata={"axes": "YX" if modality == "QPI" else "YXS",
                                 "PhysicalSizeX": scale, "PhysicalSizeY": scale})
        result, rows, issues = self.run_manifest()
        self.assertEqual(result.returncode, 0)
        self.assertEqual(rows[0]["pixel_size_x_um"], "")
        self.assertEqual(rows[0]["qpi_pixel_size_x_um"], "0.25")
        self.assertEqual(rows[0]["he_pixel_size_x_um"], "0.5")
        result, rows, issues = self.run_manifest("--pixel-size-um", "0.25")
        self.assertEqual(result.returncode, 0)
        self.assertEqual(rows[0]["he_scale_source"], "CLI override")


if __name__ == "__main__":
    unittest.main()
