"""Numerical checks runnable in the SURF script's image-processing environment."""
import importlib.util
from pathlib import Path
import unittest

import dask.array as da
import numpy as np

spec = importlib.util.spec_from_file_location('whole_surf', Path(__file__).resolve().parents[1]/'scripts/register_whole_surf.py')
surf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(surf)


class WholeSurfTests(unittest.TestCase):
    def test_native_sampling_translation(self):
        raw = np.arange(3*50*60, dtype='uint16').reshape(3, 50, 60).astype('uint8')
        he = da.from_array(raw)
        # H&E -> QPI translation (4, 7); QPI origin (14, 17) samples HE (10, 10).
        matrix = np.array([[1., 0, 4], [0, 1., 7], [0, 0, 1.]])
        sampled = surf.sample_he(he, matrix, [14, 17], 16)
        np.testing.assert_array_equal(sampled, raw[:, 10:26, 10:26].transpose(1, 2, 0))

    def test_native_sampling_rotations(self):
        raw = np.arange(3*50*60, dtype='uint16').reshape(3, 50, 60).astype('uint8')
        he = da.from_array(raw)
        for angle in [0, 90, 180, 270]:
            matrix = surf.rotation_map([50, 60], angle)
            sampled = surf.sample_he(he, matrix, [10, 10], 16)
            expected = np.rot90(raw.transpose(1, 2, 0), angle//90)[10:26, 10:26]
            np.testing.assert_array_equal(sampled, expected)

    def test_common_pooling_coordinate_map(self):
        factor = 4
        scale = np.array([[.25, 0, -.375], [0, .25, -.375], [0, 0, 1.]])
        transform = np.array([[1., 0, 3], [0, 1., -2], [0, 0, 1.]])
        original = np.linalg.inv(scale) @ transform @ scale
        np.testing.assert_allclose(original[:2, 2], [12, -8])
        # Mean of original centers 0..3 lies at 1.5 and maps to pooled center 0.
        np.testing.assert_allclose(scale @ [1.5, 1.5, 1], [0, 0, 1])


if __name__ == '__main__':
    unittest.main()
