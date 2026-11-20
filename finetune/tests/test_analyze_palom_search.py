import importlib.util
import ast
from types import SimpleNamespace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/analyze_palom_search.py'
spec = importlib.util.spec_from_file_location('analysis', SCRIPT)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class AnalysisTests(unittest.TestCase):
    def data(self, index, count, total):
        return dict(experiment='search', status='transform_estimated',
                    qpi_path='/inputs/QPI/a.tif', he_path='/inputs/HE/a_HE.tif',
                    small_modality='qpi', crop_size=4096, stride=2048,
                    search_origin_xy=[0, 0], search_shape_yx=[16384, 16384],
                    task_index=index, inliers=count, candidate_matches=total,
                    matrix=[[1, 0, 25], [0, 1, 18], [0, 0, 1]],
                    working_HE_to_QPI=[[1, 0, 3-index], [0, 1, 0], [0, 0, 1]],
                    crop_origins_xy={'qpi': [100, 200], 'he': [500, 600]})

    def test_completed_run_ranking_and_transform(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, output = root/'inputs', root/'out'
            inputs.mkdir()
            output.mkdir()
            for index, count, total in [(0, 10, 10), (1, 40, 80), (2, 40, 50)]:
                task = inputs/f'task_{index}'
                task.mkdir()
                (task/'search_result.json').write_text(json.dumps(self.data(index, count, total)))
            (inputs/'bad_result.json').write_text('{')
            result = subprocess.run([sys.executable, str(SCRIPT), '--input-dir', str(inputs),
                                     '--output-dir', str(output)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            best = json.loads((output/'best_transform.json').read_text())
            self.assertEqual(best['task_index'], 2)
            self.assertEqual(best['ranked_case_count'], 3)
            self.assertEqual(best['original_QPI_to_HE'], [[1, 0, -25], [0, 1, -18], [0, 0, 1]])
            self.assertEqual(best['mapped_center_xy'], [2122.5, 2229.5])
            self.assertEqual(best['movement_rms_margin_pixels'], 1)
            self.assertEqual(len(json.loads((output/'skipped_cases.json').read_text())), 1)

    def test_minimal_movement_ignores_inlier_ranking(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            low_evidence = self.data(0, 3, 100)
            low_evidence['working_HE_to_QPI'] = [[1, 0, 1], [0, 1, 0], [0, 0, 1]]
            high_evidence = self.data(1, 99, 100)
            high_evidence['working_HE_to_QPI'] = [[1, 0, 300], [0, 1, 0], [0, 0, 1]]
            for name, data in [('low', low_evidence), ('high', high_evidence)]:
                (root/f'{name}_result.json').write_text(json.dumps(data))
            cases, _ = analysis.analyze(root)
            self.assertEqual(cases[0]['task_index'], 0)
            self.assertEqual(cases[0]['movement_rms_pixels'], 1)

    def test_movement_metric(self):
        d = self.data(0, 3, 10)
        d['working_HE_to_QPI'] = [[1, 0, 3], [0, 1, 4], [0, 0, 1]]
        self.assertEqual(analysis.movement_score(d)['movement_rms_pixels'], 5)
        self.assertEqual(analysis.movement_score(d)['deformation_rms_pixels'], 0)
        d['working_HE_to_QPI'] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        self.assertEqual(analysis.movement_score(d)['movement_rms_pixels'], 0)
        d['working_HE_to_QPI'] = [[1, 0, 0], [0, .01, 0], [0, 0, 1]]
        self.assertGreater(analysis.movement_score(d)['movement_rms_pixels'], 10000)

    def test_search_geometry_without_image_dependencies(self):
        tree = ast.parse((SCRIPT.parent/'try_palom_size_hypotheses.py').read_text())
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('quarter_turn_map', 'search_windows')]
        namespace = {'np': SimpleNamespace(asarray=lambda value, dtype: value)}
        exec(compile(ast.Module(body=functions, type_ignores=[]), 'geometry', 'exec'), namespace)
        self.assertEqual(len(namespace['search_windows']([33840, 30780], 8192, 1024)), 648)
        self.assertEqual(namespace['search_windows']([33840, 30780], 8192, 1024)[-1],
                         (33840-8192, 30780-8192))
        image = [[y*7+x for x in range(7)] for y in range(5)]
        for degrees in [0, 90, 180, 270]:
            rotated = image
            for _ in range(degrees//90):
                rotated = [list(row) for row in zip(*rotated)][::-1]
            matrix = namespace['quarter_turn_map']([5, 7], degrees)
            for y in range(5):
                for x in range(7):
                    rx, ry = analysis.apply(matrix, [x, y])
                    self.assertEqual(rotated[int(ry)][int(rx)], image[y][x])

    def test_top_ten_rotation_gallery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, output = root/'inputs', root/'out'
            inputs.mkdir()
            output.mkdir()
            for index in range(3):
                task = inputs/f'task_{index}'
                task.mkdir()
                for rotation in [0, 90, 180, 270]:
                    data = self.data(index, 20+rotation//90, 50)
                    data['he_rotation_ccw_degrees'] = rotation
                    data['working_HE_to_QPI'] = [[1, 0, 4-rotation//90], [0, 1, 0], [0, 0, 1]]
                    prefix = f'search_rot{rotation:03d}'
                    (task/f'{prefix}_result.json').write_text(json.dumps(data))
                    for label in ['before', 'after']:
                        (task/f'{prefix}_{label}.jpg').write_bytes(b'saved QC fixture')
            cases, _ = analysis.analyze(inputs)
            self.assertEqual(len(cases), 12)
            self.assertEqual(cases[0]['he_rotation_ccw_degrees'], 270)
            analysis.export_visual_cases(cases[:10], output)
            reports = json.loads((output/'top_cases.json').read_text())
            self.assertEqual(len(reports), 10)
            self.assertEqual(len(list(output.glob('rank_*_after.jpg'))), 10)
            self.assertTrue((output/'top_cases.html').is_file())
            self.assertEqual((output/'rank_01_after.jpg').read_bytes(), b'saved QC fixture')

    def test_before_only_gallery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root/'task', root/'out'
            source.mkdir()
            output.mkdir()
            d = self.data(0, 3, 10)
            d.update(before_qc_file='search_rot000_before.jpg', after_qc_file=None)
            (source/'search_rot000_result.json').write_text(json.dumps(d))
            (source/'search_rot000_before.jpg').write_bytes(b'before checkerboard')
            cases, _ = analysis.analyze(source)
            analysis.export_visual_cases(cases, output)
            self.assertTrue((output/'rank_01_before.jpg').is_file())
            self.assertFalse((output/'rank_01_after.jpg').exists())
            self.assertNotIn('unavailable', (output/'top_cases.html').read_text())

    def test_reverse_modality(self):
        d = self.data(0, 10, 20)
        d['small_modality'] = 'he'
        m = analysis.affine(d['matrix'])
        best = analysis.report_best(dict(data=d, path='example', matrix=m,
                                        inverse=analysis.inverse(m), task_index=0,
                                        inliers=10, candidate_matches=20, inlier_fraction=.5))
        self.assertEqual(best['mapped_center_xy'], [2572.5, 2665.5])

    def test_mixed_sources_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a, b = self.data(0, 10, 20), self.data(1, 20, 40)
            b['qpi_path'] = '/other/q.tif'
            for name, data in [('a', a), ('b', b)]:
                (root/f'{name}_result.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'multiple image pairs'):
                analysis.analyze(root)


if __name__ == '__main__':
    unittest.main()
