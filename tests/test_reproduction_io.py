"""CPU-only regression tests for portable input alignment, not model accuracy."""
import json
import pickle
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from artifact_paths import cifar_image_paths, rebase_clothing_paths, clothing_image_path


class PathTests(unittest.TestCase):
    def test_numeric_order_and_missing_row(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for i in range(12):
                (root / f'{i}.png').touch()
            self.assertEqual([Path(x).stem for x in cifar_image_paths(root)], [str(i) for i in range(12)])
            (root / '4.png').unlink()
            with self.assertRaises(ValueError):
                cifar_image_paths(root)

    def test_duplicate_index_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / '0.png').touch()
            (root / '00.jpg').touch()
            with self.assertRaises(ValueError):
                cifar_image_paths(root)

    def test_clothing_official_and_flat_layouts(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / 'images' / '0').mkdir(parents=True)
            (root / 'images' / '0' / 'a.jpg').touch()
            paths = rebase_clothing_paths(['/old/images/0/a.jpg'], root)
            self.assertEqual(paths, [str(root / 'images' / '0' / 'a.jpg')])
            self.assertEqual(paths, rebase_clothing_paths(['/old/0/a.jpg'], root, '/old'))
            with self.assertRaises(ValueError):
                rebase_clothing_paths(['/unknown/a.jpg'], root)

    def test_cifar_png_export_preserves_pixels_and_row_order(self):
        import numpy as np
        from PIL import Image
        from extract_cifar_images import extract_cifar_to_images
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            data = np.arange(2 * 3 * 32 * 32, dtype=np.uint8).reshape(2, -1)
            with (root / 'train').open('wb') as f:
                pickle.dump({'data': data, 'fine_labels': [0, 1]}, f)
            extract_cifar_to_images('cifar100', str(root), str(root / 'out'))
            for i, name in enumerate(cifar_image_paths(root / 'out')):
                actual = np.asarray(Image.open(name))
                expected = data[i].reshape(3, 32, 32).transpose(1, 2, 0)
                np.testing.assert_array_equal(actual, expected)


class WorkspaceTests(unittest.TestCase):
    def test_relocation_preserves_sources_binary_bytes_and_row_order(self):
        import hashlib
        from tools.prepare_workspace import prepare_workspace
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            repo, archive, output = root / 'repo', root / 'archive', root / 'runtime'
            sources = repo / 'reproduction' / 'legacy' / 'revision'
            sources.mkdir(parents=True)
            (archive / 'project').mkdir(parents=True)
            source = sources / 'runner.py'
            original = "CACHE='/home/zfj/projects/paper1/TNDC-main/revision4_20261013/cache.pth'\nDATA='/mnt/zfj/dataset/cifar-100-python'\n"
            source.write_text(original, encoding='utf8')
            binary = archive / 'project' / 'features.pth'
            binary.write_bytes(b'\x00\xff/home/zfj/dataset/unchanged')
            ordered = archive / 'project' / 'ordered.json'
            rows = ['/home/zfj/dataset/images/10.jpg', '/home/zfj/dataset/images/2.jpg', '/home/zfj/dataset/images/0.jpg']
            ordered.write_text(json.dumps(rows), encoding='utf8')
            def hashes(tree):
                return {str(p.relative_to(tree)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in tree.rglob('*') if p.is_file()}
            before_repo, before_archive = hashes(repo), hashes(archive)
            result = prepare_workspace(repo, archive, root / 'data', root / 'models', output)
            self.assertEqual(hashes(repo), before_repo)
            self.assertEqual(hashes(archive), before_archive)
            self.assertEqual((output / 'project' / 'features.pth').read_bytes(), binary.read_bytes())
            remapped = json.loads((output / 'project' / 'ordered.json').read_text())
            self.assertEqual([Path(x).name for x in remapped], ['10.jpg', '2.jpg', '0.jpg'])
            self.assertEqual(remapped, [(root / 'data' / 'images' / name).as_posix() for name in ['10.jpg', '2.jpg', '0.jpg']])
            runner = (output / 'revision' / 'runner.py').read_text()
            self.assertIn((output / 'project' / 'revision4_20261013' / 'cache.pth').as_posix(), runner)
            self.assertEqual((output / 'revision').resolve(), output / 'project' / 'revision4_20261013')
            self.assertEqual(Path(result['revision_directory']).parent, output / 'project')
            self.assertIn((root / 'data' / 'cifar-100-python').as_posix(), runner)
            with self.assertRaises(ValueError):
                prepare_workspace(repo, archive, root / 'data', root / 'models', output)
            with self.assertRaises(ValueError):
                prepare_workspace(repo, archive, root / 'data', root / 'models', archive / 'nested')

    def test_rebase_feature_metadata_preserves_order_and_tensor_identity(self):
        from tools.prepare_workspace import rebase_path_values
        sentinel = object()
        original = {'features': sentinel, 'image_paths': ['/old/2.jpg', '/old/0.jpg'],
                    'meta': {'root': '/old'}, 'clean_labels': (2, 0)}
        mapped, count = rebase_path_values(original, lambda s: s.replace('/old', '/new'))
        self.assertEqual(count, 3)
        self.assertIs(mapped['features'], sentinel)
        self.assertEqual(mapped['image_paths'], ['/new/2.jpg', '/new/0.jpg'])
        self.assertEqual(original['image_paths'], ['/old/2.jpg', '/old/0.jpg'])
        self.assertEqual(original['meta']['root'], '/old')
        self.assertEqual(mapped['clean_labels'], (2, 0))

    def test_json_and_feature_clothing_paths_resolve_identically(self):
        from tools.prepare_workspace import rebase_path_values
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            image = root / 'clothing1M' / 'images' / '0' / 'a.jpg'
            image.parent.mkdir(parents=True)
            image.touch()
            replace = lambda s: s.replace('/old/data', root.as_posix())
            original = {'image_paths': ['/old/data/clothing1M/0/a.jpg']}
            manifest, _ = rebase_path_values(json.loads(json.dumps(original)), replace)
            feature_metadata, _ = rebase_path_values(original, replace)
            self.assertEqual(manifest['image_paths'], [image.as_posix()])
            self.assertEqual(manifest['image_paths'], feature_metadata['image_paths'])


class GPUResourceGuardTests(unittest.TestCase):
    def test_explicit_gpu_zero_with_existing_users_and_reserve(self):
        from tools.runtime_gpu_guard import check_resources
        gpus = [dict(index=0, uuid='GPU-0', total_mib=24576, used_mib=4000, free_mib=20576, utilization=30)]
        processes = [dict(uid=12, owner='another_user', used_mib=2000), dict(uid=34, owner='me', used_mib=2000)]
        record = check_resources(gpus, processes, 0, 34, 10000, 12)
        self.assertEqual(record['selected']['index'], 0)
        self.assertEqual(record['own_usage_mib'], 2000)
        with self.assertRaises(RuntimeError):
            check_resources(gpus, processes, 0, 34, 19000, 12)
        with self.assertRaises(RuntimeError):
            check_resources(gpus, processes, 7, 34, 10000, 12)

    def test_daytime_aggregate_and_unknown_owner(self):
        from tools.runtime_gpu_guard import check_resources
        gpus = [dict(index=0, uuid='GPU-0', total_mib=24576, free_mib=24000)]
        processes = [dict(uid=34, used_mib=45000)]
        with self.assertRaises(RuntimeError):
            check_resources(gpus, processes, 0, 34, 5000, 12)
        check_resources(gpus, processes, 0, 34, 5000, 23)
        with self.assertRaises(RuntimeError):
            check_resources(gpus, [dict(uid=None, used_mib=2)], 0, 34, 5000, 23)

    def test_query_only_uses_mock_nvidia_smi_and_process_owners(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from tools.runtime_gpu_guard import query_resources
        responses = ['0, GPU-0, 24576, 4000, 20576, 30\n', 'GPU-0, 123, 2000\n']
        fake_pwd = SimpleNamespace(getpwuid=lambda uid: SimpleNamespace(pw_name='researcher'))
        with patch.dict(sys.modules, {'pwd': fake_pwd}), patch('tools.runtime_gpu_guard.subprocess.check_output', side_effect=responses) as query, patch('pathlib.Path.stat', return_value=SimpleNamespace(st_uid=34)):
            gpus, processes = query_resources()
        self.assertEqual(query.call_count, 2)
        self.assertEqual(processes[0]['owner'], 'researcher')
        self.assertEqual(processes[0]['uid'], 34)
        self.assertEqual(gpus[0]['index'], 0)


if __name__ == '__main__':
    unittest.main()
