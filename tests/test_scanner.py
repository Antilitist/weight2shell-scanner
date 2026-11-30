#!/usr/bin/env python3
"""Run:  python -m unittest discover -s tests -v   (from the repo folder)"""
import csv
import hashlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import make_test_files  # noqa: E402
import scan_model_files as scanner  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


def file_sha(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


class ScannerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='w2s_test_')
        self.models = make_test_files.make_all(os.path.join(self.tmp, 'models'))
        self.out = os.path.join(self.tmp, 'out')
        os.environ.pop('W2S_DISABLE_NUMPY', None)

    def tearDown(self):
        os.environ.pop('W2S_DISABLE_NUMPY', None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_scan(self, *extra):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = scanner.main(['--roots', self.models, '--out', self.out, '--recent-minutes', '0', *extra])
        with open(os.path.join(self.out, 'scan_results.csv'), encoding='utf-8') as f:
            rows = {os.path.basename(r['path']): r for r in csv.DictReader(f)}
        return code, rows, buf.getvalue()

    @unittest.skipUnless(HAVE_NUMPY, 'numpy not installed')
    def test_backdoor_flagged_clean_passes(self):
        code, rows, _ = self.run_scan()
        bad, good = rows['fake_backdoor.safetensors'], rows['clean.safetensors']
        self.assertEqual(bad['status'], 'HIGH')
        self.assertIn('subnormal', bad['flags'])
        self.assertIn('amplifier', bad['flags'])
        self.assertEqual(int(bad['subnormals']), 8 * 16)
        self.assertEqual(int(bad['huge_values']), 16)
        self.assertEqual(good['status'], 'ok')
        self.assertEqual(good['flags'], '')
        self.assertEqual(int(good['subnormals']), 0)
        self.assertEqual(int(good['huge_values']), 0)
        self.assertEqual(code, 2)

    def test_pickle_audit(self):
        _, rows, _ = self.run_scan()
        self.assertEqual(rows['evil.pkl']['status'], 'HIGH')
        self.assertIn('os.system', rows['evil.pkl']['flags'])
        self.assertEqual(rows['clean.pkl']['status'], 'ok')

    def test_no_numpy_fallback(self):
        os.environ['W2S_DISABLE_NUMPY'] = '1'
        _, rows, out = self.run_scan()
        self.assertIn('numpy not found', out)
        # header checks still pass both files; weight scan did not run
        self.assertEqual(rows['clean.safetensors']['status'], 'ok')
        self.assertEqual(rows['fake_backdoor.safetensors']['subnormals'], '')
        # pickle audit still works without numpy
        self.assertEqual(rows['evil.pkl']['status'], 'HIGH')

    def test_clean_only_exit_zero(self):
        clean = os.path.join(self.models, 'clean.safetensors')
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = scanner.main(['--files', clean, '--out', self.out, '--recent-minutes', '0'])
        self.assertEqual(code, 0)

    def test_known_hashes(self):
        clean = os.path.join(self.models, 'clean.safetensors')
        h = file_sha(clean)
        kh = os.path.join(self.tmp, 'known.csv')
        with open(kh, 'w') as f:
            f.write('# sha256,source\n' + h + ',official test page\n')
        _, rows, _ = self.run_scan('--known-hashes', kh)
        self.assertEqual(rows['clean.safetensors']['status'], 'hash-match')
        self.assertEqual(rows['clean.safetensors']['sha256'], h)
        if HAVE_NUMPY:  # a flagged file never gets cleared by a hash
            self.assertEqual(rows['fake_backdoor.safetensors']['status'], 'HIGH')

    def test_truncated_header_flagged(self):
        src = os.path.join(self.models, 'clean.safetensors')
        data = read_bytes(src)
        with open(os.path.join(self.models, 'cut.safetensors'), 'wb') as f:
            f.write(data[:-10])
        _, rows, _ = self.run_scan()
        self.assertIn('INCOMPLETE', rows['cut.safetensors']['flags'])
        self.assertEqual(rows['cut.safetensors']['status'], 'review')

    def test_scanner_is_read_only(self):
        before = {n: file_sha(os.path.join(self.models, n))
                  for n in os.listdir(self.models)}
        self.run_scan()
        after = {n: file_sha(os.path.join(self.models, n))
                 for n in os.listdir(self.models)}
        self.assertEqual(before, after)


if __name__ == '__main__':
    unittest.main(verbosity=2)
