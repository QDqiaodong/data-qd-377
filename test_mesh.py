from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from mesh import Mesh, MeshError, RegionConflict, export_region, load
from sample import FACES, VERTICES, scan

PROJECT = Path(__file__).resolve().parent


class ShortBody(BytesIO):
    def read(self, count=-1):
        return super().read(min(2, count))


class ForwardOnly:
    """A source that cannot rewind and always hands out short reads."""

    def __init__(self, data, chunk=3):
        self._buf = BytesIO(data)
        self._chunk = chunk

    def read(self, size=-1):
        if size is None or size < 0:
            pieces = []
            while True:
                part = self._buf.read(self._chunk)
                if not part:
                    return b''.join(pieces)
                pieces.append(part)
        return self._buf.read(min(size, self._chunk))

    def readline(self, size=-1):
        return self._buf.readline(size)

    def seek(self, *args):
        raise AssertionError('source must not be rewound')

    def tell(self):
        raise AssertionError('source position must not be inspected')


def build_ply(order, vertices, faces):
    byte_order = 'little' if order == '<' else 'big'
    header = (
        'ply\n'
        f'format binary_{byte_order}_endian 1.0\n'
        f'element vertex {len(vertices)}\n'
        'property float x\n'
        'property float y\n'
        'property float z\n'
        f'element face {len(faces)}\n'
        'property list uchar int vertex_indices\n'
        'end_header\n'
    ).encode('ascii')
    body = b''.join(struct.pack(order + 'fff', *v) for v in vertices)
    body += b''.join(struct.pack(order + 'Biii', 3, *f) for f in faces)
    return header + body


def two_region_scan(order='>', *, bridge=False, corrupt=None):
    """Left region on vertices 5..8; right region shares only vertex 5.

    Right side has many faces all sharing the same edge (5, 9).  When bridge
    is true the last right face is replaced by a face that joins the regions
    through edges present on both sides.  corrupt may be 'badref' or
    'truncated' to append / cause an input error after the bridge face.
    """
    vertices = [(float(i), 0.0, 0.0) for i in range(20)]
    left = [(5, 6, 7), (8, 5, 7)]          # share edge (5, 7)
    right = [(5, 9, 10 + k) for k in range(8)]  # many faces share edge (5, 9)
    if bridge:
        right[-1] = (5, 8, 9)               # edges (5,8) left, (5,9) right
    faces = left + right
    raw = build_ply(order, vertices, faces)
    if corrupt == 'badref':
        raw += struct.pack(order + 'Biii', 3, 0, 1, 999)
    elif corrupt == 'truncated':
        raw += struct.pack(order + 'Biii', 3, 0, 1, 2)[:-2]
    return raw, left, right


class ImportTests(unittest.TestCase):
    def test_both_endiannesses_and_short_body_reads(self):
        for order in ('<', '>'):
            self.assertEqual(load(ShortBody(scan(order))), Mesh(VERTICES, FACES))

    def test_invalid_geometry(self):
        for raw, reason in ((scan(face=(0, 2, 4)), 'face 1 has invalid'),
                            (scan(face=(0, 0, 2)), 'face 1 has invalid'),
                            (scan(degree=4), 'not a triangle'),
                            (scan(first_x=float('inf')), 'non-finite')):
            with self.subTest(reason=reason), self.assertRaisesRegex(MeshError, reason):
                load(BytesIO(raw))

    def test_incomplete_and_excessive_inputs(self):
        data = scan()
        for raw, reason in ((data[:-1], 'truncated'), (data + b'x', 'trailing'),
                            (data.replace(b'element vertex 4', b'element vertex 100001'), 'count exceeds'),
                            (b'ply\ncomment ' + b'x' * 5000, 'header budget')):
            with self.subTest(reason=reason), self.assertRaisesRegex(MeshError, reason):
                load(BytesIO(raw))


class RegionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.destination = Path(self.tmp.name) / 'region.ply'

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_out_of_range(self):
        raw, _, _ = two_region_scan()
        for bad in (-1, 10, 100):
            with self.subTest(bad=bad):
                with self.assertRaises(MeshError):
                    export_region(ForwardOnly(raw), self.destination, bad)
        with self.assertRaises(MeshError):
            export_region(ForwardOnly(raw), self.destination, 0, exclude_face=10)
        self.assertFalse(self.destination.exists())

    def test_empty_region_output_shape(self):
        # One face plus an unreferenced vertex: the vertex must be dropped.
        raw = build_ply('>', [(0., 0., 0.), (1., 0., 0.), (2., 0., 0.), (9., 9., 9.)],
                        [(0, 1, 2)])
        self.assertIsNone(export_region(ForwardOnly(raw), self.destination, 0))
        with self.destination.open('rb') as handle:
            result = load(handle)
        self.assertEqual(result, Mesh(((0., 0., 0.), (1., 0., 0.), (2., 0., 0.)),
                                      ((0, 1, 2),)))
        self.assertIn(b'element vertex 3', self.destination.read_bytes())

    def test_destination_need_not_exist_before_success(self):
        raw, _, _ = two_region_scan()
        target = Path(self.tmp.name) / 'nested' / 'fresh.ply'
        # Parent directory is guaranteed to exist by the contract; create it.
        target.parent.mkdir()
        self.assertFalse(target.exists())
        export_region(ForwardOnly(raw), target, 0)
        with target.open('rb') as handle:
            self.assertEqual(len(load(handle).faces), 2)

    def test_region_is_edge_connectivity_with_compact_renumbering(self):
        raw, left, right = two_region_scan()
        # Seed inside the left region; right side only touches vertex 5.
        self.assertIsNone(export_region(ForwardOnly(raw), self.destination, 0))
        with self.destination.open('rb') as handle:
            result = load(handle)
        # Kept vertices are 5,6,7,8 in source order, renumbered to 0..3.
        self.assertEqual(result.vertices,
                         tuple((float(i), 0.0, 0.0) for i in (5, 6, 7, 8)))
        self.assertEqual(result.faces, ((0, 1, 2), (3, 0, 2)))
        # The output is little endian regardless of the big-endian source.
        self.assertIn(b'format binary_little_endian 1.0', self.destination.read_bytes()[:64])

        # A right-side seed delivers all faces sharing edge (5, 9), and the
        # exclude seed may legally live in another region.
        export_region(ForwardOnly(raw), self.destination, 2, exclude_face=0)
        with self.destination.open('rb') as handle:
            result = load(handle)
        self.assertEqual(len(result.faces), len(right))
        self.assertEqual(len(result.vertices), 10)   # 5, 9, 10..17
        remap = {5: 0, 9: 1}
        for k in range(8):
            remap[10 + k] = 2 + k
        remapped = tuple(tuple(remap[i] for i in f) for f in right)
        self.assertEqual(result.faces, remapped)

    def test_three_faces_sharing_one_edge_are_connected(self):
        vertices = [(float(i), 0.0, 0.0) for i in range(5)]
        faces = [(0, 1, 2), (0, 3, 1), (1, 4, 0)]  # all share edge (0, 1)
        raw = build_ply('>', vertices, faces)
        export_region(ForwardOnly(raw), self.destination, 0)
        with self.destination.open('rb') as handle:
            self.assertEqual(len(load(handle).faces), 3)

    def test_single_shared_vertex_is_not_a_connection(self):
        vertices = [(float(i), 0.0, 0.0) for i in range(6)]
        faces = [(0, 1, 2), (0, 3, 4)]              # only vertex 0 is common
        raw = build_ply('<', vertices, faces)
        export_region(ForwardOnly(raw), self.destination, 1)
        with self.destination.open('rb') as handle:
            result = load(handle)
        self.assertEqual(result.faces, ((0, 1, 2),))

    def test_exclude_conflict_is_rejected(self):
        raw, _, _ = two_region_scan(bridge=True)
        with self.assertRaises(RegionConflict):
            export_region(ForwardOnly(raw), self.destination, 2, exclude_face=0)
        self.assertFalse(self.destination.exists())

    def test_input_error_takes_precedence_over_conflict(self):
        for kind in ('badref', 'truncated'):
            raw, _, _ = two_region_scan(bridge=True, corrupt=kind)
            with self.subTest(kind=kind):
                with self.assertRaises(MeshError) as caught:
                    export_region(ForwardOnly(raw), self.destination, 2, exclude_face=0)
                self.assertNotIsInstance(caught.exception, RegionConflict)
                self.assertFalse(self.destination.exists())

    def test_full_input_validation_even_outside_region(self):
        good, _, _ = two_region_scan()
        cases = {
            'trailing': good + b'x',
            'truncated mesh body': good[:-1],
            'face 9 has invalid vertex references': _replace_last_face(good, (0, 1, 999)),
            'face 9 is not a triangle': _replace_last_face_degree(good),
        }
        for reason, raw in cases.items():
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(MeshError, reason):
                    export_region(ForwardOnly(raw), self.destination, 0)

    def test_old_artifact_survives_both_rejection_kinds(self):
        good, _, _ = two_region_scan()
        export_region(ForwardOnly(good), self.destination, 0)
        old_bytes = self.destination.read_bytes()

        bridge, _, _ = two_region_scan(bridge=True)
        with self.assertRaises(RegionConflict):
            export_region(ForwardOnly(bridge), self.destination, 2, exclude_face=0)
        self.assertEqual(self.destination.read_bytes(), old_bytes)

        corrupt, _, _ = two_region_scan(bridge=True, corrupt='badref')
        with self.assertRaises(MeshError):
            export_region(ForwardOnly(corrupt), self.destination, 2, exclude_face=0)
        self.assertEqual(self.destination.read_bytes(), old_bytes)

        # The same process can still deliver another legal scan afterwards.
        export_region(ForwardOnly(good), self.destination, 2)
        with self.destination.open('rb') as handle:
            self.assertEqual(len(load(handle).faces), 8)

    def test_write_failure_leaves_old_artifact(self):
        good, _, _ = two_region_scan()
        export_region(ForwardOnly(good), self.destination, 0)
        old_bytes = self.destination.read_bytes()
        missing = Path(self.tmp.name) / 'no-such-dir' / 'region.ply'
        with self.assertRaises(FileNotFoundError):
            export_region(ForwardOnly(good), missing, 0)
        self.assertEqual(self.destination.read_bytes(), old_bytes)

    def test_concurrent_reader_never_sees_a_partial_file(self):
        import threading

        good, _, _ = two_region_scan()
        export_region(ForwardOnly(good), self.destination, 0)
        old_bytes = self.destination.read_bytes()
        # A large scan keeps the write window open long enough for the reader
        # thread to observe both complete states, not a partially written one.
        n = 20_000
        big_vertices = [(float(i), 1.0, 2.0) for i in range(n + 2)]
        big_faces = [(i, (i + 1) % n, n + (i % 2)) for i in range(n)]
        big_raw = build_ply('>', big_vertices, big_faces)
        expected = Path(self.tmp.name) / 'expected.ply'
        export_region(ForwardOnly(big_raw), expected, 0)
        new_bytes = expected.read_bytes()
        self.assertNotEqual(old_bytes, new_bytes)

        observations = []
        stop = threading.Event()

        def reader():
            while not stop.is_set():
                data = self.destination.read_bytes()
                observations.append(data)
                # The invariant under test: never a truncated/partial file.
                self.assertIn(data, (old_bytes, new_bytes))

        thread = threading.Thread(target=reader)
        thread.start()
        export_region(ForwardOnly(big_raw), self.destination, 0)
        stop.set()
        thread.join()
        self.assertEqual(self.destination.read_bytes(), new_bytes)
        self.assertIn(old_bytes, observations)
        self.assertIn(new_bytes, observations)
        # No sibling staging files are left behind.
        leftovers = [p.name for p in Path(self.tmp.name).iterdir()
                     if p.name.startswith('.region-')]
        self.assertEqual(leftovers, [])

    def test_near_limit_export_stays_in_memory_budget(self):
        driver = PROJECT / '_rss_driver.py'
        proc = subprocess.run(
            [sys.executable, '-I', '-c', driver.read_text(), str(PROJECT), self.tmp.name],
            capture_output=True, text=True, timeout=300)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertLessEqual(report['rss_delta_kib'], 14 * 1024, report)
        self.assertEqual(report['faces'], 100_000)
        self.assertEqual(report['vertices'], 100_000)
        # The delivered file reloads exactly and remains little endian.
        self.assertTrue(report['reload_ok'])


def _replace_last_face(raw, triangle):
    # Rebuild via header parse is overkill: the fixture ends in a face record.
    return raw[:-13] + struct.pack('>Biii', 3, *triangle)


def _replace_last_face_degree(raw):
    return raw[:-13] + struct.pack('>Biii', 4, 5, 9, 10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
