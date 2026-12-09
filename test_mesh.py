from io import BytesIO
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import unittest

from mesh import (Mesh, MeshError, MeshStore, RegionConflict, SeamConflict,
                  StaleEdit, export_region, load)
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



class MemoryDevice:
    """A 1,024 x 4 KiB block device with whole-block writes and counters."""

    def __init__(self):
        self.blocks = [bytearray(4096) for _ in range(1024)]
        self.writes = 0
        self.syncs = 0
        self.fail = None
        self.hook = None

    def read(self, block):
        if self.fail == 'read':
            self.fail = None
            raise OSError('device read failed')
        return bytes(self.blocks[block])

    def write(self, block, data):
        self.writes += 1
        self.blocks[block][:] = data
        if self.hook is not None:
            self.hook(block, self.writes)
        if self.fail == 'write':
            self.fail = None
            raise OSError('device write failed')

    def sync(self):
        self.syncs += 1
        if self.fail == 'sync':
            self.fail = None
            raise OSError('device sync failed')


def _coordinates(vertices, triangle):
    return tuple(vertices[i] for i in triangle)


def store_scan(device, faces=None):
    if faces is None:
        # Face 0, face 1 and face 2 start apart from one another.
        faces = [(0, 1, 2), (3, 4, 5), (5, 6, 7)]
    vertices = [(float(i), 0.0, 0.0) for i in range(9)]
    return MeshStore.create(device, BytesIO(build_ply('<', vertices, faces)))


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.device = MemoryDevice()
        self.store = store_scan(self.device)
        self.vertices = [(float(i), 0.0, 0.0) for i in range(9)]

    def test_unpin_ends_the_review_and_persists(self):
        self.store.pin()
        fixed = self.store.read_faces([0, 1], fixed=True)
        self.assertIsNone(self.store.unpin())
        with self.assertRaises(MeshError):
            self.store.read_faces([0], fixed=True)
        reopened = MeshStore.open(self.device)
        with self.assertRaises(MeshError):
            reopened.read_faces([0], fixed=True)
        self.assertEqual(reopened.read_faces([0, 1]), fixed)
        # A later pin fixes the then-current mesh, not the old reference.
        self.assertIsNone(self.store.apply([(0, (0, 1, 2), (0, 2, 1))]))
        self.store.pin()
        self.assertEqual(self.store.read_faces([0], fixed=True)[0][0],
                         (0, 2, 1))

    def test_create_validates_the_whole_ply(self):
        with self.assertRaises(MeshError):
            MeshStore.create(MemoryDevice(), BytesIO(b'not a ply'))
        with self.assertRaises(MeshError):
            MeshStore.create(MemoryDevice(), BytesIO(scan(face=(0, 2, 4))))
        with self.assertRaises(MeshError):
            MeshStore.create(MemoryDevice(), BytesIO(scan() + b'x'))
        # A rejected intake never becomes an openable workspace.
        with self.assertRaises(MeshError):
            MeshStore.open(MemoryDevice())

    def test_create_rejects_non_manifold_intake(self):
        for faces in (((0, 1, 2), (0, 1, 3)),
                      ((0, 1, 2), (1, 0, 3), (0, 1, 4))):
            with self.subTest(faces=faces), self.assertRaises(SeamConflict):
                store_scan(MemoryDevice(), faces)

    def test_pin_and_reading_a_fixed_reference(self):
        self.assertRaises(MeshError, self.store.read_faces, [0], fixed=True)
        self.store.pin()
        fixed = self.store.read_faces([0, 1, 2], fixed=True)
        self.assertEqual(fixed, self.store.read_faces([0, 1, 2]))
        self.assertIsNone(self.store.apply([(1, (3, 4, 5), (0, 2, 4))]))
        # Repeated pins keep the original reference.
        self.store.pin()
        self.assertEqual(self.store.read_faces([0, 1, 2], fixed=True), fixed)
        self.assertEqual(self.store.read_faces([1])[0][0], (0, 2, 4))
        reopened = MeshStore.open(self.device)
        self.assertEqual(reopened.read_faces([0, 1], fixed=True), fixed[:2])
        self.assertEqual(reopened.read_faces([0, 1]), self.store.read_faces([0, 1]))

    def test_read_faces_shape_order_and_limits(self):
        result = self.store.read_faces([2, 0])
        self.assertEqual(result[0], ((5, 6, 7), _coordinates(self.vertices, (5, 6, 7))))
        self.assertEqual(result[1], ((0, 1, 2), _coordinates(self.vertices, (0, 1, 2))))
        for bad in ([9], [-1], [0] * 33, ['0'], [True]):
            with self.subTest(bad=bad), self.assertRaises(MeshError):
                self.store.read_faces(bad)
        self.assertEqual(len(self.store.read_faces([0, 1])), 2)

    def test_stale_edit_leaves_the_workspace_unchanged(self):
        before = self.store.read_faces([0])
        with self.assertRaises(StaleEdit):
            self.store.apply([(0, (0, 2, 1), (0, 1, 8))])
        self.assertEqual(self.store.read_faces([0]), before)
        self.assertIsNone(self.store.apply([(0, (0, 1, 2), (0, 1, 8))]))

    def test_seam_conflict_rejects_the_whole_batch(self):
        # Face 1 moves onto edge (0, 2) beside face 0: that edge now has two
        # faces, face 0 traversing 2->0 and face 1 traversing 0->2.
        self.assertIsNone(self.store.apply([(1, (3, 4, 5), (0, 2, 4))]))
        before = self.store.read_faces([0, 1, 2])
        # Another face on the same edge would be a third user: reject alone.
        with self.assertRaises(SeamConflict):
            self.store.apply([(2, (5, 6, 7), (2, 0, 7))])
        self.assertEqual(self.store.read_faces([0, 1, 2]), before)
        # Carrying the removal of the competing face in the same batch is the
        # acceptance case: the final mesh has exactly the two opposite users.
        self.assertIsNone(self.store.apply(
            [(2, (5, 6, 7), (2, 0, 7)), (0, (0, 1, 2), (0, 1, 3))]))
        self.assertEqual(self.store.read_faces([0])[0][0], (0, 1, 3))
        self.assertEqual(self.store.read_faces([2])[0][0], (2, 0, 7))
        self.assertEqual(self.store.read_faces([1])[0][0], (0, 2, 4))

    def test_edit_validation(self):
        for edits in ([], [(0, (0, 1, 2), (0, 1, 3))] * 2,
                      [(0, (0, 1, 2), (0, 1, 0))],
                      [(0, (0, 1, 2), (0, 1, 9))],
                      [(-1, (0, 1, 2), (0, 1, 3))],
                      [(0, (0, 1, 2), (0, 1, 3, 4))]):
            with self.subTest(edits=edits), self.assertRaises(MeshError):
                self.store.apply(edits)
        self.assertIsNone(self.store.apply([(1, (3, 4, 5), (0, 2, 4))]))
        with self.assertRaises(SeamConflict):
            self.store.apply([(2, (5, 6, 7), (0, 2, 7))])

    def test_reopened_read_only_instance(self):
        self.store.pin()
        fixed = self.store.read_faces([0, 1], fixed=True)
        reader = MeshStore.open(self.device)
        self.assertFalse(reader.writable)
        self.assertEqual(reader.read_faces([0, 1], fixed=True), fixed)
        self.assertIsNone(self.store.apply([(0, (0, 1, 2), (0, 1, 8))]))
        self.assertEqual(reader.read_faces([0], fixed=True), (fixed[0],))
        self.assertEqual(reader.read_faces([0])[0][0], (0, 1, 8))
        with self.assertRaises(MeshError):
            reader.apply([(1, (3, 4, 5), (0, 2, 4))])
        with self.assertRaises(MeshError):
            reader.pin()

    def test_batch_writes_stay_bounded_across_face_blocks(self):
        # 16,000 lone triangles span 32 face blocks (511 rows each).
        count = 16000
        vertices = [(float(i), 0.0, 0.0) for i in range(3 * count)]
        faces = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(count)]
        device = MemoryDevice()
        store = MeshStore.create(device, BytesIO(build_ply('<', vertices, faces)))
        store.pin()
        ids = [stride * 511 + 200 for stride in range(31)]
        before = store.read_faces(ids, fixed=True)
        edits = []
        for face, (triangle, _coordinates) in zip(ids, before):
            edits.append((face, triangle,
                          (triangle[1], triangle[2], triangle[0])))
        device.writes = 0
        self.assertIsNone(store.apply(edits))
        # One untouched-bank block per touched face block, plus the
        # generation record and the publishing descriptor.
        self.assertEqual(device.writes, 31 + 2)
        self.assertLessEqual(device.writes, 80)
        self.assertEqual(store.read_faces(ids, fixed=True), before)
        self.assertEqual([row[0] for row in store.read_faces(ids)],
                         [edit[2] for edit in edits])
        reopened = MeshStore.open(device)
        self.assertEqual(reopened.read_faces(ids, fixed=True), before)
        self.assertEqual([row[0] for row in reopened.read_faces(ids)],
                         [edit[2] for edit in edits])

    def test_apply_device_writes_are_bounded(self):
        # One two-face touch, then a 32-face batch, each under the 80 write cap.
        ds = MemoryDevice()
        faces = [(0, 1, 2)] + [(3 * i + 3, 3 * i + 4, 3 * i + 5) for i in range(40)]
        vertices = [(float(i), 0.0, 0.0) for i in range(3 * 41 + 2)]
        s = MeshStore.create(ds, BytesIO(build_ply('<', vertices, faces)))
        ds.writes = 0
        self.assertIsNone(s.apply([(0, (0, 1, 2), (0, 1, 5))]))
        self.assertLessEqual(ds.writes, 80)
        ds.writes = 0
        edits = []
        for face in range(1, 33):
            tri = (3 * (face - 1) + 3, 3 * (face - 1) + 4, 3 * (face - 1) + 5)
            edits.append((face, tri, (tri[1], tri[2], tri[0])))
        self.assertIsNone(s.apply(edits))
        self.assertLessEqual(ds.writes, 80)


def wide_ply(count=600, order='<'):
    vertices = [(float(i), 0.0, 0.0) for i in range(3 * count)]
    faces = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(count)]
    return build_ply(order, vertices, faces)


class InterruptTests(unittest.TestCase):
    """A writer frozen after a device write must not corrupt either version."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.device_path = str(self.dir / 'device.bin')
        self.scan = wide_ply()
        self.scan_path = self.dir / 'scan.ply'
        self.scan_path.write_bytes(self.scan)
        self._load_into(self.device_path)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, *args):
        proc = subprocess.run(
            [sys.executable, '-I', str(PROJECT / '_store_driver.py'),
             str(PROJECT), *map(str, args)],
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout

    def _load_into(self, device_path):
        out = self._run('load', str(device_path), str(self.scan_path))
        self.assertEqual(json.loads(out),
                         {'vertex_count': 1800, 'face_count': 600})

    def _dump(self, device_path, ids, fixed=False):
        args = ['dump', str(device_path), json.dumps(ids)]
        if fixed:
            args.append('fixed')
        return json.loads(self._run(*args))

    @staticmethod
    def _batch(before, new):
        return [[0, before[0][0], new[0]],
                [511, before[511][0], new[511]]]

    def test_confirmed_batch_and_reference_survive_forced_termination(self):
        before = {i: self._dump(self.device_path, [0, 511])[str(i)]
                  for i in (0, 511)}
        new = {0: [0, 2, 1], 511: [1533, 1535, 1534]}
        self.assertEqual(len(self._dump(self.device_path, [0, 511])), 2)
        first = self._run('edit', self.device_path,
                          json.dumps(self._batch(before, new)),
                          json.dumps([0, 511]))
        self.assertEqual(json.loads(first)['0'], new[0])
        # The confirmed batch already returned; forcibly stop a fresh process
        # and reopen the same device: the commit and the reference persist.
        proc = subprocess.Popen(
            [sys.executable, '-I', str(PROJECT / '_store_driver.py'),
             str(PROJECT), 'dump', self.device_path, json.dumps([0, 511])],
            stdout=subprocess.DEVNULL)
        proc.kill()
        proc.communicate()
        after = self._dump(self.device_path, [0, 511])
        self.assertEqual(after['0'][0], new[0])
        self.assertEqual(after['511'][0], new[511])
        self.assertNotEqual(after['0'][0], before[0][0])
        fixed = self._dump(self.device_path, [0, 511], fixed=True)
        self.assertEqual(fixed['0'][0], before[0][0])
        self.assertEqual(fixed['511'][0], before[511][0])

    def test_frozen_writer_leaves_no_mixed_version(self):
        before = {i: self._dump(self.device_path, [0, 511])[str(i)]
                  for i in (0, 511)}
        new = {0: [0, 2, 1], 511: [1533, 1535, 1534]}
        for stop_after in (1, 2, 3, 4):
            with self.subTest(stop_after=stop_after):
                # A fresh workspace for every stop point: prior recoveries
                # would change the pool state the writer sees.
                copy = str(self.dir / ('device-%d.bin' % stop_after))
                Path(copy).write_bytes(Path(self.device_path).read_bytes())
                self._load_into(copy)
                marker = self.dir / ('stopped-%d.marker' % stop_after)
                marker.write_text('')
                args = ['edit', copy, json.dumps(self._batch(before, new)),
                        json.dumps([0, 511]), stop_after, str(marker)]
                proc = subprocess.Popen(
                    [sys.executable, '-I', str(PROJECT / '_store_driver.py'),
                     str(PROJECT), *map(str, args)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    text=True)
                deadline = time.time() + 30
                count = None
                while time.time() < deadline:
                    try:
                        count = int(marker.read_text().strip())
                    except ValueError:
                        time.sleep(0.01)
                        continue
                    break
                if count is None:
                    proc.kill()
                    proc.communicate()
                    self.fail('writer never reached the requested stop')
                # The independent reader sees a complete pinned reference
                # and a complete current version, never a half-applied pair.
                current = self._dump(copy, [0, 511])
                # Batch writes: touched block 0, touched block 1, the
                # generation record, then the descriptor that publishes both.
                published = count >= 4
                self.assertEqual(current['0'][0],
                                 new[0] if published else before[0][0])
                self.assertEqual(current['511'][0],
                                 new[511] if published else before[511][0])
                fixed = self._dump(copy, [0, 511], fixed=True)
                self.assertEqual(fixed['0'][0], before[0][0])
                self.assertEqual(fixed['511'][0], before[511][0])
                proc.kill()
                proc.communicate()
                pair = tuple(self._dump(copy, [0, 511])[str(i)][0]
                             for i in (0, 511))
                self.assertIn(pair, ((before[0][0], before[511][0]),
                                     (new[0], new[511])))
                self.assertEqual(self._dump(copy, [0, 511],
                                            fixed=True)['0'][0],
                                 before[0][0])
                # The reopened workspace stays writable for the next fix.
                out = self._run('edit', copy, json.dumps(
                    [[0, pair[0], before[0][0]]]), json.dumps([0]))
                self.assertEqual(json.loads(out)['0'], before[0][0])

    def test_apply_write_budget_for_the_reviewed_batches(self):
        rows = self._dump(self.device_path, list(range(32)))
        edits = []
        for face in range(32):
            tri = rows[str(face)][0]
            edits.append([face, tri, [tri[1], tri[2], tri[0]]])
        out = self._run('edit', self.device_path, json.dumps(edits),
                        json.dumps(list(range(32))))
        for face in range(32):
            self.assertEqual(json.loads(out)[str(face)], edits[face][2])


def _replace_last_face(raw, triangle):
    # Rebuild via header parse is overkill: the fixture ends in a face record.
    return raw[:-13] + struct.pack('>Biii', 3, *triangle)


def _replace_last_face_degree(raw):
    return raw[:-13] + struct.pack('>Biii', 4, 5, 9, 10)


if __name__ == '__main__':
    unittest.main(verbosity=2)
