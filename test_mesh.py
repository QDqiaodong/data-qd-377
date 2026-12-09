from io import BytesIO
import unittest

from mesh import Mesh, MeshError, load
from sample import FACES, VERTICES, scan


class ShortBody(BytesIO):
    def read(self, count=-1):
        return super().read(min(2, count))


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
