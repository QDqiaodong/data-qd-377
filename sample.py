"""An original synthetic scan fixture with two adjacent triangles."""
import struct

VERTICES = ((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., .5))
FACES = ((0, 1, 2), (0, 2, 3))


def scan(order='<', *, face=(0, 2, 3), degree=3, first_x=0.):
    byte_order = 'little' if order == '<' else 'big'
    header = f'''ply
format binary_{byte_order}_endian 1.0
comment synthetic bench scan
element vertex 4
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
end_header
'''.encode()
    vertices = ((first_x, 0., 0.),) + VERTICES[1:]
    return (header + b''.join(struct.pack(order + 'fff', *row) for row in vertices)
            + struct.pack(order + 'BiiiBiii', 3, *FACES[0], degree, *face))
