"""Load the binary triangular scan profile of PLY 1.0."""
from dataclasses import dataclass
import math
import struct

MAX_HEADER = 4096
MAX_ELEMENTS = 100_000


class MeshError(ValueError):
    pass


@dataclass(frozen=True)
class Mesh:
    vertices: tuple
    faces: tuple


def exact(source, size):
    data = bytearray()
    while len(data) < size:
        part = source.read(size - len(data))
        if not part:
            raise MeshError('truncated mesh body')
        data.extend(part)
    return data


def read_header(source):
    remaining, rows = MAX_HEADER, []
    while remaining:
        raw = source.readline(remaining + 1)
        if not raw or len(raw) > remaining or not raw.endswith(b'\n'):
            raise MeshError('incomplete header or header budget exceeded')
        remaining -= len(raw)
        try:
            fields = raw.decode('ascii').split()
        except UnicodeDecodeError as exc:
            raise MeshError('non-ASCII header') from exc
        if fields == ['end_header']:
            return rows
        if fields and fields[0] not in ('comment', 'obj_info'):
            rows.append(fields)
    raise MeshError('header budget exceeded')


def count_row(row, kind):
    if len(row) != 3 or row[:2] != ['element', kind] or not row[2].isdecimal() or len(row[2]) > 6:
        raise MeshError(f'invalid {kind} declaration')
    count = int(row[2])
    if count > MAX_ELEMENTS:
        raise MeshError(f'{kind} count exceeds limit')
    return count


def load(source):
    rows = read_header(source)
    if len(rows) != 8 or rows[0] != ['ply'] or len(rows[1]) != 3 or (rows[1][0], rows[1][2]) != ('format', '1.0'):
        raise MeshError('unsupported PLY header')
    order = {'binary_little_endian': '<', 'binary_big_endian': '>'}.get(rows[1][1])
    if order is None:
        raise MeshError('expected binary PLY')
    if rows[3:6] != [['property', 'float', axis] for axis in 'xyz'] or rows[7] != ['property', 'list', 'uchar', 'int', 'vertex_indices']:
        raise MeshError('unsupported vertex or face layout')
    vertex_count, face_count = count_row(rows[2], 'vertex'), count_row(rows[6], 'face')
    vertex_struct, triangle_struct = struct.Struct(order + 'fff'), struct.Struct(order + 'iii')
    vertices = []
    for _ in range(vertex_count):
        vertex = vertex_struct.unpack(exact(source, vertex_struct.size))
        if not all(map(math.isfinite, vertex)):
            raise MeshError('non-finite coordinate')
        vertices.append(vertex)
    faces = []
    for number in range(face_count):
        if exact(source, 1)[0] != 3:
            raise MeshError(f'face {number} is not a triangle')
        triangle = triangle_struct.unpack(exact(source, triangle_struct.size))
        if any(index < 0 or index >= vertex_count for index in triangle) or len(set(triangle)) != 3:
            raise MeshError(f'face {number} has invalid vertex references')
        faces.append(triangle)
    if source.read(1):
        raise MeshError('trailing bytes after mesh')
    return Mesh(tuple(vertices), tuple(faces))
