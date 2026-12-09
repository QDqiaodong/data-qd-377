"""Load and export regions of the binary triangular scan profile of PLY 1.0."""
from dataclasses import dataclass
import array
import math
import os
import struct
import tempfile

MAX_HEADER = 4096
MAX_ELEMENTS = 100_000

# Face ids fit in 17 bits because faces are capped at 100_000.
_FACE_BITS = 17
_FACE_MASK = (1 << _FACE_BITS) - 1


class MeshError(ValueError):
    pass


class RegionConflict(MeshError):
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


def parse_header(source):
    """Validate the header and return (vertex_count, face_count, order mark)."""
    rows = read_header(source)
    if len(rows) != 8 or rows[0] != ['ply'] or len(rows[1]) != 3 or (rows[1][0], rows[1][2]) != ('format', '1.0'):
        raise MeshError('unsupported PLY header')
    order = {'binary_little_endian': '<', 'binary_big_endian': '>'}.get(rows[1][1])
    if order is None:
        raise MeshError('expected binary PLY')
    if rows[3:6] != [['property', 'float', axis] for axis in 'xyz'] or rows[7] != ['property', 'list', 'uchar', 'int', 'vertex_indices']:
        raise MeshError('unsupported vertex or face layout')
    vertex_count = count_row(rows[2], 'vertex')
    face_count = count_row(rows[6], 'face')
    return vertex_count, face_count, order


def load(source):
    vertex_count, face_count, order = parse_header(source)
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


def _check_seed(seed, face_count, name):
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < face_count:
        raise MeshError(f'{name} {seed!r} is outside the source face range 0..{face_count - 1}')


def _radix_sort_records(records):
    """Stable LSD radix sort of an unsigned 64-bit array (16-bit digits).

    Everything stays in flat C arrays so a near-limit scan sorts without the
    multi-times size overhead of a Python int list or dict.
    """
    n = len(records)
    if n < 2:
        return records
    scratch = array.array('Q', [0]) * n
    for shift in (0, 16, 32, 48):
        counts = array.array('i', [0]) * 65536
        for i in range(n):
            counts[(records[i] >> shift) & 0xFFFF] += 1
        total = 0
        for digit in range(65536):
            here = counts[digit]
            counts[digit] = total
            total += here
        for i in range(n):
            digit = (records[i] >> shift) & 0xFFFF
            scratch[counts[digit]] = records[i]
            counts[digit] += 1
        records, scratch = scratch, records
    return records


def _find(parent, x):
    root = x
    while parent[root] != root:
        root = parent[root]
    while parent[x] != x:
        nxt = parent[x]
        parent[x] = root
        x = nxt
    return root


def _union(parent, rank, a, b):
    ra = _find(parent, a)
    rb = _find(parent, b)
    if ra == rb:
        return
    if rank[ra] < rank[rb]:
        ra, rb = rb, ra
    parent[rb] = ra
    if rank[ra] == rank[rb]:
        rank[ra] += 1


def export_region(source, destination, seed_face, *, exclude_face=None):
    """Export the face region reachable from seed_face through shared edges.

    Connectivity follows undirected shared edges: faces meeting at only one
    vertex are disconnected, while any number of faces sharing one edge stay
    connected.  The source offers just read/readline, body reads may be short
    and the stream cannot be rewound, so the validated body is spilled to
    temporary files while only compact flat tables stay in memory.  The whole
    input is validated with the same rules as load() before the region is
    delivered; input errors take precedence over region conflicts.  The
    destination is replaced atomically, so failures leave the previous file
    (or its absence) untouched.
    """
    vertex_count, face_count, order = parse_header(source)
    _check_seed(seed_face, face_count, 'seed_face')
    if exclude_face is not None:
        _check_seed(exclude_face, face_count, 'exclude_face')

    vertex_struct = struct.Struct(order + 'fff')
    # The face spill and the output PLY are packed little-endian records
    # (uchar + three ints = 13 bytes); '<' also disables alignment padding.
    face_record_struct = struct.Struct('<Biii')
    triangle_struct = struct.Struct(order + 'iii')

    vertex_spill = tempfile.TemporaryFile()
    face_spill = tempfile.TemporaryFile()
    try:
        # ---- Pass 1, vertices: validate and spill the raw vertex body. ----
        for _ in range(vertex_count):
            chunk = exact(source, vertex_struct.size)
            if not all(map(math.isfinite, vertex_struct.unpack(chunk))):
                raise MeshError('non-finite coordinate')
            vertex_spill.write(chunk)

        # ---- Pass 1, faces: validate, spill, collect one record per edge. ----
        # Record packs the undirected edge key in the high bits and the face
        # id in the low 17 bits, so sorting groups faces by shared edge.
        edge_records = array.array('Q')
        vertex_base = vertex_count + 1
        for number in range(face_count):
            record = exact(source, 13)
            degree = record[0]
            if degree != 3:
                raise MeshError(f'face {number} is not a triangle')
            triangle = triangle_struct.unpack(record[1:])
            if any(index < 0 or index >= vertex_count for index in triangle) \
                    or len(set(triangle)) != 3:
                raise MeshError(f'face {number} has invalid vertex references')
            # Spill in the packed little-endian layout used by the output.
            face_spill.write(face_record_struct.pack(degree, *triangle))
            a, b, c = triangle
            for u, v in ((a, b), (b, c), (c, a)):
                low, high = (u, v) if u < v else (v, u)
                edge_key = low * vertex_base + high
                edge_records.append((edge_key << _FACE_BITS) | number)

        # Full input must end exactly here; validation beats any conflict.
        if source.read(1):
            raise MeshError('trailing bytes after mesh')

        # ---- Build face connectivity with a DSU over sorted edge groups. ----
        edge_records = _radix_sort_records(edge_records)
        parent = array.array('i', range(face_count))
        rank = bytearray(face_count)
        total_records = len(edge_records)
        i = 0
        while i < total_records:
            key = edge_records[i] >> _FACE_BITS
            first_face = edge_records[i] & _FACE_MASK
            j = i + 1
            while j < total_records and (edge_records[j] >> _FACE_BITS) == key:
                _union(parent, rank, first_face, edge_records[j] & _FACE_MASK)
                j += 1
            i = j
        del edge_records, rank

        seed_root = _find(parent, seed_face)
        if exclude_face is not None and _find(parent, exclude_face) == seed_root:
            raise RegionConflict(
                f'exclude_face {exclude_face} is reachable from seed_face {seed_face}')

        # ---- Pass 2: decide which faces/vertices are delivered. ----
        face_spill.seek(0)
        referenced = bytearray(vertex_count)
        region = bytearray(face_count)
        remap = array.array('i', [-1]) * vertex_count
        kept_face_count = 0
        for number in range(face_count):
            record = face_record_struct.unpack(exact(face_spill, face_record_struct.size))
            if _find(parent, number) == seed_root:
                region[number] = 1
                kept_face_count += 1
                for index in record[1:]:
                    referenced[index] = 1
        del parent

        # Compact vertex numbering follows the source vertex order.
        output_vertex_count = 0
        for index in range(vertex_count):
            if referenced[index]:
                remap[index] = output_vertex_count
                output_vertex_count += 1
        del referenced

        # ---- Write a little-endian PLY to a sibling temp file, then swap. ----
        header = (
            'ply\n'
            'format binary_little_endian 1.0\n'
            f'element vertex {output_vertex_count}\n'
            'property float x\n'
            'property float y\n'
            'property float z\n'
            f'element face {kept_face_count}\n'
            'property list uchar int vertex_indices\n'
            'end_header\n'
        ).encode('ascii')
        vertex_out = struct.Struct('<fff')
        face_out = struct.Struct('<Biii')

        destination_dir = os.path.dirname(os.path.abspath(destination))
        tmp_descriptor, tmp_path = tempfile.mkstemp(
            prefix='.region-', suffix='.ply', dir=destination_dir)
        try:
            with os.fdopen(tmp_descriptor, 'wb') as output:
                output.write(header)
                # Vertices first (PLY order), kept ones in source order.
                vertex_spill.seek(0)
                for index in range(vertex_count):
                    chunk = exact(vertex_spill, vertex_struct.size)
                    if remap[index] != -1:
                        if order == '<':
                            output.write(chunk)
                        else:
                            output.write(vertex_out.pack(*vertex_struct.unpack(chunk)))
                # Faces in source order with compacted, order-preserving indices.
                face_spill.seek(0)
                for number in range(face_count):
                    record = face_record_struct.unpack(
                        exact(face_spill, face_record_struct.size))
                    if not region[number]:
                        continue
                    output.write(face_out.pack(
                        3,
                        remap[record[1]],
                        remap[record[2]],
                        remap[record[3]],
                    ))
                output.flush()
                os.fsync(output.fileno())
            os.replace(tmp_path, destination)
        except BaseException:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
            raise
    finally:
        face_spill.close()
        vertex_spill.close()
    return None
