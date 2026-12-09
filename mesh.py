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


class StaleEdit(MeshError):
    """An apply() edit's expected old face no longer matches the workspace."""


class SeamConflict(MeshError):
    """An edit batch would leave an edge with more than two faces or a bad winding."""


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


def _edge_winding(a, b, c):
    """Yield (low, high, forward) for each directed edge of a triangle."""
    for u, v in ((a, b), (b, c), (c, a)):
        yield (u, v, True) if u < v else (v, u, False)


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

# ---------------------------------------------------------------------------
# Recoverable face-correction workspace on a 1,024 x 4 KiB block device.
# ---------------------------------------------------------------------------
#
# Layout (little endian; every read and write is exactly one block):
#
#   block 0            superblock: magic, version, counts, pin flag
#   block 1            current descriptor: generation + block id per face block
#   block 2            pinned descriptor (valid when the pin flag is set)
#   block 3..          immutable vertex table
#   then the pool      three banks' worth of face blocks, freely recycled
#
# A face block packs 511 triangles as three 17-bit vertex ids.  A descriptor
# says which physical pool block currently holds each face block.  A correction
# copies the touched face blocks into fresh pool blocks that no visible version
# references, syncs them, and then rewrites the descriptor; publishes are
# ordered so a terminated writer leaves the old or the new version complete,
# never a mixture.  Blocks named by the committed or the pinned descriptor are
# never overwritten, so an independent reader always sees complete versions.
# The pool holds three full banks, so at least one whole bank is free for every
# batch while both visible versions are pinned.  Successful calls sync before
# returning.

BLOCK_SIZE = 4096
BLOCK_COUNT = 1024
_VERTICES_PER_BLOCK = 341              # 4-byte header + 341 * 12 bytes
_FACES_PER_BLOCK = 511                 # 8-byte header + 511 * 8 bytes
_MAX_FACE_BLOCKS = (MAX_ELEMENTS + _FACES_PER_BLOCK - 1) // _FACES_PER_BLOCK
_MAX_EDITS = 32

_GENERATION_DESCRIPTOR = 1
_CURRENT_DESCRIPTOR = 2
_PINNED_DESCRIPTOR = 3
_VERTEX_START = 4
_FACE_MAGIC = b'FBLK'
_VERTEX_MAGIC = b'VBLK'
_DESCRIPTOR_MAGIC = b'WSDS'
_SUPER_MAGIC = b'SCANWS01'
_WORKSPACE_VERSION = 1

_SUPERBLOCK = struct.Struct('<8sIIII')
_DESCRIPTOR = struct.Struct('<4sIIHH')
_DESCRIPTOR_SLOTS_OFFSET = _DESCRIPTOR.size
_DESCRIPTOR_CRC_OFFSET = _DESCRIPTOR_SLOTS_OFFSET + 2 * _MAX_FACE_BLOCKS
_CLOSED = object()

_FACE_ID_MASK = (1 << _FACE_BITS) - 1


def _read_block(device, block):
    if not isinstance(block, int) or isinstance(block, bool) \
            or not 0 <= block < BLOCK_COUNT:
        raise MeshError(f'block {block!r} is outside the device range')
    data = device.read(block)
    if not isinstance(data, (bytes, bytearray)) or len(data) != BLOCK_SIZE:
        raise MeshError(f'device block {block} did not return {BLOCK_SIZE} bytes')
    return bytes(data)


def _write_block(device, block, data):
    if not isinstance(block, int) or isinstance(block, bool) \
            or not 0 <= block < BLOCK_COUNT or len(data) != BLOCK_SIZE:
        raise MeshError('device write rejected an out-of-range block or size')
    device.write(block, bytes(data))


def _drain(handle, size):
    """Read up to ``size`` bytes from a temporary spill file."""
    data = bytearray()
    while len(data) < size:
        part = handle.read(size - len(data))
        if not part:
            break
        data.extend(part)
    return bytes(data)


def _blank(header=b''):
    return bytearray(header + b'\x00' * (BLOCK_SIZE - len(header)))


def _pack_face(triangle):
    a, b, c = triangle
    return a | (b << _FACE_BITS) | (c << (2 * _FACE_BITS))


def _unpack_face(value, vertex_count, number):
    a = value & _FACE_ID_MASK
    b = (value >> _FACE_BITS) & _FACE_ID_MASK
    c = (value >> (2 * _FACE_BITS)) & _FACE_ID_MASK
    if len({a, b, c}) != 3 or a >= vertex_count or b >= vertex_count \
            or c >= vertex_count:
        if vertex_count > (1 << _FACE_BITS):
            raise MeshError('vertex count exceeds the packed face capacity')
        raise MeshError(f'face {number} has invalid vertex references')
    return (a, b, c)


def _check_triangle(triangle, vertex_count, number):
    if not (isinstance(triangle, tuple) and len(triangle) == 3) \
            and not (isinstance(triangle, list) and len(triangle) == 3):
        raise MeshError(f'face {number} is not a vertex triple')
    if any(not isinstance(i, int) or isinstance(i, bool) for i in triangle):
        raise MeshError(f'face {number} has non-integer vertex references')
    if len(set(triangle)) != 3 or any(i < 0 or i >= vertex_count for i in triangle):
        raise MeshError(f'face {number} has invalid vertex references')
    return tuple(triangle)


def _descriptor_block(generation, entries, face_count):
    import zlib
    body = _DESCRIPTOR.pack(_DESCRIPTOR_MAGIC, generation, face_count,
                            len(entries), 0)
    slots = struct.pack('<%dH' % len(entries), *entries)
    block = _blank(body + slots)
    struct.pack_into('<I', block, _DESCRIPTOR_CRC_OFFSET, 0)
    crc = zlib.crc32(bytes(block[:_DESCRIPTOR_CRC_OFFSET]))
    struct.pack_into('<I', block, _DESCRIPTOR_CRC_OFFSET, crc)
    return bytes(block)


_GENERATION_MAGIC = b'GENR'
_GENERATION_CHECK = 0x5A5A5A5A


def _generation_block(generation):
    return bytes(_blank(_GENERATION_MAGIC + struct.pack(
        '<II', generation, generation ^ _GENERATION_CHECK)))


def _generation_of(data):
    if data[:4] != _GENERATION_MAGIC:
        raise MeshError('mesh workspace generation record is corrupt')
    generation, check = struct.unpack_from('<II', data, 4)
    if (check ^ _GENERATION_CHECK) != generation:
        raise MeshError('mesh workspace generation record is corrupt')
    return generation


def _parse_descriptor(data, face_count, number):
    import zlib
    if zlib.crc32(data[:_DESCRIPTOR_CRC_OFFSET]) != struct.unpack_from(
            '<I', data, _DESCRIPTOR_CRC_OFFSET)[0]:
        raise MeshError(f'descriptor {number} checksum mismatch')
    magic, generation, count, slots, reserved = _DESCRIPTOR.unpack_from(data)
    if magic != _DESCRIPTOR_MAGIC or count != face_count:
        raise MeshError(f'descriptor {number} is not for this mesh')
    expected = (face_count + _FACES_PER_BLOCK - 1) // _FACES_PER_BLOCK
    if slots != expected:
        raise MeshError(f'descriptor {number} has the wrong block count')
    entries = list(struct.unpack_from('<%dH' % slots, data, _DESCRIPTOR_SLOTS_OFFSET))
    for physical in entries:
        if not 0 <= physical < BLOCK_COUNT:
            raise MeshError(f'descriptor {number} points outside the device')
    return generation, entries


def _validate_edge_records(records):
    """Reject a non-manifold winding from one record per directed edge.

    Records read ``(edge_key << 18) | (forward << 17) | face``.  Each
    undirected edge may carry at most two records, and a pair must hold one
    record per direction.
    """
    if len(records) < 2:
        return None
    records = _radix_sort_records(records)
    previous, count = None, 0
    forward = backward = False
    for record in records:
        key = record >> 18
        if key != previous:
            previous, count, forward, backward = key, 0, False, False
        count += 1
        if (record >> 17) & 1:
            forward = True
        else:
            backward = True
        if count > 2 or (count == 2 and not (forward and backward)):
            raise SeamConflict(
                'initial mesh is not manifold across a shared edge')
    return None

class MeshStore:
    """A durable, reopenable face-correction workspace on a block device.

    ``create(device, source)`` validates a whole binary PLY scan and seals it
    as a new workspace.  ``open(device, *, writable=False)`` reopens any
    committed workspace on the same device.  Rows keep their PLY numbering;
    ``pin``/``unpin`` bracket a review against the current mesh, ``read_faces``
    serves at most 32 faces from one version, and ``apply`` commits 1..32
    corrections atomically when the resulting mesh stays manifold.
    """

    __slots__ = (
        'device', 'writable', 'vertex_count', 'face_count',
        '_vertex_blocks', '_face_blocks', '_vertex_start', '_pool_start',
        '_pool_end',
    )

    def __init__(self, device, *, writable=False):
        self.device = device
        self.writable = bool(writable)
        self._load_superblock()
        self._current_state()
        if self._pin_flag():
            self._pinned_state()
        # Read-only instances have nothing to fence, so they become visible
        # only once every reference was validated.

    # -- layout and metadata ---------------------------------------------

    def _load_superblock(self):
        magic, version, vcount, fcount, pin_flag = _SUPERBLOCK.unpack(
            _read_block(self.device, 0)[:_SUPERBLOCK.size])
        if magic != _SUPER_MAGIC:
            raise MeshError('device does not hold a mesh workspace')
        if version != _WORKSPACE_VERSION:
            raise MeshError('unsupported mesh workspace version')
        if pin_flag not in (0, 1) or vcount > MAX_ELEMENTS \
                or fcount > MAX_ELEMENTS or not 0 < vcount:
            raise MeshError('mesh workspace superblock is corrupt')
        self.vertex_count, self.face_count = vcount, fcount
        self._vertex_blocks = (vcount + _VERTICES_PER_BLOCK - 1) // _VERTICES_PER_BLOCK
        self._face_blocks = (fcount + _FACES_PER_BLOCK - 1) // _FACES_PER_BLOCK
        self._vertex_start = _VERTEX_START
        self._pool_start = self._vertex_start + self._vertex_blocks
        # Three banks of face blocks: the committed and pinned versions may
        # together occupy two of them, leaving a whole bank free for the next
        # batch.  Any scan within the element limits fits (worst case 887 of
        # the 1,024 blocks).
        self._pool_end = self._pool_start + 3 * self._face_blocks
        if self._pool_end > BLOCK_COUNT:
            raise MeshError('mesh workspace does not fit the device')

    def _pin_flag(self):
        return _SUPERBLOCK.unpack(
            _read_block(self.device, 0)[:_SUPERBLOCK.size])[4]

    def _write_superblock(self, pin_flag):
        _write_block(self.device, 0, bytes(_blank(_SUPERBLOCK.pack(
            _SUPER_MAGIC, _WORKSPACE_VERSION, self.vertex_count,
            self.face_count, pin_flag))))

    def _current_state(self):
        generation, entries = _parse_descriptor(
            _read_block(self.device, _CURRENT_DESCRIPTOR), self.face_count, 'current')
        marker = _generation_of(_read_block(self.device, _GENERATION_DESCRIPTOR))
        # A crash between the generation record and the descriptor leaves the
        # marker one ahead; the descriptor is the visible committed version.
        if marker not in (generation, generation + 1):
            raise MeshError('mesh workspace generation record is inconsistent')
        return generation, entries

    def _pinned_state(self):
        if not self._pin_flag():
            raise MeshError('no pinned reference')
        generation, entries = _parse_descriptor(
            _read_block(self.device, _PINNED_DESCRIPTOR), self.face_count, 'pinned')
        if generation > self._current_state()[0]:
            raise MeshError('pinned reference is newer than the current mesh')
        return generation, entries

    # -- creation ---------------------------------------------------------

    @classmethod
    def create(cls, device, source):
        """Validate the whole binary PLY scan and seal it as a workspace.

        Intake errors are raised before the superblock write, so a rejected
        scan never becomes an openable workspace.  Only flat tables are held
        resident: the validated body is spilled to temporary files and face
        block buffers are produced in order.
        """
        vertex_count, face_count, order = parse_header(source)
        if not vertex_count:
            raise MeshError('mesh workspace needs at least one vertex')
        store = cls.__new__(cls)
        store.device = device
        store.writable = True
        store.vertex_count, store.face_count = vertex_count, face_count
        store._vertex_blocks = (vertex_count + _VERTICES_PER_BLOCK - 1) // _VERTICES_PER_BLOCK
        store._face_blocks = (face_count + _FACES_PER_BLOCK - 1) // _FACES_PER_BLOCK
        store._vertex_start = _VERTEX_START
        store._pool_start = store._vertex_start + store._vertex_blocks
        if store._face_blocks > _MAX_FACE_BLOCKS:
            raise MeshError('face count exceeds the descriptor capacity')
        # Same sizing rule as MeshStore.__init__ (overflow is separable:
        # a workspace either opens or create rejects it here).
        store._pool_end = store._pool_start + 2 * store._face_blocks
        store._pool_end = store._pool_start + 3 * store._face_blocks
        if store._pool_end > BLOCK_COUNT:
            raise MeshError('mesh workspace does not fit the device')

        vertex_struct = struct.Struct(order + 'fff')
        triangle_struct = struct.Struct(order + 'iii')
        vertex_spill = tempfile.TemporaryFile()
        face_spill = tempfile.TemporaryFile()
        edge_records = array.array('Q')
        base = vertex_count + 1
        try:
            try:
                for _ in range(vertex_count):
                    x, y, z = vertex_struct.unpack(exact(source, vertex_struct.size))
                    if not all(map(math.isfinite, (x, y, z))):
                        raise MeshError('non-finite coordinate')
                    vertex_spill.write(struct.pack('<fff', x, y, z))
                for number in range(face_count):
                    if exact(source, 1)[0] != 3:
                        raise MeshError(f'face {number} is not a triangle')
                    triangle = triangle_struct.unpack(
                        exact(source, triangle_struct.size))
                    if any(index < 0 or index >= vertex_count for index in triangle) \
                            or len(set(triangle)) != 3:
                        raise MeshError(
                            f'face {number} has invalid vertex references')
                    packed = _pack_face(triangle)
                    face_spill.write(struct.pack('<Q', packed))
                    a, b, c = triangle
                    for u, v in ((a, b), (b, c), (c, a)):
                        low, high = (u, v) if u < v else (v, u)
                        edge_records.append(
                            ((low * base + high) << 18) | ((u < v) << 17) | number)
                if source.read(1):
                    raise MeshError('trailing bytes after mesh')
            except BaseException:
                vertex_spill.close()
                face_spill.close()
                raise
            _validate_edge_records(edge_records)

            # Vertex table first, then the initial face pool.  The workspace
            # only becomes visible with the final superblock write; an intake
            # error above never reached any block write.
            vertex_spill.seek(0)
            face_spill.seek(0)
            for index in range(store._vertex_blocks):
                block = _blank(_VERTEX_MAGIC)
                chunk = _drain(vertex_spill, _VERTICES_PER_BLOCK * 12)
                block[4:4 + len(chunk)] = chunk
                _write_block(device, store._vertex_start + index, block)
            for index in range(store._face_blocks):
                block = _blank(_FACE_MAGIC + struct.pack('<I', 1))
                chunk = _drain(face_spill, _FACES_PER_BLOCK * 8)
                block[8:8 + len(chunk)] = chunk
                _write_block(device, store._pool_start + index, block)
        finally:
            vertex_spill.close()
            face_spill.close()
        entries = [store._pool_start + i for i in range(store._face_blocks)]
        _write_block(device, _GENERATION_DESCRIPTOR, _generation_block(1))
        device.sync()   # the baseline bytes must persist before they are named
        _write_block(device, _PINNED_DESCRIPTOR, bytes(_blank()))
        _write_block(device, _CURRENT_DESCRIPTOR,
                     _descriptor_block(1, entries, face_count))
        _write_block(device, 0, bytes(_blank(_SUPERBLOCK.pack(
            _SUPER_MAGIC, _WORKSPACE_VERSION, vertex_count, face_count, 0))))
        device.sync()
        return store

    def _read_face_block(self, physical, generation):
        data = _read_block(self.device, physical)
        if data[:4] != _FACE_MAGIC:
            raise MeshError(f'face block {physical} is not a face block')
        stamp = struct.unpack_from('<I', data, 4)[0]
        if stamp > generation:
            raise MeshError(f'face block {physical} belongs to a newer version')
        return data

    def _read_vertex(self, vertex_id):
        data = _read_block(self.device, self._vertex_start
                           + vertex_id // _VERTICES_PER_BLOCK)
        if data[:4] != _VERTEX_MAGIC:
            raise MeshError(f'vertex block is not a vertex block')
        offset = 4 + (vertex_id % _VERTICES_PER_BLOCK) * 12
        value = struct.unpack_from('<fff', data, offset)
        if not all(map(math.isfinite, value)):
            raise MeshError(f'vertex {vertex_id} has a non-finite coordinate')
        return value

    def _face_in(self, entries, number, generation):
        data = self._read_face_block(entries[number // _FACES_PER_BLOCK], generation)
        value = struct.unpack_from('<Q', data, 8 + (number % _FACES_PER_BLOCK) * 8)[0]
        return _unpack_face(value, self.vertex_count, number)

    # -- public API -------------------------------------------------------

    @classmethod
    def open(cls, device, *, writable=False):
        return cls(device, writable=writable)

    def _require_writable(self):
        if not self.writable:
            raise MeshError('mesh workspace was opened read-only')
        return None

    def _check_ids(self, ids):
        values = []
        for face_id in ids:
            if not isinstance(face_id, int) or isinstance(face_id, bool):
                raise MeshError(f'face id {face_id!r} is not an integer')
            if not 0 <= face_id < self.face_count:
                raise MeshError(
                    f'face id {face_id} is outside 0..{self.face_count - 1}')
            values.append(face_id)
        if len(values) > _MAX_EDITS:
            raise MeshError('a face request must name at most 32 faces')
        return values

    def pin(self):
        """Fix the current complete mesh as the pinned review reference."""
        self._require_writable()
        generation, entries = self._current_state()
        if self._pin_flag():
            return None                          # keep the original reference
        # Make the descriptor durable before the flag that makes it visible,
        # so a termination cannot leave a set flag over a lost descriptor.
        _write_block(self.device, _PINNED_DESCRIPTOR,
                     _descriptor_block(generation, entries, self.face_count))
        self.device.sync()
        self._write_superblock(1)
        self.device.sync()
        return None

    def unpin(self):
        """Release the pinned reference."""
        self._require_writable()
        self._write_superblock(0)
        self.device.sync()
        return None

    def read_faces(self, ids, *, fixed=False):
        """Return ``(triangle, coordinates)`` per id, in request order.

        All faces of one call are read from one version: the pinned reference
        when ``fixed`` is true, otherwise the current mesh.
        """
        ids = list(ids)
        values = self._check_ids(ids)
        # Read the descriptor once; blocks named by it are never reused while
        # this version is visible, so every face in one call comes from the
        # same version even while a writer commits a newer one.
        if fixed:
            generation, entries = self._pinned_state()
        else:
            generation, entries = self._current_state()
        results = []
        for number in values:
            triangle = self._face_in(entries, number, generation)
            results.append(
                (triangle, tuple(self._read_vertex(v) for v in triangle)))
        return tuple(results)

    def apply(self, edits):
        """Commit 1..32 face corrections as one recoverable batch."""
        self._require_writable()
        edits = list(edits)
        if not 1 <= len(edits) <= _MAX_EDITS:
            raise MeshError('apply accepts 1..32 edits')
        parsed, numbers = [], set()
        for item in edits:
            try:
                number, old, new = item
            except (TypeError, ValueError) as exc:
                raise MeshError('an edit is not (face, old, new)') from exc
            if not isinstance(number, int) or isinstance(number, bool) \
                    or not 0 <= number < self.face_count:
                raise MeshError(
                    f'face id {number!r} is outside 0..{self.face_count - 1}')
            if number in numbers:
                raise MeshError(f'face {number} appears more than once')
            numbers.add(number)
            old = _check_triangle(old, self.vertex_count, number)
            new = _check_triangle(new, self.vertex_count, number)
            parsed.append((number, old, new))
        generation, entries = self._current_state()
        for number, old, new in parsed:
            if self._face_in(entries, number, generation) != old:
                raise StaleEdit(f'face {number} no longer matches the expected old value')
        proposed = {}
        for number, old, new in parsed:
            proposed[number] = new
        self._check_proposed(entries, generation, proposed)
        return self._commit(generation, entries, proposed)

    def _check_proposed(self, entries, generation, proposed):
        """Reject a candidate mesh whose shared edges are not manifold.

        Removing a face can never add a third user of an edge, so only edges
        reached by a proposed triangle can change status.  Candidate faces
        are streamed block by block: for a face, each undirected edge is
        visited once, so the same face cannot be mistaken for its own
        neighbour, and an edge keeps at most two user records.  A removal
        frees a slot while the surviving face keeps its winding, so the old
        committed status is dropped for every reached edge first.
        """
        edges = set()
        for triangle in proposed.values():
            a, b, c = triangle
            for u, v in ((a, b), (b, c), (c, a)):
                edges.add((v, u) if u > v else (u, v))
        status = {}
        for index in range(self._face_blocks):
            data = self._read_face_block(entries[index], generation)
            number_base = index * _FACES_PER_BLOCK
            slots = min(_FACES_PER_BLOCK, self.face_count - number_base)
            for slot in range(slots):
                number = number_base + slot
                triangle = proposed.get(number)
                if triangle is None:
                    value = struct.unpack_from('<Q', data, 8 + slot * 8)[0]
                    triangle = _unpack_face(value, self.vertex_count, number)
                mine = set()
                for low, high, forward in _edge_winding(*triangle):
                    if (low, high) not in edges or (low, high) in mine:
                        continue
                    mine.add((low, high))
                    previous = status.get((low, high))
                    if previous is _CLOSED:
                        raise SeamConflict(
                            f'edge ({low}, {high}) would be shared by more '
                            'than two faces')
                    if previous is None:
                        status[(low, high)] = forward
                    elif previous == forward:
                        raise SeamConflict(
                            f'edge ({low}, {high}) would be traversed in the '
                            'same direction by two faces')
                    else:
                        status[(low, high)] = _CLOSED
        return None

    def _commit(self, generation, entries, proposed):
        touched = {number // _FACES_PER_BLOCK for number in proposed}
        # Every new block must be one that holds no block of the committed
        # version and none of the pinned reference: those two versions must
        # stay readable, in whole, no matter where this batch is interrupted.
        protected = set(entries)
        if self._pin_flag():
            # A bad device state while pinned must still open to diagnose it,
            # so fall back to protecting only the committed version.
            try:
                protected.update(self._pinned_state()[1])
            except MeshError:
                pass
        candidates = [physical
                      for physical in range(self._pool_start, self._pool_end)
                      if physical not in protected]
        if len(candidates) < len(touched):
            raise MeshError('no free face block is left for this batch')
        new_entries = list(entries)
        replacements = {}
        for index in sorted(touched):
            physical = candidates.pop(0)
            number_base = index * _FACES_PER_BLOCK
            block = _blank(_FACE_MAGIC + struct.pack('<I', generation + 1))
            for slot in range(min(_FACES_PER_BLOCK,
                                  self.face_count - number_base)):
                number = number_base + slot
                triangle = (proposed[number] if number in proposed
                            else self._face_in(entries, number, generation))
                struct.pack_into('<Q', block, 8 + slot * 8,
                                 _pack_face(triangle))
            new_entries[index] = physical
            replacements[index] = (physical, bytes(block))
        # Write each whole new block first, none of them referenced yet, then
        # the commit point: the generation record, made durable before the
        # descriptor that publishes the new blocks.
        for physical, data in replacements.values():
            _write_block(self.device, physical, data)
        _write_block(self.device, _GENERATION_DESCRIPTOR,
                     _generation_block(generation + 1))
        self.device.sync()
        _write_block(self.device, _CURRENT_DESCRIPTOR,
                     _descriptor_block(generation + 1, new_entries,
                                       self.face_count))
        self.device.sync()
        return None
