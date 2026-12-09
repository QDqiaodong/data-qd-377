from pathlib import Path
from tempfile import TemporaryDirectory

from mesh import MeshError, RegionConflict, export_region, load
from sample import FACES, VERTICES, scan

with TemporaryDirectory() as tmp:
    path = Path(tmp) / 'scan.ply'
    path.write_bytes(scan('>'))
    with path.open('rb') as source:
        result = load(source)
    assert (result.vertices, result.faces) == (VERTICES, FACES)
    print(f'{len(result.vertices)} vertices, faces={result.faces}; last vertex={result.vertices[-1]}')
    path.write_bytes(scan(face=(0, 2, 4)))
    with path.open('rb') as source:
        try:
            load(source)
        except MeshError as exc:
            assert str(exc) == 'face 1 has invalid vertex references'
            print(f'Rejected corrupt mesh: {exc}')
        else:
            raise AssertionError('accepted a dangling vertex reference')

    # A non-rewindable, short-reading source feeding a region export.
    class ForwardOnly:
        def __init__(self, data):
            from io import BytesIO
            self._buf = BytesIO(data)

        def read(self, size=-1):
            if size is None or size < 0:
                return self._buf.read()
            return self._buf.read(min(size, 3))

        def readline(self, size=-1):
            return self._buf.readline(size)

    region_path = Path(tmp) / 'region.ply'
    export_region(ForwardOnly(scan('>')), region_path, 0)
    with region_path.open('rb') as handle:
        region = load(handle)
    assert region.faces == ((0, 1, 2), (0, 2, 3))
    print(f'Exported region reloaded: {len(region.vertices)} vertices, faces={region.faces}')

    # An exclude seed inside the same region blocks delivery.
    try:
        export_region(ForwardOnly(scan('>')), region_path, 0, exclude_face=1)
    except RegionConflict as exc:
        print(f'Blocked forbidden region: {exc}')
    else:
        raise AssertionError('delivered a region containing the excluded face')
