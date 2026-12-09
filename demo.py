from pathlib import Path
from tempfile import TemporaryDirectory

from mesh import MeshError, load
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
