"""Subprocess driver: measure export_region peak RSS on a near-limit scan.

Run with an isolated interpreter (``python -I``).  The measurement window is
only the export_region call itself, from just before opening the prepared
source through a finished, reloadable artifact.  All fixture construction
happens before the baseline peak is taken.
"""
import json
import os
from pathlib import Path
import resource
import struct
import sys

PROJECT = Path(sys.argv[1])
WORKDIR = Path(sys.argv[2])
sys.path.insert(0, str(PROJECT))

from mesh import export_region, load  # noqa: E402

LIMIT = 100_000


class ForwardOnlyFile:
    """File-backed source: short reads, no seek, no rewind."""

    def __init__(self, path, chunk=7):
        self._file = open(path, 'rb')
        self._chunk = chunk

    def read(self, size=-1):
        if size is None or size < 0:
            return self._file.read()
        return self._file.read(min(size, self._chunk))

    def readline(self, size=-1):
        return self._file.readline(size)

    def seek(self, *args):
        raise AssertionError('source must not be rewound')

    def close(self):
        self._file.close()


def build_near_limit_scan(path):
    header = (
        'ply\n'
        'format binary_big_endian 1.0\n'
        'comment near-limit connected strip\n'
        f'element vertex {LIMIT}\n'
        'property float x\n'
        'property float y\n'
        'property float z\n'
        f'element face {LIMIT}\n'
        'property list uchar int vertex_indices\n'
        'end_header\n'
    ).encode('ascii')
    with open(path, 'wb') as out:
        out.write(header)
        for i in range(LIMIT):
            out.write(struct.pack('>fff', float(i), float(i % 7), float(i % 13)))
        for i in range(LIMIT):
            out.write(struct.pack('>Biii', 3, i, (i + 1) % LIMIT, (i + 2) % LIMIT))


def main():
    source_path = WORKDIR / Path('near-limit.ply')
    destination = WORKDIR / Path('near-limit-region.ply')
    build_near_limit_scan(source_path)

    # Baseline is taken with inputs and destination fully prepared and the
    # export call about to start; no prior export may inflate the watermark.
    baseline_peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    source = ForwardOnlyFile(source_path)
    export_region(source, destination, seed_face=LIMIT // 2)
    source.close()
    peak_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_delta_kib = peak_after - baseline_peak

    result = load(open(destination, 'rb'))
    reload_ok = (
        len(result.vertices) == LIMIT
        and len(result.faces) == LIMIT
        and result.faces[0] == (0, 1, 2)
        and result.faces[LIMIT - 1] == (LIMIT - 1, 0, 1)
        and result.vertices[LIMIT - 1] == (float(LIMIT - 1), float((LIMIT - 1) % 7),
                                          float((LIMIT - 1) % 13))
        and b'format binary_little_endian 1.0' in destination.read_bytes()[:128]
    )
    print(json.dumps({
        'rss_delta_kib': rss_delta_kib,
        'rss_budget_kib': 14 * 1024,
        'vertices': len(result.vertices),
        'faces': len(result.faces),
        'reload_ok': bool(reload_ok),
    }))


if __name__ == '__main__':
    main()
