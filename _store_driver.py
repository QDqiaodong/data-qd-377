"""Subprocess driver for the recoverable face-correction workspace.

Modes (all take the project directory first, then a device path):

``load <device> <source.ply>``
    Create a workspace from the PLY and pin the intake mesh.

``edit <device> <batch.json> <before.json> [stop_after marker]``
    Open the workspace writable and apply a batch.  With ``stop_after`` the
    device SIGSTOPs itself immediately after that many batch writes (after
    the write itself, before any later read/write/sync) and writes the
    count into a pre-created marker file so the parent sees it stopped.

``dump <device> <out.json> [fixed]``
    Open the workspace read-only and write the current (or pinned) rows as
    JSON; used by an independent reader while the writer is stopped.
"""
import json
import os
from pathlib import Path
import signal
import sys

BLOCK = 4096


class FileDevice:
    def __init__(self, path):
        if not os.path.exists(path):
            with open(path, 'wb') as blank:
                blank.write(b'\x00' * (BLOCK * 1024))
        self.handle = open(path, 'r+b', buffering=0)
        self.writes = 0
        self.stop_at = None
        self.marker = None

    def read(self, block):
        self.handle.seek(block * BLOCK)
        return self.handle.read(BLOCK)

    def write(self, block, data):
        self.handle.seek(block * BLOCK)
        self.handle.write(data)
        self.writes += 1
        if self.stop_at is not None and self.writes == self.stop_at:
            # Report the one-based count of bytes-form writes done so far.
            Path(self.marker).write_text(str(self.writes), encoding='ascii')
            os.kill(os.getpid(), signal.SIGSTOP)

    def sync(self):
        os.fsync(self.handle.fileno())


class ReadOnlyDevice:
    """Independent reader: no write method, so reads cannot disturb the file."""

    def __init__(self, path):
        self.handle = open(path, 'rb', buffering=0)

    def read(self, block):
        self.handle.seek(block * BLOCK)
        return self.handle.read(BLOCK)


def main():
    project = Path(sys.argv[1])
    sys.path.insert(0, str(project))
    from mesh import MeshStore  # noqa: E402

    mode, device_path = sys.argv[2], sys.argv[3]
    if mode == 'load':
        with open(sys.argv[4], 'rb') as source:
            store = MeshStore.create(FileDevice(device_path), source)
        store.pin()
        print(json.dumps({'vertex_count': store.vertex_count,
                          'face_count': store.face_count}))
    elif mode == 'edit':
        batch = json.loads(sys.argv[4])
        before = json.loads(sys.argv[5])
        device = FileDevice(device_path)
        store = MeshStore.open(device, writable=True)
        # Count only the batch writes; open() has already run its baseline.
        device.writes = 0
        if len(sys.argv) > 6:
            device.stop_at = int(sys.argv[6])
            device.marker = sys.argv[7]
        store.apply([(face, tuple(old), tuple(new)) for face, old, new in batch])
        after = {}
        for face in before:
            after[face] = list(store.read_faces([face])[0][0])
        print(json.dumps(after, sort_keys=True))
    elif mode == 'dump':
        store = MeshStore.open(ReadOnlyDevice(device_path), writable=False)
        ids = json.loads(sys.argv[4])
        fixed = len(sys.argv) > 5 and sys.argv[5] == 'fixed'
        rows = store.read_faces(ids, fixed=fixed)
        print(json.dumps({str(i): [list(t), [list(p) for p in pts]]
                          for i, (t, pts) in zip(ids, rows)}, sort_keys=True))
    else:
        raise SystemExit(f'unknown mode {mode!r}')


if __name__ == '__main__':
    main()
