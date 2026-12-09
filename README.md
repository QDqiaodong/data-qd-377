# Binary PLY scan intake

`mesh.load(binary_stream)` loads the triangular PLY profile used at a scanning intake. It returns vertices and zero-based triangular vertex indices after validating the full input. Both PLY 1.0 binary byte orders are supported. The accepted schema is float32 `x`, `y`, `z`, followed by faces encoded as `list uchar int vertex_indices`. Coordinates must be finite and each triangle must reference three distinct existing vertices. The parser limits header bytes and element counts and rejects truncated data, extra bytes and unsupported elements.

`mesh.export_region(source, destination, seed_face, *, exclude_face=None)` delivers one connected region of such a scan as an independent, reloadable little-endian PLY. The source only needs `read`/`readline`; body reads may be short and the stream is never rewound. Faces are connected through shared undirected edges (a single shared vertex does not connect them, while any number of faces on one edge stay connected), and every face reachable from the zero-based `seed_face` is delivered, with its vertices compacted and renumbered while source order and in-face vertex order are preserved. An out-of-range seed raises `MeshError`; if `exclude_face` lies in the region, `RegionConflict` (a `MeshError` subclass) is raised. The entire input is validated first with the same rules as `load`, so input errors take precedence over region conflicts and corruption outside the delivered region still rejects the run.

The validated body is spilled to temporary files and only compact flat tables stay resident, so exporting a near-limit 100,000-element scan stays within the 14 MiB peak-RSS budget. The destination is written to a sibling temporary file and atomically replaced: concurrent readers see either the previous finished file or the new one, and any input, conflict or I/O failure leaves the previous path (or its absence) exactly as it was before the call.


`mesh.MeshStore` adds a recoverable face-correction workspace over the same
binary PLY profile. `MeshStore.create(device, source)` validates the whole
intake (including that every undirected edge is used by at most two faces in
opposite directions) and seals it on a 1,024 x 4 KiB block device; every state
is recoverable from that device alone. The caller supplies `read(block)`,
whole-block `write(block, data)` and `sync()`; process termination is assumed
possible between any two calls. `MeshStore.open(device, *, writable=False)`
reopens the workspace, and a read-only instance may share the device with the
single writable instance the caller permits.

`pin()` fixes the current complete mesh as the review reference (repeated pins
keep the original), `unpin()` ends that review, and `read_faces(ids, *,
fixed=False)` returns `(triangle, three coordinate triples)` per requested id
in request order, at most 32 ids from one version per call (`fixed=True` reads
the pinned reference; without a pin it raises `MeshError`). `apply(edits)`
commits 1..32 distinct `(face, expected_old, new)` corrections: a mismatch
raises `StaleEdit`, a final mesh with a non-manifold shared edge raises
`SeamConflict`, both are `MeshError`s, and either rejection leaves the whole
batch unapplied. A successful `apply` returns `None`; it updates a face block
copy, makes it durable, and then publishes it by rewriting one descriptor
block, so a forced termination leaves either the old or the new version and
the pinned reference intact, and the workspace reopens ready for the next
correction. The three-bank pool never overwrites a block named by the
committed or pinned version, so an independent read-only instance always
sees one complete version. Each `apply` performs at most 80 whole-block
device writes.

Python 3.11 standard library. The fixtures are hand-authored synthetic scans. Run `python3 -B -m unittest -v` and `python3 -B demo.py`. The demo loads four vertices and two exact triangles, rejects a dangling reference in the second face, then exports an edge-connected region and reloads it. The workspace's process-termination and independent-reader checks run from `test_mesh.py` through `_store_driver.py`.
