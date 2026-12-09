# Binary PLY scan intake

`mesh.load(binary_stream)` loads the triangular PLY profile used at a scanning intake. It returns vertices and zero-based triangular vertex indices after validating the full input. Both PLY 1.0 binary byte orders are supported. The accepted schema is float32 `x`, `y`, `z`, followed by faces encoded as `list uchar int vertex_indices`. Coordinates must be finite and each triangle must reference three distinct existing vertices. The parser limits header bytes and element counts and rejects truncated data, extra bytes and unsupported elements.

Python 3.11 standard library. The fixtures are hand-authored synthetic scans. Run `python3 -B -m unittest -v` and `python3 -B demo.py`. The demo reads four vertices and two exact triangles, then rejects a dangling reference in the second face.
