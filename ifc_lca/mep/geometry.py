"""Geometry engine: what an element's 3D shape says, measured from its mesh alone.

However an IFC defines a shape (extrusion, face set, shell, mapped item), the kernel turns it into a triangle mesh, so
one method serves them all. Ducts, pipes and their fittings are tubes, and the open ends of a tube are its ports: the
IFC need not hold any IfcDistributionPort, because the geometry implies them.

    measure(v, t)        one element -> family, ports, centreline length, run / branch, turn, surface, section, check
    connections(ports)   ports of many elements -> which elements meet, and where

Facts only. Nothing here reads a name or a property: the family is the number of ports and how they lie. Which of
these lengths a contractor bills is a convention of the project pack.

How the length is found, best first:
    rings    a swept tube is stored as section rings: walk them from one end loop to the other. Each step between two
             rings of the same size is an arc: c * (d/2) / sin(d/2), for chord c and turn d between the rings.
    field    a tube meshed without rings: solve a harmonic field between the two end loops; its level lines are the
             sections. Same result, independent of the triangles.
    parts    a tube built from several shells: the sum of their lengths.
    ports    three or more ports: the run between the two most opposite ports, and each branch from its port to the
             run's axis.
    depth    one port (a cap, a hatch): the depth behind the port.
    extent   no ports: the longest extent, flagged, because it measures the box around the shape and not a length.

The independent check: for any tube, surface area / section perimeter equals the centreline length (Pappus). It uses
none of the steps above, so when the two disagree the element says so in `check` instead of passing silently.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

WELD_M = 1e-4         # vertices closer than this are one vertex
FLAT_DEG = 1.0        # triangles this close in direction lie in one flat face
SQUARE_DEG = 10.0     # a flat end meets its walls at a right angle within this
TURN_DEG = 1.0        # two ports this close to opposite make a straight run
ROUND_CV = 0.05       # a section whose corner and edge radii vary less than this share is round
SIZE_RATIO = 0.03     # two sections whose perimeters differ more than this share are different sizes
OFFSET_RATIO = 0.02   # an axis shift above this share of the section is an offset
TOUCH_RATIO = 1.05    # an end this close to another shell's axis (in its radii) is inside that shell, not a port
AGREE_RATIO = 0.05    # centreline and surface length within this share agree
PLANAR_RATIO = 0.03   # a port is a flat loop: points may leave its plane by this share of its width
JOINT_RATIO = 0.04    # two ends this close (in radii) are one joint; a socket rim 10 mm further on is not
HOLE_RATIO = 0.25     # a loop shorter than this share of the shell's largest is a pinhole in the surface
FACE_RATIO = 0.3      # a flat round face with less than this share of the largest one's perimeter is a detail
FIELD_LEVELS = 24     # level lines of the harmonic field


def weld(v: np.ndarray, t: np.ndarray, tol: float = WELD_M) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than tol and drop the triangles that collapse. Kernels split vertices at sharp edges."""
    v, t = np.asarray(v, float), np.asarray(t, np.int64)
    if not len(v) or not len(t):
        return v.reshape(-1, 3), t.reshape(-1, 3)
    _, first, inv = np.unique(np.round(v / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    t = inv.reshape(-1)[t]
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    t = t[np.unique(np.sort(t, axis=1), axis=0, return_index=True)[1]]
    return v[first], t


def triangle_areas(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]]), axis=1)


def _edge_table(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(unique sorted edges, how many triangles use each)."""
    e = np.sort(np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0, return_counts=True)


def _groups(n: int, pairs: np.ndarray) -> np.ndarray:
    """Connected group label of n nodes joined by the pairs."""
    if not len(pairs):
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def shells(v: np.ndarray, t: np.ndarray) -> list[np.ndarray]:
    """The triangles of each connected piece of the mesh."""
    if not len(t):
        return []
    e = _edge_table(t)[0]
    lab = _groups(len(v), e)
    tl = lab[t[:, 0]]
    return [t[tl == k] for k in np.unique(tl)]


def boundary_loops(t: np.ndarray) -> list[np.ndarray]:
    """Vertex ids of each closed boundary of an open mesh, in walking order where the loop is simple."""
    e, n = _edge_table(t)
    b = e[n == 1]
    if not len(b):
        return []
    ids, flat = np.unique(b, return_inverse=True)
    pairs = flat.reshape(-1, 2)
    lab = _groups(len(ids), pairs)
    out = []
    for k in np.unique(lab):
        adj: dict[int, list[int]] = {}
        for a, c in pairs[lab[pairs[:, 0]] == k]:
            adj.setdefault(int(a), []).append(int(c))
            adj.setdefault(int(c), []).append(int(a))
        start = next(iter(adj))
        seq, prev, cur = [start], None, start
        while True:
            nxt = [x for x in adj[cur] if x != prev]
            if not nxt or nxt[0] == start or len(seq) > len(adj):
                break
            prev, cur = cur, nxt[0]
            seq.append(cur)
        if len(seq) != len(adj):  # not a simple loop: keep its vertices, unordered
            seq = list(adj)
        out.append(ids[np.array(seq)])
    return out


def flat_regions(v: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(region label per triangle, unit normal per triangle, edge -> its triangles): triangles joined across an edge
    that lie in one flat face."""
    n = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    n[ok] /= ln[ok, None]
    edges: dict[tuple[int, int], list[int]] = {}
    for i, tri in enumerate(t.tolist()):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.setdefault((a, b) if a < b else (b, a), []).append(i)
    flat_cos = math.cos(math.radians(FLAT_DEG))
    pairs = [(f[0], f[1]) for f in edges.values() if len(f) == 2 and abs(n[f[0]] @ n[f[1]]) > flat_cos]
    return _groups(len(t), np.array(pairs, dtype=np.int64).reshape(-1, 2)), n, edges


def flat_ends(v: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Boolean per triangle: the flat faces that close a solid's ends: faces whose walls all meet them at a right
    angle. On a box every face qualifies; the ends are then the smallest faces."""
    lab, n, edges = flat_regions(v, t)
    wall_sin = math.sin(math.radians(SQUARE_DEG))
    square = np.ones(lab.max() + 1, bool)
    for f in edges.values():
        if len(f) == 2 and lab[f[0]] != lab[f[1]]:
            for a, b in ((f[0], f[1]), (f[1], f[0])):
                if abs(n[a] @ n[b]) > wall_sin:
                    square[lab[a]] = False
    area = triangle_areas(v, t)
    regions = [k for k in np.unique(lab) if square[k]]
    if len(regions) < 2:
        return np.zeros(len(t), bool)
    size = {k: area[lab == k].sum() for k in regions}
    small = min(size.values())
    ends = [k for k in regions if size[k] <= 1.5 * small]
    if len(regions) == 6 and len(ends) > 2:  # a cube or a plate: nothing tells its ends from its sides
        return np.zeros(len(t), bool)
    return np.isin(lab, ends)


def round_faces(v: np.ndarray, t: np.ndarray) -> list[dict]:
    """The flat round faces of a detailed solid, largest first. A manufacturer's fitting is modelled as a closed body
    whose ports are flat discs; a socket has several nested discs at one end, so faces close together along one axis
    count once, as the outermost."""
    lab, n, _ = flat_regions(v, t)
    area = triangle_areas(v, t)
    body = v[np.unique(t)].mean(0)
    found = []
    for k in np.unique(lab):
        m = lab == k
        if m.sum() < 4:
            continue
        loops = [lp for lp in boundary_loops(t[m]) if len(lp) >= 8]
        if not loops:
            continue
        sec = max((section(v[lp]) for lp in loops), key=lambda x: x["perimeter"])
        if sec["shape"] == "round":
            found.append(dict(sec, area=float(area[m].sum()), mask=m))
    if not found:
        return []
    top = max(f["perimeter"] for f in found)
    found = [f for f in found if f["perimeter"] >= FACE_RATIO * top]
    for f in found:
        if (f["centre"] - body) @ f["normal"] < 0:
            f["normal"] = -f["normal"]
    keep: list[dict] = []
    for f in sorted(found, key=lambda x: -float((x["centre"] - body) @ x["normal"])):
        same = any(float(f["normal"] @ q["normal"]) > 0.99 and np.linalg.norm(f["centre"] - q["centre"]) < q["width"]
                   for q in keep)
        if not same:
            keep.append(f)
    for f in keep:  # the nested faces go with the wall count, not with the ports
        f["mask"] = np.logical_or.reduce([x["mask"] for x in found if float(f["normal"] @ x["normal"]) > 0.99
                                          and np.linalg.norm(f["centre"] - x["centre"]) < f["width"]])
    return keep


def _loop_normal(p: np.ndarray) -> np.ndarray:
    return np.linalg.svd(p - p.mean(0), full_matrices=False)[2][-1]


def section(p: np.ndarray) -> dict:
    """What a closed loop of points says about the section: centre, normal, perimeter, round or rectangular size."""
    seg = np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)
    per = float(seg.sum())
    w = seg + np.roll(seg, 1)
    c = (p * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else p.mean(0)
    n = _loop_normal(p)
    off = float(np.abs((p - c) @ n).max())
    r = np.linalg.norm(p - c, axis=1)
    mid = np.linalg.norm((p + np.roll(p, -1, axis=0)) / 2 - c, axis=1)  # a square's corners alone look round
    both = np.r_[r, mid]
    cv = float(both.std() / both.mean()) if both.mean() > 0 else 0.0
    if cv < ROUND_CV:
        d = 2 * float(r.max())
        return dict(centre=c, normal=n, perimeter=per, shape="round", width=d, height=d, off_plane=off)
    axes = np.linalg.svd(p - c, full_matrices=False)[2][:2]
    q = (p - c) @ axes.T
    e = np.sort(q.max(0) - q.min(0))[::-1]
    return dict(centre=c, normal=n, perimeter=per, shape="rect", width=float(e[0]), height=float(e[1]), off_plane=off)


def _ring_walk(v: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray) -> list[np.ndarray] | None:
    """Section rings from loop a to loop b, or None when the mesh is not built from equal rings."""
    if len(a) != len(b):
        return None
    e = _edge_table(t)[0]
    adj: dict[int, list[int]] = {}
    for x, y in e:
        adj.setdefault(int(x), []).append(int(y))
        adj.setdefault(int(y), []).append(int(x))
    dist = {int(i): 0 for i in a}
    front = [int(i) for i in a]
    rings = [np.array(front)]
    while front:
        nxt = []
        for x in front:
            for y in adj[x]:
                if y not in dist:
                    dist[y] = dist[x] + 1
                    nxt.append(y)
        if nxt:
            rings.append(np.array(nxt))
        front = nxt
    if any(len(r) != len(a) for r in rings) or len(rings) < 2 or set(rings[-1].tolist()) != set(b.tolist()):
        return None
    return rings


def _arc_sum(centres: np.ndarray, normals: np.ndarray) -> float:
    """Length through section centres: each step is an arc whose turn is the angle between the two sections."""
    total = 0.0
    for i in range(len(centres) - 1):
        c = float(np.linalg.norm(centres[i + 1] - centres[i]))
        d = math.acos(min(1.0, abs(float(normals[i] @ normals[i + 1]))))
        total += c * (d / 2) / math.sin(d / 2) if d > 1e-6 else c
    return total


def _field_line(v: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray | None:
    """Section centres of a tube without rings: the level lines of a harmonic field from loop a (0) to loop b (1)."""
    e = _edge_table(t)[0]
    n = len(v)
    w = np.ones(len(e))
    lap = coo_matrix((np.r_[-w, -w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    lap = lap - coo_matrix((np.asarray(lap.sum(1)).ravel(), (np.arange(n), np.arange(n))), shape=(n, n)).tocsr()
    fixed = np.zeros(n, bool)
    fixed[a] = fixed[b] = True
    val = np.zeros(n)
    val[b] = 1.0
    free = np.where(~fixed)[0]
    used = np.unique(t)
    free = free[np.isin(free, used)]
    if len(free):
        rhs = -lap[free][:, np.where(fixed)[0]] @ val[fixed]
        val[free] = spsolve(lap[free][:, free].tocsc(), rhs)
    pts = [section(v[a])["centre"]]
    for level in (np.arange(FIELD_LEVELS) + 0.5) / FIELD_LEVELS:
        lo, hi = val[e[:, 0]], val[e[:, 1]]
        cross = (lo - level) * (hi - level) < 0
        if cross.sum() >= 3:
            s = ((level - lo[cross]) / (hi[cross] - lo[cross]))[:, None]
            pts.append((v[e[cross, 0]] + s * (v[e[cross, 1]] - v[e[cross, 0]])).mean(0))
    pts.append(section(v[b])["centre"])
    return np.array(pts) if len(pts) > 2 else None


def _tube(v: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, str, np.ndarray]:
    """(length, method, axis points) of a shell with two end loops."""
    rings = _ring_walk(v, t, a, b)
    if rings is not None:
        c = np.array([section_centre(v[r]) for r in rings])
        nrm = np.array([_loop_normal(v[r]) for r in rings])
        return _arc_sum(c, nrm), "rings", c
    line = _field_line(v, t, a, b)
    if line is not None:
        return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()), "field", line
    ca, cb = section(v[a])["centre"], section(v[b])["centre"]
    return float(np.linalg.norm(cb - ca)), "chord", np.array([ca, cb])


def section_centre(p: np.ndarray) -> np.ndarray:
    return p.mean(0)


def _inside_tube(x: np.ndarray, line: np.ndarray, reach: float) -> bool:
    """x lies within reach of the axis and beside it, not beyond the tube's ends."""
    for a, b in zip(line[:-1], line[1:]):
        d = b - a
        den = float(d @ d)
        if den > 0:
            s = float((x - a) @ d) / den
            if 0 < s < 1 and np.linalg.norm(a + s * d - x) < reach:
                return True
    return False


def _clean(v: np.ndarray, loops: list[np.ndarray]) -> bool:
    """Every loop is flat and none is a hole: the loops of a plain tube."""
    secs = [section(v[lp]) for lp in loops if len(lp) >= 3]
    return bool(secs) and len(secs) == len(loops) and all(x["off_plane"] <= PLANAR_RATIO * x["width"] for x in secs)


def _real_loops(v: np.ndarray, st: np.ndarray, loops: list[np.ndarray]) -> list[np.ndarray]:
    """The loops of substance. A pinhole is small against the shell itself: the shell's thinnest extent is about its
    section, so holes are told from ends even when a shell has nothing but holes."""
    if not loops:
        return []
    c = v[np.unique(st)]
    c = c - c.mean(0)
    thin = float(np.ptp(c @ np.linalg.svd(c, full_matrices=False)[2].T, axis=0).min()) if len(c) > 2 else 0.0
    per = [section(v[lp])["perimeter"] if len(lp) >= 3 else 0.0 for lp in loops]
    floor = max(HOLE_RATIO * max(per), 0.5 * thin)
    return [lp for lp, p in zip(loops, per) if p >= floor]


def _at_faces(v: np.ndarray, wt: np.ndarray, faces: list[dict]) -> list[np.ndarray]:
    """The loops a removed end face left. With no round faces (a rectangular solid), every loop of substance. A hole
    inside a flat face is flat too, so only its place tells it from an end."""
    loops = _real_loops(v, wt, boundary_loops(wt))
    if not faces:
        return loops
    return [lp for lp in loops if any(np.linalg.norm(section(v[lp])["centre"] - f["centre"]) < f["width"] / 4
                                      for f in faces)]


def _part(v: np.ndarray, wt: np.ndarray, loops: list[np.ndarray]) -> dict:
    """An open shell whose loops are its ends."""
    ends = [dict(section(v[lp]), loop=lp) for lp in loops if len(lp) >= 3]
    body = v[np.unique(wt)].mean(0)
    for e in ends:  # the normal points out of the part
        if (e["centre"] - body) @ e["normal"] < 0:
            e["normal"] = -e["normal"]
    part = dict(t=wt, ends=ends, area=float(triangle_areas(v, wt).sum()), length=None, method=None, axis=None)
    if len(ends) == 2:
        part["length"], part["method"], part["axis"] = _tube(v, wt, ends[0]["loop"], ends[1]["loop"])
    return part


def _shell_parts(v: np.ndarray, t: np.ndarray) -> list[dict]:
    """Each connected shell as parts: wall triangles, end sections, and the axis of a two-ended tube.

    An open tube's loops are its ends. A solid's flat faces are: take them away and, for a plain extrusion, an open
    tube remains (a hollow section leaves two). What remains of a detailed body is no tube: it keeps the faces as its
    ends and has no axis of its own."""
    parts = []
    for st in shells(v, t):
        loops = boundary_loops(st)
        real = _real_loops(v, st, loops)
        faces = round_faces(v, st)
        flat = [lp for lp in real if _clean(v, [lp])]  # a crooked loop is a seam or a saddle, never an end by itself
        widest = max((section(v[lp])["perimeter"] for lp in flat), default=0.0)
        if real and not (faces and max(f["perimeter"] for f in faces) > 1.25 * widest):
            parts.append(_part(v, st, real))  # an open tube; a saddle end at a junction is kept, ports drop it later
            continue
        mask = np.logical_or.reduce([f["mask"] for f in faces]) if faces else flat_ends(v, st)
        walls = st[~mask] if mask.any() else st
        pieces = [(wt, _at_faces(v, wt, faces)) for wt in shells(v, walls)]
        if mask.any() and pieces and all(_clean(v, lp) for _, lp in pieces):
            parts += [_part(v, wt, lp) for wt, lp in pieces]
        elif faces:
            ends = [{k: f[k] for k in ("centre", "normal", "perimeter", "shape", "width", "height", "off_plane")}
                    for f in faces]
            parts.append(dict(t=walls, ends=ends, area=float(triangle_areas(v, walls).sum()), length=None,
                              method=None, axis=None))
        else:
            parts.append(dict(t=st, ends=[], area=float(triangle_areas(v, st).sum()), length=None, method=None,
                              axis=None))
    return parts


def _radius(s: dict) -> float:
    return max(s["width"], s["height"]) / 2


def _drop_inner_walls(parts: list[dict]) -> list[dict]:
    """A hollow section gives an inner wall with the same ends as the outer wall, only smaller: keep the outer."""
    keep = []
    for p in parts:
        inner = False
        for q in parts:
            if q is p or len(p["ends"]) != len(q["ends"]) or not p["ends"]:
                continue
            if all(min(np.linalg.norm(e["centre"] - f["centre"]) for f in q["ends"]) < _radius(e) * 0.2
                   and any(f["perimeter"] > e["perimeter"] * 1.001 for f in q["ends"]) for e in p["ends"]):
                inner = True
        if not inner:
            keep.append(p)
    return keep


def _ports(parts: list[dict]) -> list[dict]:
    """The ends that are ports: an end inside or against another shell of the element is an inner joint."""
    out = []
    for i, p in enumerate(parts):
        for e in p["ends"]:
            inner = False
            for j, q in enumerate(parts):
                if i == j:
                    continue
                if q["axis"] is not None and q["ends"]:
                    reach = max(_radius(f) for f in q["ends"]) * TOUCH_RATIO
                    inner = inner or _inside_tube(e["centre"], q["axis"], reach)
                for f in q["ends"]:  # shells stacked end to end: only truly coincident ends are a joint
                    inner = inner or np.linalg.norm(e["centre"] - f["centre"]) < _radius(f) * JOINT_RATIO
            if not inner and e["off_plane"] <= PLANAR_RATIO * e["width"]:
                out.append({k: e[k] for k in ("centre", "normal", "perimeter", "shape", "width", "height")})
    return _one_per_place(out)


def _one_per_place(ports: list[dict]) -> list[dict]:
    """Ends at one place facing one way are one port (walls split in two, rims stacked on a socket): the widest."""
    keep: list[dict] = []
    for p in sorted(ports, key=lambda x: -x["perimeter"]):
        if not any(float(p["normal"] @ q["normal"]) > 0.99 and np.linalg.norm(p["centre"] - q["centre"]) < q["width"]
                   for q in keep):
            keep.append(p)
    return keep


def _run_pair(ports: list[dict]) -> tuple[int, int]:
    """The two ports that face most directly away from each other; the larger sections win a tie."""
    best, pair = None, (0, 1)
    for i in range(len(ports)):
        for j in range(i + 1, len(ports)):
            score = (round(-float(ports[i]["normal"] @ ports[j]["normal"]), 2),
                     ports[i]["perimeter"] + ports[j]["perimeter"])
            if best is None or score > best:
                best, pair = score, (i, j)
    return pair


def _family(ports: list[dict], turn: float) -> str:
    n = len(ports)
    if n == 0:
        return "solid"
    if n == 1:
        return "cap"
    if n > 2:
        return {3: "tee", 4: "cross"}.get(n, "manifold")
    a, b = ports
    sizes = abs(a["perimeter"] - b["perimeter"]) / max(a["perimeter"], b["perimeter"]) > SIZE_RATIO
    if turn > TURN_DEG:
        return "reducing_bend" if sizes else "bend"
    if sizes:
        return "reducer"
    d = b["centre"] - a["centre"]
    shift = float(np.linalg.norm(d - (d @ a["normal"]) * a["normal"]))
    return "offset" if shift > OFFSET_RATIO * max(_radius(a), _radius(b)) * 2 else "straight"


def _size_text(p: dict) -> str:
    if p["shape"] == "round":
        return f"{p['width'] * 1000:.0f}"
    return f"{p['width'] * 1000:.0f}x{p['height'] * 1000:.0f}"


def measure(v: np.ndarray, t: np.ndarray) -> dict:
    """Everything the mesh of one element says. Lengths in m, surface in m2, angles in degrees."""
    v, t = weld(v, t)
    res = dict(family="empty", ports=[], centreline_m=None, run_m=None, branch_m=None, turn_deg=None, surface_m2=0.0,
               area_length_m=None, section=None, method=None, check="none", shells=0)
    if not len(t):
        return res
    parts = _drop_inner_walls(_shell_parts(v, t))
    # a shell whose two ends coincide has no length: it is a rim on another shell's end
    tube_parts = [p for p in parts if p["ends"]]
    if len(tube_parts) > 1:
        tube_parts = [p for p in tube_parts if not (p["length"] is not None and p["length"] < 1e-3)] or tube_parts
    ports = _ports(tube_parts)
    # a small part with no open end (a handle, a lug) is surface, not a port
    surface = sum(p["area"] for p in parts)
    res.update(ports=ports, surface_m2=surface, shells=len(parts))
    turn = 0.0
    if len(ports) >= 2:
        i, j = _run_pair(ports)
        turn = math.degrees(math.acos(max(-1.0, min(1.0, -float(ports[i]["normal"] @ ports[j]["normal"])))))
    res["family"] = _family(ports, turn)
    res["section"] = "/".join(_size_text(p) for p in ports) or None
    if len(ports) == 2:
        res["turn_deg"] = turn
        tubes = [p for p in tube_parts if p["length"] is not None]
        if len(tube_parts) == 1 and tubes:
            res["centreline_m"], res["method"] = tubes[0]["length"], tubes[0]["method"]
        elif tubes:
            res["centreline_m"], res["method"] = sum(p["length"] for p in tubes), "parts"
        else:
            c = float(np.linalg.norm(ports[0]["centre"] - ports[1]["centre"]))
            d = math.radians(turn)
            res["centreline_m"] = c * (d / 2) / math.sin(d / 2) if d > 1e-6 else c
            res["method"] = "ports"
        res["run_m"], res["branch_m"] = res["centreline_m"], 0.0
    elif len(ports) > 2:
        i, j = _run_pair(ports)
        a, b = ports[i]["centre"], ports[j]["centre"]
        axis = b - a
        run = float(np.linalg.norm(axis))
        u = axis / run if run else axis
        branch = 0.0
        for k, p in enumerate(ports):
            if k not in (i, j):
                d = p["centre"] - a
                branch += float(np.linalg.norm(d - (d @ u) * u))
        res.update(run_m=run, branch_m=branch, centreline_m=run + branch, turn_deg=turn, method="ports")
    elif len(ports) == 1:
        p = ports[0]
        depth = float(np.abs((v[np.unique(t)] - p["centre"]) @ p["normal"]).max())
        res.update(centreline_m=depth, run_m=depth, branch_m=0.0, method="depth")
    else:
        c = v[np.unique(t)]
        c = c - c.mean(0)
        e = c @ np.linalg.svd(c, full_matrices=False)[2].T
        res.update(centreline_m=float((e.max(0) - e.min(0)).max()), method="extent")
    if ports:
        pair = ports if len(ports) <= 2 else [ports[k] for k in _run_pair(ports)]
        per = float(np.mean([p["perimeter"] for p in pair]))
        res["area_length_m"] = surface / per if per else None
    if len(ports) == 2 and res["area_length_m"]:
        c, s = res["centreline_m"], res["area_length_m"]
        c = math.hypot(c, (_radius(ports[0]) - _radius(ports[1])))  # the surface of a cone follows its slant
        res["check"] = "agree" if abs(c - s) <= AGREE_RATIO * max(c, s) else "differ"
    return res


def settle_covering(own: dict, host: dict | None) -> dict:
    """The length of a covering (an insulation jacket) from its own shape and the element it covers.

    A jacket is often not a clean tube: too thick for its bend it folds over itself, on a tee it may be a short sleeve
    or several pieces. The element underneath keeps the true shape. So the jacket's own measure stands only when it
    is the same family as the host and its two lengths agree (a jacket may cover part of a duct); otherwise the host's
    measure stands. Without a host the jacket stands alone."""
    if not host or host.get("centreline_m") is None:
        return dict(own, source="own")
    if own.get("family") == host.get("family") and own.get("check") == "agree":
        return dict(own, source="own")
    out = dict(own)
    for k in ("family", "centreline_m", "run_m", "branch_m", "turn_deg"):
        out[k] = host.get(k)
    out["source"] = "host"
    return out


def connections(ports: "list[tuple[str, dict]]", gap_m: float = 0.01) -> list[tuple[str, str, float]]:
    """Which elements meet: two ports of different elements at one point, facing each other, with sections of about
    the same size. (element a, element b, gap in m)."""
    from scipy.spatial import cKDTree

    if len(ports) < 2:
        return []
    xyz = np.array([p["centre"] for _, p in ports])
    out = []
    for i, j in sorted(cKDTree(xyz).query_pairs(gap_m)):
        (a, pa), (b, pb) = ports[i], ports[j]
        if a == b or float(pa["normal"] @ pb["normal"]) > -0.9:
            continue
        if abs(pa["perimeter"] - pb["perimeter"]) > 0.25 * max(pa["perimeter"], pb["perimeter"]):
            continue
        out.append((a, b, float(np.linalg.norm(xyz[i] - xyz[j]))))
    return out
