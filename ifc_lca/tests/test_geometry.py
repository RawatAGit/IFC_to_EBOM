"""The geometry engine against shapes whose answers are known exactly (no IFC, no model calls)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ifc_lca.mep import geometry as g


def ring(c, n1, n2, r, k=16):
    a = np.arange(k) / k * 2 * math.pi
    return np.asarray(c) + r * (np.cos(a)[:, None] * np.asarray(n1) + np.sin(a)[:, None] * np.asarray(n2))


def loft(rings, close=False):
    """Triangles joining equal rings. close=True adds flat end faces, which makes a solid."""
    k = len(rings[0])
    v = np.vstack(rings)
    t = []
    for i in range(len(rings) - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            c, d = a + k, b + k
            t += [(a, b, c), (b, d, c)]
    if close:
        n = len(v)
        v = np.vstack([v, rings[0].mean(0), rings[-1].mean(0)])
        for j in range(k):
            t.append((n, (j + 1) % k, j))
            t.append((n + 1, (len(rings) - 1) * k + j, (len(rings) - 1) * k + (j + 1) % k))
    return v, np.array(t)


def tube(length=2.0, r=0.1, k=16, close=False):
    return loft([ring((0, 0, z), (1, 0, 0), (0, 1, 0), r, k) for z in (0, length)], close)


def bend(deg, radius, r=0.1, steps=4, k=16):
    rs = []
    for s in np.linspace(0, math.radians(deg), steps + 1):
        c = (radius * (1 - math.cos(s)), 0, radius * math.sin(s))
        rs.append(ring(c, (math.cos(s), 0, -math.sin(s)), (0, 1, 0), r, k))
    return loft(rs)


def merge(*meshes):
    vs, ts, off = [], [], 0
    for v, t in meshes:
        vs.append(v)
        ts.append(t + off)
        off += len(v)
    return np.vstack(vs), np.vstack(ts)


def test_straight_tube_open_and_as_a_solid():
    for mesh in (tube(), tube(close=True)):
        m = g.measure(*mesh)
        assert m["family"] == "straight" and len(m["ports"]) == 2
        assert m["centreline_m"] == pytest.approx(2.0, abs=1e-6)
        assert m["check"] == "agree"


@pytest.mark.parametrize("deg", [15, 30, 45, 60, 90])
def test_bend_length_is_the_arc_not_the_extent(deg):
    m = g.measure(*bend(deg, radius=0.2))
    assert m["family"] == "bend"
    assert m["turn_deg"] == pytest.approx(deg, abs=0.01)
    assert m["centreline_m"] == pytest.approx(math.radians(deg) * 0.2, rel=1e-3)
    assert m["method"] == "rings"


def test_bend_length_does_not_grow_with_insulation_thickness():
    thin = g.measure(*bend(90, radius=0.2, r=0.109))["centreline_m"]
    thick = g.measure(*bend(90, radius=0.2, r=0.19))["centreline_m"]
    assert thin == pytest.approx(thick, rel=1e-3)


def test_bend_without_rings_is_measured_by_the_field():
    v, t = bend(90, radius=0.5, steps=8)
    extra, tris = [], []
    for a, b, c in t:  # split every triangle at its centre: no equal rings remain
        i = len(v) + len(extra)
        extra.append(v[[a, b, c]].mean(0))
        tris += [(a, b, i), (b, c, i), (c, a, i)]
    m = g.measure(np.vstack([v, extra]), np.array(tris))
    assert m["method"] == "field"
    assert m["centreline_m"] == pytest.approx(math.pi / 2 * 0.5, rel=0.03)


def test_reducer_keeps_both_sizes():
    m = g.measure(*loft([ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1), ring((0, 0, 0.3), (1, 0, 0), (0, 1, 0), 0.05)]))
    assert m["family"] == "reducer" and m["centreline_m"] == pytest.approx(0.3, abs=1e-6)
    assert sorted(round(p["width"], 3) for p in m["ports"]) == [0.1, 0.2]


def test_rectangular_section_is_recognised():
    sq = np.array([(-.25, -.1, 0), (.25, -.1, 0), (.25, .1, 0), (-.25, .1, 0)])
    m = g.measure(*loft([sq, sq + (0, 0, 1.5)]))
    assert m["family"] == "straight" and m["centreline_m"] == pytest.approx(1.5, abs=1e-6)
    assert m["ports"][0]["shape"] == "rect"
    assert (m["ports"][0]["width"], m["ports"][0]["height"]) == pytest.approx((0.5, 0.2), abs=1e-6)


def test_tee_from_two_shells_has_three_ports_and_a_measured_branch():
    run = tube(1.0, 0.1)
    branch = loft([ring((0, 0.1, 0.5), (1, 0, 0), (0, 0, 1), 0.05), ring((0, 0.3, 0.5), (1, 0, 0), (0, 0, 1), 0.05)])
    m = g.measure(*merge(run, branch))
    assert m["family"] == "tee" and len(m["ports"]) == 3
    assert m["run_m"] == pytest.approx(1.0, abs=1e-6)
    assert m["branch_m"] == pytest.approx(0.3, abs=1e-6)


def test_cap_has_one_port_and_a_depth():
    rs = [ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1), ring((0, 0, 0.05), (1, 0, 0), (0, 1, 0), 0.1)]
    v, t = loft(rs)
    n = len(v)
    v = np.vstack([v, [(0, 0, 0.05)]])
    t = np.vstack([t, [(n, 16 + j, 16 + (j + 1) % 16) for j in range(16)]])
    m = g.measure(v, t)
    assert m["family"] == "cap" and m["centreline_m"] == pytest.approx(0.05, abs=1e-6)


def test_hollow_solid_keeps_the_outer_wall_only():
    outer = tube(1.0, 0.1)
    inner = tube(1.0, 0.08)
    m = g.measure(*merge(outer, inner))
    assert len(m["ports"]) == 2 and m["ports"][0]["width"] == pytest.approx(0.2, abs=1e-6)
    assert m["surface_m2"] == pytest.approx(g.measure(*outer)["surface_m2"])


def test_duplicate_vertices_are_welded():
    v, t = tube()
    v2 = v[t].reshape(-1, 3)  # every triangle has its own three vertices, as some kernels return
    t2 = np.arange(len(v2)).reshape(-1, 3)
    assert g.measure(v2, t2)["family"] == "straight"


def test_disagreement_is_reported():
    """A lid on a tube adds surface that no centreline explains: the two lengths differ, and the element says so."""
    assert g.measure(*tube(1.0))["check"] == "agree"
    lid_rings = [ring((0, 0.3, z), (1, 0, 0), (0, 0, 1), 0.3) for z in (0.0, 0.01)]
    v, t = merge(tube(1.0), loft(lid_rings, close=True))
    m = g.measure(v, t)
    assert m["check"] == "differ" and m["centreline_m"] == pytest.approx(1.0, abs=1e-6)


def test_connections_join_facing_ports_of_equal_size():
    a = g.measure(*tube(1.0))["ports"]
    b = g.measure(*tube(1.0))["ports"]
    for p in b:
        p["centre"] = p["centre"] + np.array([0, 0, 1.0])
    pairs = g.connections([("a", p) for p in a] + [("b", p) for p in b])
    assert [(x, y) for x, y, _ in pairs] == [("a", "b")]


def test_a_handle_is_not_a_port():
    """A small lug beside a cap is a shell with an open, crooked edge: it adds surface, not a port."""
    cap = g.measure(*tube(0.05))["ports"]
    lug_v = np.array([(0, 0, .1), (.05, 0, .12), (.05, .03, .1), (0, .03, .12)], float)
    v, t = merge(tube(0.05), (lug_v, np.array([(0, 1, 2), (0, 2, 3)])))
    assert len(g.measure(v, t)["ports"]) == len(cap)


def test_reducer_built_from_two_shells():
    a = tube(0.05, 0.1)
    b = loft([ring((0, 0, -0.04), (1, 0, 0), (0, 1, 0), 0.06), ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1)])
    m = g.measure(*merge(a, b))
    assert m["family"] == "reducer" and m["centreline_m"] == pytest.approx(0.09, abs=1e-6)


def test_rim_with_no_length_does_not_hide_the_ports():
    v, t = bend(90, radius=0.2)
    rim = loft([ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1), ring((0, 0, 1e-5), (1, 0, 0), (0, 1, 0), 0.1)])
    m = g.measure(*merge((v, t), rim))
    assert m["family"] == "bend" and m["centreline_m"] == pytest.approx(math.pi / 2 * 0.2, rel=1e-3)


def test_thin_plate_is_a_solid():
    q = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, .01), (1, 0, .01), (1, 1, .01), (0, 1, .01)], float)
    t = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
                  (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    assert g.measure(q, t)["family"] == "solid"


def test_long_box_is_a_straight_duct():
    sq = np.array([(-.25, -.1, 0), (.25, -.1, 0), (.25, .1, 0), (-.25, .1, 0)])
    v = np.vstack([sq, sq + (0, 0, 3.0)])
    t = np.array([(0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7),
                  (2, 7, 6), (3, 0, 4), (3, 4, 7)])
    m = g.measure(v, t)
    assert m["family"] == "straight" and m["centreline_m"] == pytest.approx(3.0, abs=1e-6)


def test_folded_jacket_takes_its_hosts_length():
    host = g.measure(*bend(90, radius=0.2))
    folded = dict(family="reducer", centreline_m=0.03, check="differ", run_m=0.03, branch_m=0.0, turn_deg=0.0)
    s = g.settle_covering(folded, host)
    assert s["source"] == "host" and s["family"] == "bend" and s["centreline_m"] == host["centreline_m"]


def test_clean_jacket_on_part_of_a_duct_keeps_its_own_length():
    host = g.measure(*tube(3.0))
    own = g.measure(*tube(1.0, 0.13))
    s = g.settle_covering(own, host)
    assert s["source"] == "own" and s["centreline_m"] == pytest.approx(1.0, abs=1e-6)


def sealed_bend(deg=90, radius=0.3, r=0.1, pinholes=True):
    """A manufacturer's fitting: a closed body with flat disc ends, fine round section, a few pinholes in the wall."""
    v, t = bend(deg, radius, r, steps=8, k=48)
    n, top = len(v), 8 * 48
    v = np.vstack([v, v[:48].mean(0), v[top:top + 48].mean(0)])
    caps = [(n, (j + 1) % 48, j) for j in range(48)] + [(n + 1, top + j, top + (j + 1) % 48) for j in range(48)]
    t = np.vstack([t, caps])
    return (v, np.delete(t, [100, 300, 500], axis=0)) if pinholes else (v, t)


def test_detailed_solid_takes_its_ports_from_flat_round_faces():
    m = g.measure(*sealed_bend())
    assert m["family"] == "bend" and len(m["ports"]) == 2
    assert m["turn_deg"] == pytest.approx(90, abs=0.01)
    assert m["centreline_m"] == pytest.approx(math.pi / 2 * 0.3, rel=0.01)
    assert m["ports"][0]["width"] == pytest.approx(0.2, abs=1e-3)


def test_open_cap_is_not_read_as_a_solid():
    """An open tube closed by a disc: the disc is the closed end, the open loop the one port."""
    v, t = tube(0.05, k=48)
    n = len(v)
    v = np.vstack([v, [(0, 0, 0.05)]])
    t = np.vstack([t, [(n, 48 + j, 48 + (j + 1) % 48) for j in range(48)]])
    assert g.measure(v, t)["family"] == "cap"


def test_socket_rim_is_the_port_of_a_body_with_rims():
    """A fitting with a thin rim shell on each end: the rims' outer faces are the ports."""
    a = loft([ring((0, 0, -0.01), (1, 0, 0), (0, 1, 0), 0.11, 48), ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.11, 48)], True)
    b = loft([ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1, 48), ring((0, 0, 0.5), (1, 0, 0), (0, 1, 0), 0.1, 48)], True)
    c = loft([ring((0, 0, 0.5), (1, 0, 0), (0, 1, 0), 0.11, 48), ring((0, 0, 0.51), (1, 0, 0), (0, 1, 0), 0.11, 48)], True)
    m = g.measure(*merge(a, b, c))
    assert len(m["ports"]) == 2 and m["family"] == "straight"
    assert m["centreline_m"] == pytest.approx(0.52, abs=1e-3)


def test_washer_reducer_with_nothing_else_is_still_a_reducer():
    m = g.measure(*loft([ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.014), ring((0, 0, 0.001), (1, 0, 0), (0, 1, 0), 0.012)]))
    assert m["family"] == "reducer" and len(m["ports"]) == 2


def test_narrow_branch_on_a_detailed_tee_keeps_its_port():
    """A branch half the main's diameter has a quarter of its area; its disc is still a port."""
    run = loft([ring((0, 0, 0), (1, 0, 0), (0, 1, 0), 0.1, 48), ring((0, 0, 0.5), (1, 0, 0), (0, 1, 0), 0.1, 48)], True)
    br = loft([ring((0, 0.09, 0.25), (1, 0, 0), (0, 0, 1), 0.05, 48), ring((0, 0.3, 0.25), (1, 0, 0), (0, 0, 1), 0.05, 48)], True)
    m = g.measure(*merge(run, br))
    assert m["family"] == "tee" and len(m["ports"]) == 3


def test_a_hole_inside_a_flat_face_is_not_an_end():
    """A closed body whose end disc has a small hole in it: the hole is a flat loop, but no port."""
    v, t = sealed_bend(pinholes=False)
    n = len(v)
    centre = v[-2]  # the first end disc's centre: replace its fan by an outer ring, an inner ring and a hole
    inner = centre + 0.3 * (v[:48] - centre)
    v = np.vstack([v, inner])
    fan = [i for i, x in enumerate(t.tolist()) if n - 2 in x]
    keep = np.delete(t, fan, axis=0)
    ring_t = [(j, n + j, (j + 1) % 48) for j in range(48)] + [((j + 1) % 48, n + j, n + (j + 1) % 48) for j in range(48)]
    plug = [(n - 2, n + (j + 1) % 48, n + j) for j in range(1, 48)]  # one triangle left out: the hole
    m = g.measure(v, np.vstack([keep, ring_t, plug]))
    assert m["family"] == "bend" and len(m["ports"]) == 2


def test_ports_at_one_place_count_once():
    a = dict(centre=np.zeros(3), normal=np.array([0, 0, 1.0]), width=0.2, perimeter=0.6)
    b = dict(centre=np.array([0, 0, 0.01]), normal=np.array([0, 0, 1.0]), width=0.2, perimeter=0.5)
    assert len(g._one_per_place([a, b])) == 1


def test_geometry_tables_settle_jackets_and_find_joints(tmp_path):
    from ifc_lca.mep import facts

    a, b = tube(1.0), tube(1.0)
    b = (b[0] + (0, 0, 1.0), b[1])
    folded = (np.array([(0, 0, .1), (.01, 0, .1), (.01, .01, .1), (0, .01, .1)], float), np.array([(0, 1, 2), (0, 2, 3)]))
    meshes = {"step:1": a, "step:2": b, "step:3": folded}
    geo, ports, joints = facts.geometry_tables(meshes, {"step:3": "step:1"})
    assert geo.loc["step:1", "geom:family"] == "straight" and geo.loc["step:1", "geom:ports"] == 2
    assert geo.loc["step:3", "geom:source"] == "host"
    assert geo.loc["step:3", "geom:centreline_m"] == pytest.approx(1.0, abs=1e-6)
    assert set(ports.token) == {"step:1", "step:2", "step:3"} or set(ports.token) == {"step:1", "step:2"}
    assert [(x.a, x.b) for x in joints.itertuples()] == [("step:1", "step:2")]
    p = tmp_path / "m.npz"
    facts.save_meshes(p, meshes)
    z = np.load(p)
    assert z["verts"].shape == (len(a[0]) + len(b[0]) + 4, 3) and list(z["tokens"]) == list(meshes)
