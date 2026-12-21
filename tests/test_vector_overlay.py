"""Headless tests of the overlay drawing shared by the deformation field and
the result overlays of add-on tools (cerr.viewer.vector_overlay)."""
import numpy as np
import pytest


def test_overlay_to_3d_scalar_map_point_cloud():
    """overlayTo3D turns a scalar-map overlay (speed/rate/peclet) into a colour-
    coded point cloud at the ROI voxels (so maps render in 3-D, not just 2-D)."""
    from cerr.viewer import vector_overlay as vov
    scanShape = (30, 28, 16)
    xV = np.linspace(0, 2.9, 28)
    yV = np.linspace(4, 0, 30)
    zV = np.linspace(0, 2.0, 16)
    map3 = np.zeros(scanShape)
    map3[8:16, 6:14, 4:10] = np.arange(8 * 8 * 6).reshape(8, 8, 6) + 1.0
    geom = vov.overlayTo3D({"map3": map3, "view": "speed"}, xV, yV, zV)
    assert geom is not None and "scalar" in geom
    g = geom["scalar"]
    assert g["points"].shape[0] == g["vals"].shape[0] == 8 * 8 * 6
    assert g["vals"].min() > 0 and np.all(np.isfinite(g["points"]))
    # points lie at ROI voxel physical coords (inside the FOV)
    assert g["points"][:, 0].min() >= min(xV) and g["points"][:, 0].max() <= max(xV)


def test_growPathline_keeps_the_path_from_its_seed():
    """Growth shows the trajectory travelled SO FAR, from the seed, not the leg
    walked during the current interval."""
    from cerr.viewer.vector_overlay import growPathline

    pts = np.column_stack([np.arange(11.0), np.zeros(11), np.zeros(11)])
    vals = np.arange(11.0)
    got, gv = growPathline(pts, vals, 0.5)
    assert np.array_equal(got, pts[:6])              # leading half, from vertex 0
    assert np.array_equal(gv, vals[:6])
    assert np.array_equal(got[0], pts[0])            # always anchored at the seed
    whole, _ = growPathline(pts, vals, 1.0)
    assert np.array_equal(whole, pts)
    stub, _ = growPathline(pts, vals, 0.0)           # still drawable at t=0
    assert stub.shape[0] == 2 and np.array_equal(stub[0], pts[0])


def test_3d_end_cone_terminates_on_the_path_tip():
    """3-D counterpart of the 2-D end-arrow fix: the cone must END on the
    path's last vertex, pointing back along it. ``pv.Cone`` centers on its
    centroid, which straddled the tip - the head stuck out half its length
    beyond where the particle actually went."""
    pv = pytest.importorskip("pyvista")
    from cerr.viewer.pycerr_gui.common import (_PATH_CONE_FRAC,
                                               _PATH_CONE_RADIUS)

    tip = 5.0
    ep = pv.PolyData(np.array([[tip, 0.0, 0.0]]))
    ep["dir"] = np.array([[1.0, 0.0, 0.0]])           # travelling +x
    ep["clen"] = np.array([_PATH_CONE_FRAC * 4.0])
    ep.set_active_vectors("dir")
    cones = ep.glyph(orient="dir", scale="clen", factor=1.0,
                     geom=pv.Cone(center=(-0.5, 0.0, 0.0),
                                  direction=(1.0, 0.0, 0.0),
                                  radius=_PATH_CONE_RADIUS, height=1.0,
                                  resolution=12))
    lo, hi = cones.bounds[0], cones.bounds[1]
    assert abs(hi - tip) < 1e-6, hi                   # apex ON the tip
    assert lo < tip                                   # body back along the path
    assert abs((tip - lo) - _PATH_CONE_FRAC * 4.0) < 1e-6   # scaled per path


def test_3d_pathline_arrow_lies_on_the_last_segment():
    """The matplotlib 3-D fallback draws its arrow on the path's own final
    segment, like the 2-D overlay - not as a stroke of some other length."""
    from cerr.viewer import vector_overlay as vov

    nVert = 9
    t = np.linspace(0, 1, nVert)
    segs = [np.column_stack([2 + 6 * t, 3 + 2 * np.sin(4 * t),
                             np.full(nVert, 4.0)]),
            np.column_stack([5 + 2 * t, 6 + 3 * t, np.full(nVert, 4.0)])]
    ov = {"view": "pathlines", "segs": (segs, np.ones(2)),
          "pathVertVals": [np.linspace(0.5, 2.0, nVert)] * 2,
          "subsample": 1, "grow": 1.0}
    geom = vov.overlayTo3D(ov, np.arange(12.0), np.arange(12.0),
                           np.arange(9.0))
    paths, ends = geom["paths"], np.asarray(geom["pathEnd"])
    assert len(paths) == 2
    for p, e in zip(paths, ends):
        assert np.allclose(e, p[-1])                  # the marker anchors here
        d = p[-1] - p[-2]                             # ... along the last
        assert np.linalg.norm(d) > 0                  # drawn segment


def test_arrow_heads_follow_the_length_scale():
    """Quiver head sizes are multiples of the shaft WIDTH - an axes fraction -
    so they do not follow the arrow's data length. Without scaling them, a 10x
    'length x' drew 10x longer arrows with the same pinprick head and a 0.2x
    one drew stubs that were nearly all head."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.quiver import Quiver
    from cerr.viewer import vector_overlay as vov

    shape = (16, 16, 4)
    k = 2
    xV = np.arange(shape[1], dtype=float)
    yV = np.arange(shape[0], dtype=float)
    ext = [xV[0], xV[-1], yV[-1], yV[0]]
    comps = [np.zeros(shape), np.ones(shape), np.zeros(shape)]

    def head(lengthScale):
        """The head dims the STYLE asks for (before the per-view cap)."""
        kw = vov._arrowStyle(2.0, lengthScale)
        return (np.array([kw["headwidth"], kw["headlength"],
                          kw["headaxislength"]]), kw["width"])

    base, wBase = head(1.0)
    big, wBig = head(2.0)
    small, wSmall = head(0.5)
    # LINEAR growth: a 2x longer arrow asks for a 2x head. It was briefly sqrt
    # damped, which made x2 barely change the head at all.
    assert np.allclose(big, base * 2.0), (big, base)
    assert np.allclose(small, base * 0.5), (small, base)
    # the SHAFT width is the line-width control's business, not the length's
    assert wBig == wBase == wSmall

    lo, hi = vov._ARROW_HEAD_SCALE
    assert np.allclose(head(hi)[0], base * hi)        # linear up to the clamp
    assert np.allclose(head(1000.0)[0], base * hi)    # ... then flat
    assert np.allclose(head(0.001)[0], base * lo)
    # what actually reaches the canvas is additionally capped against the
    # arrows on screen - see test_vector_head_cannot_dwarf_the_arrow_it_ends

    # line width scales the shaft, independently of the head
    assert abs(vov._arrowStyle(4.0)["width"]
               - 2.0 * vov._arrowStyle(2.0)["width"]) < 1e-12


def test_arrow_heads_are_readable_at_the_default_size():
    """The head multipliers are relative to a very thin shaft, so they have to
    be generous to be picked out at typical zoom - but stay narrow enough not
    to blot out the anatomy underneath."""
    from cerr.viewer import vector_overlay as vov

    kw = vov._arrowStyle(1.0)
    assert kw["headwidth"] >= 7.0            # raised twice from the original 4
    assert kw["headlength"] > kw["headaxislength"] > kw["headwidth"]
    assert kw["headwidth"] <= 9.0            # still a narrow head, not a blob
    assert abs(kw["width"] - vov._NARROW_ARROW["width"]) < 1e-12


def test_3d_pathlines_obey_the_colour_reduction():
    """The 'reduce' control has to mean the same thing in 3-D: a statistic
    gives each path ONE colour, 'along path' shades it per vertex. 3-D used to
    always shade per vertex, so switching to median/mean/max changed nothing
    there and every path carried the full colour range along its length."""
    from cerr.viewer import vector_overlay as vov

    nVert, nSeed = 9, 4
    t = np.linspace(0, 1, nVert)
    segs, vert = [], []
    for i in range(nSeed):
        segs.append(np.column_stack([2 + 5 * t, np.full(nVert, 3.0 + i),
                                     np.full(nVert, 4.0)]))
        vert.append(np.linspace(0.5 + i, 2.5 + i, nVert))   # accelerating
    vert = np.asarray(vert)
    stat = {"median": vert.mean(1), "mean": vert.mean(1), "max": vert.max(1)}
    base = {"view": "pathlines", "segs": (segs, np.ones(nSeed)),
            "pathVertVals": vert, "pathStat": stat, "subsample": 1,
            "grow": 1.0}
    xV = np.arange(12.0)
    yV = np.arange(12.0)
    zV = np.arange(9.0)

    # a statistic -> one constant colour value per path, equal to the statistic
    for key in ("median", "mean", "max"):
        geom = vov.overlayTo3D(dict(base, pathColorBy=key), xV, yV, zV)
        vals = geom["pathVals"]
        assert len(vals) == nSeed
        for i, v in enumerate(vals):
            assert np.allclose(v, stat[key][i]), (key, i)

    # 'along path' keeps the per-vertex samples
    geom = vov.overlayTo3D(dict(base, pathColorBy="along path"), xV, yV, zV)
    for i, v in enumerate(geom["pathVals"]):
        assert np.ptp(v) > 0, i
        assert np.allclose(v, vert[i])

    # the end markers take the path's colour too
    geom = vov.overlayTo3D(dict(base, pathColorBy="max"), xV, yV, zV)
    ends = np.array([v[-1] for v in geom["pathVals"]])
    assert np.allclose(ends, stat["max"])


def test_3d_direction_cones_are_dropped_at_high_path_density():
    """One solid cone per path is readable at a few hundred paths and is pure
    clutter at ten thousand - it hides the paths it annotates."""
    import inspect
    from cerr.viewer.pycerr_gui.common import _PATH_CONE_MAX
    from cerr.viewer.pycerr_gui.main_window import PyCerrViewer

    assert 200 <= _PATH_CONE_MAX <= 20000
    for fn in (PyCerrViewer._add_overlay_3d_vtk, PyCerrViewer._add_overlay_3d_mpl):
        src = inspect.getsource(fn)
        assert 'if "pathEnd" in geom and len(geom["paths"]) <= _PATH_CONE_MAX:'\
            in src, fn.__name__
    # the paths themselves are always drawn, whatever the density
    assert '"paths" in geom' in inspect.getsource(
        PyCerrViewer._add_overlay_3d_vtk)


def test_capped_head_never_shrinks_below_the_shaft():
    """The hard ceiling used to shrink ONLY the head dims, which are multiples
    of the shaft width - on a wide FOV with fine voxels (2 voxels of ceiling
    over a 30 cm axis) that left headlength ~1.5x width, i.e. a head narrower
    than the shaft carrying it, and the arrows drew as bare line segments
    (user-reported: "arrows have disappeared from velocity and flux vectors").
    The head stops at a legibility floor and the ceiling yields there, leaving
    a head that is still readable - and the shaft width, which "line w" owns,
    is never touched."""
    from cerr.viewer import vector_overlay as vov

    base = vov._arrowStyle(2.0, 1.0)
    for spanH, ceil in ((30.0, 0.2), (12.0, 0.1), (60.0, 0.2), (12.0, 0.4)):
        kw = vov._capHead(base, ceil, spanH)
        headData = kw["headlength"] * kw["width"] * spanH
        floorData = vov._HEAD_MIN_LENGTH_MULT * kw["width"] * spanH
        assert headData <= max(ceil, floorData) + 1e-9, (spanH, ceil)
        # a head is still a head: several shaft widths long, narrow shape kept
        assert kw["headlength"] >= vov._HEAD_MIN_LENGTH_MULT - 1e-6, (spanH, ceil)
        assert kw["headlength"] > kw["headaxislength"] > kw["headwidth"] > 1.0
        assert kw["width"] == base["width"]   # "line w" is left alone

    # a ceiling that does not bind leaves the style untouched
    assert vov._capHead(base, 10.0, 1.0) == base


def test_head_ceiling_is_two_of_the_scans_finest_voxels():
    """The hard ceiling is not a fixed millimetre count - it is 2x the scan's
    FINEST voxel, because the heads annotate that data and a fixed number is
    either huge on a fine scan or invisible on a coarse one."""
    from types import SimpleNamespace
    from cerr.viewer import vector_overlay as vov
    from cerr.viewer.pycerr_gui.main_window import PyCerrViewer

    class _Stub:
        overlay_head_ceiling = PyCerrViewer.overlay_head_ceiling
    st = _Stub()

    # anisotropic: the FINEST spacing wins
    st.planC = SimpleNamespace(scan=[SimpleNamespace(
        getScanSpacing=lambda: np.array([0.08, 0.08, 0.3]))])
    st.scanNum = 0
    assert abs(st.overlay_head_ceiling() - vov._HEAD_MAX_VOXELS * 0.08) < 1e-12

    # a coarser scan gets a proportionally bigger head budget
    st.planC = SimpleNamespace(scan=[SimpleNamespace(
        getScanSpacing=lambda: np.array([0.5, 0.5, 0.5]))])
    assert abs(st.overlay_head_ceiling() - vov._HEAD_MAX_VOXELS * 0.5) < 1e-12

    # the DISPLAYED scan is the one measured
    st.planC = SimpleNamespace(scan=[
        SimpleNamespace(getScanSpacing=lambda: np.array([0.1, 0.1, 0.1])),
        SimpleNamespace(getScanSpacing=lambda: np.array([0.4, 0.4, 0.4]))])
    st.scanNum = 1
    assert abs(st.overlay_head_ceiling() - vov._HEAD_MAX_VOXELS * 0.4) < 1e-12

    # unusable geometry falls back rather than raising
    st.planC = SimpleNamespace(scan=[SimpleNamespace(
        getScanSpacing=lambda: np.array([0.0, np.nan, 0.0]))])
    st.scanNum = 0
    assert st.overlay_head_ceiling() == vov._HEAD_MAX_FALLBACK_CM
    st.planC = SimpleNamespace(scan=[])
    assert st.overlay_head_ceiling() == vov._HEAD_MAX_FALLBACK_CM


def test_every_renderer_obeys_the_head_ceiling():
    """The ceiling has to be global. The 2-D overlay honoured it while the 3-D
    glyph renderers did not: their heads are a FRACTION of each arrow
    (`tip_length` / `arrow_length_ratio`), so a long arrow got a proportionally
    long head and the cap looked like it was not applied at all."""
    import inspect
    from cerr.viewer import vector_overlay as vov
    from cerr.viewer.pycerr_gui.main_window import PyCerrViewer

    # the fraction is clamped against the LONGEST arrow, so every head - not
    # merely the typical one - lands at or under the ceiling
    for ceil in (0.05, 0.2, 1.0):
        for maxLen in (0.01, 0.5, 5.0, 50.0):
            f = vov.capTipFraction(0.4, maxLen, ceil)
            assert f * maxLen <= ceil + 1e-12, (ceil, maxLen)
            assert f <= 0.4
        assert vov.capTipFraction(0.4, 0.0, ceil) == 0.4   # nothing drawn yet
        assert vov.capTipFraction(0.4, 1e9, ceil) > 0      # never zero
        assert vov.capTipFraction(0.4, ceil, ceil) == 0.4  # short arrows intact

    # ... and each 3-D site actually routes through it, with the overlay's own
    # ceiling rather than the fallback
    for fn in (PyCerrViewer._add_overlay_3d_vtk, PyCerrViewer._add_overlay_3d_mpl):
        src = inspect.getsource(fn)
        assert "capTipFraction" in src, fn.__name__
        assert "headCeil = _headCeiling(ov)" in src, fn.__name__
