"""Visual -> MB Pass 1: Nonlinear/spherical left-eye registration and anchor audit.

Tests whether removing the flat-affine Mollweide distortion or including
unfiltered (>=1 contact) left-eye column anchors reduces held-out 5-fold
localization error below the 1.0 ray-spacing target.
"""
from pathlib import Path
import json
import math
import subprocess
import sys

import numpy as np

from . import fafb_audit as fafb
from .registration import CACHE, COLUMN_SHA, left_columns
from .visual_fields import reconstruct, tables
from behavior.screens import write

OUT = Path("results/registration-002")


def inverse_mollweide(xy):
    """Invert unit-radius Mollweide coordinates (x in [-2, 2], y in [-1, 1]) to 3D unit vectors.

    The published lobula_eye_map uses Moll_x in [-2, 2], Moll_y in [-1, 1]
    (i.e. normalized by sqrt(2) * R). We invert via:
        theta = arcsin(clip(y, -1, 1))
        lat   = arcsin(clip((2*theta + sin(2*theta)) / pi, -1, 1))
        lon   = (pi / 2) * x / cos(theta)
    """
    xy = np.asarray(xy, dtype=float)
    x = xy[:, 0]
    y = np.clip(xy[:, 1], -1.0 + 1e-12, 1.0 - 1e-12)
    theta = np.arcsin(y)
    cos_t = np.maximum(np.cos(theta), 1e-12)
    sin_lat = np.clip((2.0 * theta + np.sin(2.0 * theta)) / math.pi, -1.0, 1.0)
    lat = np.arcsin(sin_lat)
    lon = (math.pi / 2.0) * x / cos_t
    cos_lat = np.cos(lat)
    return np.stack([cos_lat * np.cos(lon), cos_lat * np.sin(lon), np.sin(lat)], axis=1)


def forward_mollweide(xyz):
    """Project 3D unit vectors back to normalized Mollweide (x in [-2, 2], y in [-1, 1])."""
    xyz = np.asarray(xyz, dtype=float)
    xyz = xyz / np.maximum(np.linalg.norm(xyz, axis=1, keepdims=True), 1e-12)
    lat = np.arcsin(np.clip(xyz[:, 2], -1.0, 1.0))
    lon = np.arctan2(xyz[:, 1], xyz[:, 0])
    # Solve 2*theta + sin(2*theta) = pi * sin(lat) via Newton iterations.
    rhs = math.pi * np.sin(lat)
    theta = lat.copy()
    for _ in range(12):
        f = 2.0 * theta + np.sin(2.0 * theta) - rhs
        df = 2.0 + 2.0 * np.cos(2.0 * theta)
        theta = theta - np.where(np.abs(df) > 1e-12, f / np.where(np.abs(df) > 1e-12, df, 1.0), 0.0)
    theta = np.clip(theta, -math.pi / 2.0, math.pi / 2.0)
    x = (2.0 / math.pi) * lon * np.cos(theta)
    y = np.sin(theta)
    return np.stack([x, y], axis=1)


def design_matrix(pq, degree):
    p, q = pq[:, 0], pq[:, 1]
    if degree == 1:
        return np.c_[p, q, np.ones(len(pq))]
    if degree == 2:
        return np.c_[p, q, p * p, p * q, q * q, np.ones(len(pq))]
    raise ValueError(f"Unsupported degree: {degree}")


def cv_predict_poly(x, y, groups, degree, ridge=0.0):
    a = design_matrix(x, degree)
    est = np.empty_like(y, dtype=float)
    base = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        test = groups == g
        tr = ~test
        if ridge > 0.0:
            # Do not regularize intercept (last column).
            reg = np.eye(a.shape[1]) * ridge
            reg[-1, -1] = 0.0
            beta = np.linalg.solve(a[tr].T @ a[tr] + reg, a[tr].T @ y[tr])
        else:
            beta, _, _, _ = np.linalg.lstsq(a[tr], y[tr], rcond=None)
        est[test] = a[test] @ beta
        base[test] = y[tr].mean(0)
    return est, base


def cv_predict_tps(x, y, groups, lam=1.0):
    """Thin-plate spline (r^2 log r) + affine terms, fit strictly on training folds."""
    est = np.empty_like(y, dtype=float)
    base = np.empty_like(y, dtype=float)
    for g in np.unique(groups):
        test = groups == g
        tr = ~test
        xtr, ytr = x[tr], y[tr]
        n = len(xtr)
        d_tr = np.linalg.norm(xtr[:, None] - xtr[None], axis=2)
        k_tr = np.where(d_tr > 0, (d_tr ** 2) * np.log(np.where(d_tr > 0, d_tr, 1.0)), 0.0)
        p_tr = np.c_[np.ones(n), xtr]
        m = np.block([
            [k_tr + lam * np.eye(n), p_tr],
            [p_tr.T, np.zeros((3, 3))],
        ])
        rhs = np.vstack([ytr, np.zeros((3, y.shape[1]))])
        coef = np.linalg.solve(m, rhs)
        d_te = np.linalg.norm(x[test, None] - xtr[None], axis=2)
        k_te = np.where(d_te > 0, (d_te ** 2) * np.log(np.where(d_te > 0, d_te, 1.0)), 0.0)
        p_te = np.c_[np.ones(test.sum()), x[test]]
        est[test] = k_te @ coef[:n] + p_te @ coef[n:]
        base[test] = ytr.mean(0)
    return est, base


def build_anchors(cache, fields, plane, filtered):
    cols, excluded = left_columns(cache)
    incoming = fafb.read_incoming(cache, set(fields), filtered)
    plane_xyz = inverse_mollweide(plane)
    anchors = {}
    for vpn in sorted(fields):
        links = incoming[vpn]
        roots = sorted(links.keys() & cols.keys())
        points = [cols[r] for r in roots]
        rays = sorted(i for i in fields[vpn] if i < len(plane))
        if len(set(points)) < 3 or not rays:
            continue
        weights = [links[r] for r in roots]
        center = np.average(points, axis=0, weights=weights)
        mean_xyz = plane_xyz[rays].mean(0)
        mean_xyz = mean_xyz / np.maximum(np.linalg.norm(mean_xyz), 1e-12)
        anchors[vpn] = dict(
            columns=len(set(points)),
            total_contacts=int(sum(weights)),
            pq=center.tolist(),
            native=plane[rays].mean(0).tolist(),
            native_xyz=mean_xyz.tolist(),
        )
    return anchors, len(cols), excluded


def evaluate_method(name, x, y, y_xyz, groups, spacing, angle_spacing, predictor, spherical=False):
    pred, base = predictor(x, y_xyz if spherical else y, groups)
    if spherical:
        pred_u = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
        base_u = base / np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
        y_u = y_xyz / np.maximum(np.linalg.norm(y_xyz, axis=1, keepdims=True), 1e-12)
        dist = np.arccos(np.clip(np.sum(pred_u * y_u, axis=1), -1.0, 1.0)) / angle_spacing
        base_dist = np.arccos(np.clip(np.sum(base_u * y_u, axis=1), -1.0, 1.0)) / angle_spacing
        # Also project back to Mollweide for direct Euclidean comparison.
        moll_dist = np.linalg.norm(forward_mollweide(pred_u) - y, axis=1) / spacing
    else:
        dist = np.linalg.norm(pred - y, axis=1) / spacing
        base_dist = np.linalg.norm(base - y, axis=1) / spacing
        moll_dist = dist

    median = float(np.median(dist))
    rng = np.random.default_rng(7001)
    null = []
    target = y_xyz if spherical else y
    for _ in range(1000):
        perm = rng.permutation(target)
        p_est, _ = predictor(x, perm, groups)
        if spherical:
            p_u = p_est / np.maximum(np.linalg.norm(p_est, axis=1, keepdims=True), 1e-12)
            t_u = perm / np.maximum(np.linalg.norm(perm, axis=1, keepdims=True), 1e-12)
            d = np.arccos(np.clip(np.sum(p_u * t_u, axis=1), -1.0, 1.0)) / angle_spacing
        else:
            d = np.linalg.norm(p_est - perm, axis=1) / spacing
        null.append(float(np.median(d)))
    p_val = float((1 + np.sum(np.asarray(null) <= median)) / 1001)
    return dict(
        method=name,
        spherical=spherical,
        targets=len(y),
        median_error=median,
        median_mollweide_error=float(np.median(moll_dist)),
        mean_error=float(np.mean(dist)),
        p25_error=float(np.percentile(dist, 25)),
        p75_error=float(np.percentile(dist, 75)),
        within_one_spacing=int(np.sum(dist <= 1.0)),
        median_mean_predictor=float(np.median(base_dist)),
        permutation_median=float(np.median(null)),
        p=p_val,
        localized=bool(len(y) >= 30 and median <= 1.0 and p_val < 0.05),
    )


def analyze(cache=CACHE):
    data = tables(cache, False)
    _, _, fields, _ = reconstruct(cache)
    plane = np.array([[-float(x["Moll_x"]), float(x["Moll_y"])] for x in data["lobula_eye_map"]])
    d_moll = np.linalg.norm(plane[:, None] - plane[None], axis=2)
    np.fill_diagonal(d_moll, np.inf)
    spacing = float(np.median(d_moll.min(1)))

    plane_xyz = inverse_mollweide(plane)
    dots = np.clip(plane_xyz @ plane_xyz.T, -1.0, 1.0)
    angles = np.arccos(dots)
    np.fill_diagonal(angles, np.inf)
    angle_spacing = float(np.median(angles.min(1)))

    # Sanity-check round-trip Mollweide inversion.
    round_trip_err = float(np.max(np.linalg.norm(forward_mollweide(plane_xyz) - plane, axis=1)))

    arms = {}
    for label, filtered in (("filtered_ge5", True), ("unfiltered_ge1", False)):
        anchors, matching_roots, excluded = build_anchors(cache, fields, plane, filtered)
        x = np.array([r["pq"] for r in anchors.values()], dtype=float)
        y = np.array([r["native"] for r in anchors.values()], dtype=float)
        y_xyz = np.array([r["native_xyz"] for r in anchors.values()], dtype=float)
        rng = np.random.default_rng(7001)
        groups = rng.permutation(len(y)) % 5

        methods = [
            ("affine_mollweide", lambda a, b, g: cv_predict_poly(a, b, g, 1, 0.0), False),
            ("poly2_mollweide_ridge1", lambda a, b, g: cv_predict_poly(a, b, g, 2, 1.0), False),
            ("tps_mollweide_lam1", lambda a, b, g: cv_predict_tps(a, b, g, 1.0), False),
            ("affine_sphere", lambda a, b, g: cv_predict_poly(a, b, g, 1, 0.0), True),
            ("poly2_sphere_ridge1", lambda a, b, g: cv_predict_poly(a, b, g, 2, 1.0), True),
            ("tps_sphere_lam1", lambda a, b, g: cv_predict_tps(a, b, g, 1.0), True),
        ]
        results = [
            evaluate_method(m_name, x, y, y_xyz, groups, spacing, angle_spacing, fn, sph)
            for m_name, fn, sph in methods
        ]
        arms[label] = dict(
            filtered=filtered,
            matching_roots=matching_roots,
            excluded_type_side=excluded,
            targets=len(y),
            results=results,
        )

    best = min(
        (dict(arm=arm_name, **r) for arm_name, arm in arms.items() for r in arm["results"]),
        key=lambda r: r["median_error"],
    )
    return dict(
        columns_sha=COLUMN_SHA,
        mollweide_spacing=spacing,
        spherical_angle_spacing_rad=angle_spacing,
        spherical_angle_spacing_deg=float(math.degrees(angle_spacing)),
        mollweide_round_trip_max_err=round_trip_err,
        arms=arms,
        best=best,
        any_localized=any(r["localized"] for arm in arms.values() for r in arm["results"]),
    )


def render_readme(summary):
    lines = [
        "# Visual → MB Pass 1 · Nonlinear & Spherical Left-Eye Registration",
        "",
        "[Results](summary.json) · [Manifest](study.json) · [Baseline Stage 7](../registration-001/README.md)",
        "",
        f"**Any configuration passed the 1.0 ray-spacing target?** `{summary['any_localized']}`  ",
        f"**Best held-out median error:** `{summary['best']['median_error']:.3f}` ray spacings "
        f"(`{summary['best']['arm']}` · `{summary['best']['method']}`, `n = {summary['best']['targets']}`, "
        f"`p = {summary['best']['p']:.4f}`).",
        "",
        f"Mollweide nearest-neighbor median spacing = `{summary['mollweide_spacing']:.5f}`; "
        f"3D spherical nearest-neighbor median angle = `{summary['spherical_angle_spacing_deg']:.3f}°` "
        f"(round-trip inversion max error `{summary['mollweide_round_trip_max_err']:.2e}`).",
        "",
        "| Anchor set | Method | Targets | Median error (spacings) | Mollweide error | Within <= 1.0 | Perm median | p | Localized |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm_name, arm in summary["arms"].items():
        for r in arm["results"]:
            lines.append(
                f"| `{arm_name}` | `{r['method']}` | {r['targets']} | {r['median_error']:.3f} | "
                f"{r['median_mollweide_error']:.3f} | {r['within_one_spacing']}/{r['targets']} | "
                f"{r['permutation_median']:.3f} | {r['p']:.4f} | `{r['localized']}` |"
            )
    lines.extend([
        "",
        "## Replay",
        "",
        "Run `python -m vision.registration_pass --verify` with `.cache/visual-002`.",
    ])
    return "\n".join(lines) + "\n"


def main(verify=False):
    summary = analyze(CACHE)
    if verify:
        archived = json.loads((OUT / "summary.json").read_text())
        assert archived == summary, "Registration pass summary mismatch"
        return summary
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "study.json", dict(
        pass_name="visual-mb-pass-1",
        columns_sha=COLUMN_SHA,
        git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    ))
    write(OUT / "summary.json", summary)
    (OUT / "README.md").write_text(render_readme(summary), encoding="utf8")
    return summary


if __name__ == "__main__":
    out = main("--verify" in sys.argv)
    print(json.dumps(dict(any_localized=out["any_localized"], best=out["best"]), indent=2))
