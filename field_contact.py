"""Ground-plane geometry. Distances and tolerances are in field inches."""

import math

import cv2
import numpy as np


# Initial engineering tolerances for estimated footprints, not rule distances.
CONTACT_GAP_IN = 3.0
MAX_OVERLAP_FRACTION = 0.65
MAX_CENTER_SEPARATION_IN = 60.0


def project_polygon(points, homography):
    """Reject singular, horizon-crossing or collapsed projections."""
    if points is None or homography is None:
        return None
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    scale = pts @ homography[2, :2] + homography[2, 2]
    if not (np.all(scale > 1e-6) or np.all(scale < -1e-6)):
        return None
    poly = cv2.perspectiveTransform(pts[:, None], homography).reshape(-1, 2)
    if (not np.isfinite(poly).all() or not cv2.isContourConvex(poly)
            or cv2.contourArea(poly) < 0.01):
        return None
    return poly


def _edge_gap(a, b):
    # For disjoint convex polygons a closest point lies at a vertex on
    # at least one side. pointPolygonTest returns negative outside distances.
    return min(
        max(0.0, -cv2.pointPolygonTest(other, (float(x), float(y)), True))
        for poly, other in ((a, b), (b, a)) for x, y in poly
    )


def polygon_min_distance(a, b):
    if a is None or b is None:
        return None
    area, _ = cv2.intersectConvexConvex(a, b)
    return 0.0 if area > 0 else _edge_gap(a, b)


def robot_contact(a, b):
    """Return (contact, gap). None contact means unreliable depth ordering."""
    if math.dist(a.mean(axis=0), b.mean(axis=0)) > MAX_CENTER_SEPARATION_IN:
        return False, None
    area, _ = cv2.intersectConvexConvex(a, b)
    if area > MAX_OVERLAP_FRACTION * min(cv2.contourArea(a), cv2.contourArea(b)):
        # A nearly hidden robot is neither a hit nor proof of separation.
        return None, None
    gap = 0.0 if area > 0 else _edge_gap(a, b)
    return gap <= CONTACT_GAP_IN, gap


def near_wall(zone, length, width):
    """Check a projected bumper zone against the four finite field walls."""
    x0, y0 = zone.min(axis=0)
    x1, y1 = zone.max(axis=0)
    margin = CONTACT_GAP_IN
    if x1 < -margin or y1 < -margin or x0 > length + margin or y0 > width + margin:
        return False
    return x0 <= margin or y0 <= margin or x1 >= length - margin or y1 >= width - margin
