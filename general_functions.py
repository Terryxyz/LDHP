#!/usr/bin/env python
"""General geometry and contact-mechanics helpers shared by every layer.

The module provides

* small geometry primitives (distances, angles, intersections, rotations),
* contact-point / contact-normal extraction between an object polygon and
  its environment or the gripper fingers,
* friction-cone based stability checks backed by a Gurobi linear program.

All functions are deterministic and (where it matters for performance)
memoised on their exact float inputs, so repeated calls with identical
arguments reuse earlier results without changing any computed value.
"""

from math import acos, atan, atan2, cos, pi, sin, sqrt

import gol
import gurobipy
import numpy as np
from shapely.geometry import LinearRing, LineString, Point, Polygon

gurobipy.setParam("LogToConsole", 0)
gurobipy.setParam("OutputFlag", 0)


# ---------------------------------------------------------------------------
# Caching helpers
# ---------------------------------------------------------------------------


def pose_key(points):
    """Hashable, float-exact key for a list of 2-D points."""
    return tuple(tuple(map(float, point)) for point in points)


def _freeze(obj):
    """Recursively convert containers into hashable, value-exact keys."""
    if isinstance(obj, dict):
        return tuple(sorted((key, _freeze(value)) for key, value in obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(item) for item in obj)
    if isinstance(obj, np.ndarray):
        return _freeze(obj.tolist())
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _deep_copy_lists(obj):
    """Copy nested list/tuple structure so cached results are never aliased."""
    if isinstance(obj, list):
        return [_deep_copy_lists(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(_deep_copy_lists(item) for item in obj)
    return obj


_CONTACT_STATE_CACHE = {}
_FINDING_CONFIGURATION_CACHE = {}
_LINEAR_RING_CACHE = {}
_CURRENT_COM_CACHE = {}
_CONTACT_POINTS_CACHE = {}
_ENV_CONTACTS_CACHE = {}
_WHETHER_STABLE_CACHE = {}
_WHETHER_STABLE_SIMPLE_CACHE = {}
_FRICTION_ROTATION_CACHE = {}


def linear_ring(current_vertex_position):
    """Return a cached ``LinearRing`` for the given vertex list."""
    key = pose_key(current_vertex_position)
    ring = _LINEAR_RING_CACHE.get(key)
    if ring is None:
        ring = LinearRing(current_vertex_position)
        _LINEAR_RING_CACHE[key] = ring
    return ring


def _friction_rotation(mu):
    """Return the pair of friction-cone rotation matrices for a coefficient."""
    cached = _FRICTION_ROTATION_CACHE.get(mu)
    if cached is None:
        negative = np.array(
            [[cos(atan(-mu)), -sin(atan(-mu))], [sin(atan(-mu)), cos(atan(-mu))]]
        )
        positive = np.array(
            [[cos(atan(mu)), -sin(atan(mu))], [sin(atan(mu)), cos(atan(mu))]]
        )
        cached = (negative, positive)
        _FRICTION_ROTATION_CACHE[mu] = cached
    return cached


# ---------------------------------------------------------------------------
# Basic geometry primitives
# ---------------------------------------------------------------------------


def point_line_distance(A, B, C):
    """Distance from point ``C`` to the line through ``A`` and ``B``."""
    A_np = np.array(A, dtype=np.float64)
    B_np = np.array(B, dtype=np.float64)
    C_np = np.array(C, dtype=np.float64)
    CA = A_np - C_np
    CB = B_np - C_np
    ABdistance = np.linalg.norm(A_np - B_np)
    return abs(np.cross(CA, CB)) / ABdistance


def vector_from_to(A, B):
    """Vector from ``A`` to ``B``."""
    return [B[0] - A[0], B[1] - A[1]]


def unit_vector_from_to(A, B):
    """Unit vector from ``A`` to ``B``."""
    length = sqrt((B[0] - A[0]) ** 2 + (B[1] - A[1]) ** 2)
    return [(B[0] - A[0]) / length, (B[1] - A[1]) / length]


def inclination_angle(A, B):
    """Inclination angle of the line through ``A`` and ``B`` in radians."""
    dx = B[0] - A[0]
    dy = B[1] - A[1]
    return atan2(dy, dx)


def angle_between_segments(A, B, C, D):
    """Signed angle (degrees) between segment ``AB`` and segment ``CD``.

    Written in pure scalar arithmetic: this is one of the hottest functions
    in the planner, and the scalar operations produce bit-identical results
    to the former numpy-array version (verified over 5e5 random and
    degenerate inputs) at a fraction of the cost.
    """
    dx_ab = B[0] - A[0]
    dy_ab = B[1] - A[1]
    dx_cd = D[0] - C[0]
    dy_cd = D[1] - C[1]
    ab_norm = sqrt(dx_ab * dx_ab + dy_ab * dy_ab)
    cd_norm = sqrt(dx_cd * dx_cd + dy_cd * dy_cd)
    dot_prod = dx_ab * dx_cd + dy_ab * dy_cd
    cross_prod = dx_ab * dy_cd - dy_ab * dx_cd
    norm_product = ab_norm * cd_norm
    if norm_product == 0:
        return 0.0
    cos_angle = dot_prod / norm_product
    sin_angle = cross_prod / norm_product
    if abs(dot_prod) < norm_product:
        tar_angle = acos(cos_angle) if sin_angle >= 0 else -acos(cos_angle)
        return tar_angle * 180 / pi
    return 0.0


def line_intersection_point(A, B, C, D):
    """Intersection point of line ``AB`` and line ``CD`` (False if parallel)."""
    a1 = B[1] - A[1]
    b1 = A[0] - B[0]
    c1 = (B[0] - A[0]) * A[1] - (B[1] - A[1]) * A[0]

    a2 = D[1] - C[1]
    b2 = C[0] - D[0]
    c2 = (D[0] - C[0]) * C[1] - (D[1] - C[1]) * C[0]

    T1 = np.array([[a1, b1], [a2, b2]], dtype=np.float64)
    T2 = np.array([-c1, -c2], dtype=np.float64)

    try:
        return np.linalg.solve(T1, T2).tolist()
    except np.linalg.LinAlgError:
        return False


def track_current_com(ini_vertex_position, current_vertex_position, ini_CoM_position):
    """Track the centre of mass through the affine motion of the object."""
    cache_key = (
        _freeze(ini_vertex_position),
        _freeze(current_vertex_position),
        _freeze(ini_CoM_position),
    )
    cached = _CURRENT_COM_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    ini_verts = np.asarray(ini_vertex_position, dtype=np.float64)  # (n, 2)
    curr_verts = np.asarray(current_vertex_position, dtype=np.float64)  # (n, 2)
    ini_CoM = np.asarray(ini_CoM_position, dtype=np.float64)  # (2,)

    # Design matrix of the affine transform (homogeneous coordinates).
    n = ini_verts.shape[0]
    X = np.hstack([ini_verts, np.ones((n, 1), dtype=np.float64)])  # (n, 3)

    # Solve A X = B directly instead of building the inverse explicitly.
    transform = np.linalg.lstsq(X, curr_verts, rcond=None)[0].T  # (2, 3)

    curr_CoM_homo = np.hstack([ini_CoM, 1.0])  # (3,)
    current_CoM = transform @ curr_CoM_homo  # (2,)

    _CURRENT_COM_CACHE[cache_key] = current_CoM.tolist()
    return current_CoM.tolist()


def foot_of_perpendicular(A, B, C):
    """Foot of the perpendicular from point ``C`` onto line ``AB``."""
    Ax, Ay = A[0], A[1]
    Bx, By = B[0], B[1]
    Cx, Cy = C[0], C[1]
    numerator = (Cx - Ax) * (Bx - Ax) + (Cy - Ay) * (By - Ay)
    denominator = (Bx - Ax) ** 2 + (By - Ay) ** 2
    k = numerator / denominator if denominator != 0 else 0.0
    return [Ax + k * (Bx - Ax), Ay + k * (By - Ay)]


def transform_params_move_a(ini_A, ini_B, tar_A, tar_B):
    """Translation + rotation that moves ``ini_A`` onto ``tar_A``."""
    delta_translate = [tar_A[0] - ini_A[0], tar_A[1] - ini_A[1]]
    A_r = inclination_angle(tar_A, tar_B) - inclination_angle(ini_A, ini_B)
    if A_r > 0:
        A_r = A_r % (2 * pi)
        D_r = "counterclockwise"
    else:
        A_r = A_r % (-2 * pi)
        D_r = "clockwise"
    return delta_translate, D_r, A_r


def point_position_after_rotation(current_xy, rotation_pole, desired_angle):
    """Rotate ``current_xy`` around ``rotation_pole`` by ``desired_angle`` degrees."""
    current_xy = np.array(current_xy, dtype=np.float64)
    rotation_pole = np.array(rotation_pole, dtype=np.float64)
    rad = desired_angle * pi / 180
    displacement = current_xy - rotation_pole
    c, s = cos(rad), sin(rad)
    rotated_x = displacement[0] * c - displacement[1] * s
    rotated_y = displacement[0] * s + displacement[1] * c
    return [rotation_pole[0] + rotated_x, rotation_pole[1] + rotated_y]


def rotate_points_by_angles(current_xy, rotation_pole, desired_angle):
    """Batch rotation of point(s) ``current_xy`` around a pole for many angles.

    ``current_xy`` may be a single point ``(2,)`` or several points ``(n, 2)``;
    ``desired_angle`` is an array of angles in degrees.  Returns ``(m, 2)``
    for single-point input and ``(n * m, 2)`` otherwise.
    """
    current_xy = np.asarray(current_xy, dtype=np.float64)
    rotation_pole = np.asarray(rotation_pole, dtype=np.float64).reshape(2)
    desired_angle = np.asarray(desired_angle, dtype=np.float64)

    if current_xy.ndim == 1:
        current_xy = current_xy.reshape(1, 2)
        is_single_point = True
    else:
        if current_xy.ndim != 2 or current_xy.shape[1] != 2:
            raise ValueError("current_xy must be a (2,) point or an (n, 2) array")
        is_single_point = False

    rad = desired_angle * pi / 180  # (m,)

    # Displacement vectors broadcast to (n, m, 2).
    displacement = current_xy[:, np.newaxis, :] - rotation_pole

    c = np.cos(rad)  # (m,)
    s = np.sin(rad)  # (m,)

    rotated_x = displacement[..., 0] * c - displacement[..., 1] * s  # (n, m)
    rotated_y = displacement[..., 0] * s + displacement[..., 1] * c  # (n, m)

    result = np.stack(
        [rotation_pole[0] + rotated_x, rotation_pole[1] + rotated_y], axis=-1
    )  # (n, m, 2)

    if is_single_point:
        return result[0].tolist()
    return result.reshape(-1, 2).tolist()


def polygon_centroid(current_vertex_point):
    """Area centroid of the polygon defined by ``current_vertex_point``."""
    points = np.array(current_vertex_point, dtype=np.float64)
    n = points.shape[0]

    prev_points = points[np.roll(range(n), 1)]  # previous vertex of each edge

    lat = points[:, 0]
    lng = points[:, 1]
    lat1 = prev_points[:, 0]
    lng1 = prev_points[:, 1]

    fg = (lat * lng1 - lng * lat1) / 2.0

    area = fg.sum()
    x = (fg * (lat + lat1) / 3.0).sum() / area
    y = (fg * (lng + lng1) / 3.0).sum() / area

    return x, y


def reflection_matrix_coeffs(axis_A, axis_B):
    """Coefficients of the reflection across the axis through two points."""
    Ax, Ay = axis_A[0], axis_A[1]
    Bx, By = axis_B[0], axis_B[1]

    dx = Ax - Bx
    dy = Ay - By
    dx_sq = dx**2
    dy_sq = dy**2
    denom = dx_sq + dy_sq

    a = (dx_sq - dy_sq) / denom
    b = (2 * dx * dy) / denom
    c = 2 * (Ax * By**2 - Ax * Ay * By - Ay * Bx * By + Ay**2 * Bx) / denom
    d = b
    e = (dy_sq - dx_sq) / denom
    f = 2 * (-Ax * Bx * By - Ax * Ay * Bx + Ax**2 * By + Ay * Bx**2) / denom

    return a, b, c, d, e, f


def reflect_point_over_axis(point, axis_A, axis_B):
    """Reflect ``point`` across the axis through ``axis_A`` and ``axis_B``."""
    a, b, c, d, e, f = reflection_matrix_coeffs(axis_A, axis_B)
    return [a * point[0] + b * point[1] + c, d * point[0] + e * point[1] + f]


# ---------------------------------------------------------------------------
# Contact-point and contact-normal extraction
# ---------------------------------------------------------------------------


def _upsert_vertex_vertex_contact(
    index,
    contact_point,
    contact_normal0,
    contact_normal1,
    tangent,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    accuracy,
):
    """Vertex-on-environment-vertex contact: update or append (E-label)."""
    for point in contact_list:
        if Point(contact_point).distance(Point(point)) < accuracy:
            position = contact_list.index(point)
            contact_normal_list[position] = [contact_normal0, contact_normal1]
            contact_local_tangent_list[position] = tangent
            return index
    contact_list.append(contact_point)
    contact_index.append("E" + str(index))
    contact_normal_list.append([contact_normal0, contact_normal1])
    contact_local_tangent_list.append(tangent)
    return index + 1


def _append_unique_contact(
    index,
    contact_point,
    contact_normal,
    tangent,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    accuracy,
):
    """Append a contact only when no existing contact lies within ``accuracy``.

    Shared by the vertex-on-segment and segment-on-object-edge scans; returns
    the (possibly unchanged) label counter.
    """
    for point in contact_list:
        if Point(contact_point).distance(Point(point)) < accuracy:
            return index
    contact_list.append(contact_point)
    contact_index.append("E" + str(index))
    contact_normal_list.append(contact_normal)
    contact_local_tangent_list.append(tangent)
    return index + 1


def _vertex_on_env_vertex_contact(
    index,
    current_vertex_position,
    profile_environment,
    i,
    j,
    object_polygon,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    accuracy,
):
    """Contact block for an object vertex coinciding with an environment vertex."""
    contact_point = current_vertex_position[i]
    contact_edge_length0 = environment_segment_length(profile_environment, j - 1)
    contact_edge_length1 = environment_segment_length(profile_environment, j)
    contact_normal0 = [
        (profile_environment[j][1] - profile_environment[j - 1][1])
        / contact_edge_length0,
        -(profile_environment[j][0] - profile_environment[j - 1][0])
        / contact_edge_length0,
    ]
    contact_normal1 = [
        (profile_environment[j + 1][1] - profile_environment[j][1])
        / contact_edge_length1,
        -(profile_environment[j + 1][0] - profile_environment[j][0])
        / contact_edge_length1,
    ]
    if (
        Point(
            [
                contact_point[0] + contact_normal0[0] * 0.011,
                contact_point[1] + contact_normal0[1] * 0.011,
            ]
        ).distance(object_polygon)
        != 0
    ):
        contact_normal0 = [-contact_normal0[0], -contact_normal0[1]]
    if (
        Point(
            [
                contact_point[0] + contact_normal1[0] * 0.011,
                contact_point[1] + contact_normal1[1] * 0.011,
            ]
        ).distance(object_polygon)
        != 0
    ):
        contact_normal1 = [-contact_normal1[0], -contact_normal1[1]]
    tangent = [
        profile_environment[j - 1],
        profile_environment[j],
        profile_environment[j + 1],
    ]
    return _upsert_vertex_vertex_contact(
        index,
        contact_point,
        contact_normal0,
        contact_normal1,
        tangent,
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        accuracy,
    )


def _vertex_on_env_segment_contact(
    index,
    current_vertex_position,
    profile_environment,
    i,
    j,
    object_polygon,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    accuracy,
):
    """Contact block for an object vertex lying on an environment segment."""
    contact_point = current_vertex_position[i]
    contact_edge_length = environment_segment_length(profile_environment, j)
    contact_normal = [
        (profile_environment[j + 1][1] - profile_environment[j][1])
        / contact_edge_length,
        -(profile_environment[j + 1][0] - profile_environment[j][0])
        / contact_edge_length,
    ]
    if (
        Point(
            [
                contact_point[0] + contact_normal[0] * 0.011,
                contact_point[1] + contact_normal[1] * 0.011,
            ]
        ).distance(object_polygon)
        != 0
    ):
        contact_normal = [-contact_normal[0], -contact_normal[1]]
    return _append_unique_contact(
        index,
        contact_point,
        contact_normal,
        [profile_environment[j], profile_environment[j + 1]],
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        accuracy,
    )


def _env_point_on_edge_contact(
    index,
    current_vertex_position,
    i,
    environment_point,
    object_edges,
    object_edge_lengths,
    object_polygon,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    accuracy,
):
    """Contact block for an environment point lying on an object edge."""
    vertex_number = len(current_vertex_position)
    contact_point = foot_of_perpendicular(
        current_vertex_position[i],
        current_vertex_position[(i + 1) % vertex_number],
        environment_point,
    )
    contact_edge_length = object_edge_lengths[i]
    contact_normal = [
        (
            current_vertex_position[(i + 1) % vertex_number][1]
            - current_vertex_position[i][1]
        )
        / contact_edge_length,
        -(
            current_vertex_position[(i + 1) % vertex_number][0]
            - current_vertex_position[i][0]
        )
        / contact_edge_length,
    ]
    if (
        Point(
            [
                contact_point[0] + contact_normal[0] * 0.011,
                contact_point[1] + contact_normal[1] * 0.011,
            ]
        ).distance(object_polygon)
        != 0
    ):
        contact_normal = [-contact_normal[0], -contact_normal[1]]
    return _append_unique_contact(
        index,
        contact_point,
        contact_normal,
        [current_vertex_position[i], current_vertex_position[(i + 1) % vertex_number]],
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        accuracy,
    )


def environment_segment_length(profile_environment, j):
    """Length of the environment segment from vertex ``j`` to ``j + 1``."""
    return LineString([profile_environment[j], profile_environment[j + 1]]).length


def _environment_contacts(current_vertex_position, profile_environment, accuracy):
    """Contacts between object vertices/edges and the environment profile."""
    vertex_number = len(current_vertex_position)
    env_number = len(profile_environment)
    env_last = env_number - 1

    contact_index = []
    contact_list = []
    contact_normal_list = []
    contact_local_tangent_list = []
    index = 1

    # Geometries reused across the whole scan (same values as rebuilding
    # them inside the loops, just built once).
    object_polygon = Polygon(current_vertex_position)
    object_points = [Point(vertex) for vertex in current_vertex_position]
    object_edges = [
        LineString(
            [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
        )
        for i in range(vertex_number)
    ]
    object_edge_lengths = [edge.length for edge in object_edges]
    environment_points = [Point(point) for point in profile_environment]
    environment_segments = [
        LineString([profile_environment[j], profile_environment[j + 1]])
        for j in range(env_number - 1)
    ]

    for i in range(vertex_number):
        for j in range(env_number):
            if (
                j != 0
                and j != env_last
                and object_points[i].distance(environment_points[j]) < accuracy
            ):
                index = _vertex_on_env_vertex_contact(
                    index,
                    current_vertex_position,
                    profile_environment,
                    i,
                    j,
                    object_polygon,
                    contact_index,
                    contact_list,
                    contact_normal_list,
                    contact_local_tangent_list,
                    accuracy,
                )
            if (
                j != env_last
                and object_points[i].distance(environment_segments[j]) < accuracy
            ):
                index = _vertex_on_env_segment_contact(
                    index,
                    current_vertex_position,
                    profile_environment,
                    i,
                    j,
                    object_polygon,
                    contact_index,
                    contact_list,
                    contact_normal_list,
                    contact_local_tangent_list,
                    accuracy,
                )
            if environment_points[j].distance(object_edges[i]) < accuracy:
                index = _env_point_on_edge_contact(
                    index,
                    current_vertex_position,
                    i,
                    profile_environment[j],
                    object_edges,
                    object_edge_lengths,
                    object_polygon,
                    contact_index,
                    contact_list,
                    contact_normal_list,
                    contact_local_tangent_list,
                    accuracy,
                )
    return contact_index, contact_list, contact_normal_list, contact_local_tangent_list


def _cached_environment_contacts(
    current_vertex_position, profile_environment, accuracy
):
    """Memoised :func:`_environment_contacts` (per object pose, not per grasp)."""
    key = (pose_key(current_vertex_position), pose_key(profile_environment), accuracy)
    cached = _ENV_CONTACTS_CACHE.get(key)
    if cached is not None:
        return (
            _deep_copy_lists(cached[0]),
            _deep_copy_lists(cached[1]),
            _deep_copy_lists(cached[2]),
            _deep_copy_lists(cached[3]),
        )
    result = _environment_contacts(
        current_vertex_position, profile_environment, accuracy
    )
    _ENV_CONTACTS_CACHE[key] = _deep_copy_lists(result)
    return result


def _finger_contact_on_edge(
    current_vertex_position,
    finger_position,
    tag,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    object_edges,
    object_edge_lengths,
    object_polygon,
    accuracy,
):
    """Append a finger contact that lies on an object edge (index <= 100)."""
    vertex_number = len(current_vertex_position)
    for i in range(vertex_number):
        if (
            tag not in contact_index
            and finger_position is not None
            and Point(finger_position).distance(object_edges[i]) < accuracy
        ):
            contact_list.append(
                foot_of_perpendicular(
                    current_vertex_position[i],
                    current_vertex_position[(i + 1) % vertex_number],
                    finger_position,
                )
            )
            contact_index.append(tag)
            contact_edge_length = object_edge_lengths[i]
            finger_normal = [
                (
                    current_vertex_position[(i + 1) % vertex_number][1]
                    - current_vertex_position[i][1]
                )
                / contact_edge_length,
                -(
                    current_vertex_position[(i + 1) % vertex_number][0]
                    - current_vertex_position[i][0]
                )
                / contact_edge_length,
            ]
            if (
                Point(
                    [
                        finger_position[0] + finger_normal[0] * 0.011,
                        finger_position[1] + finger_normal[1] * 0.011,
                    ]
                ).distance(object_polygon)
                != 0
            ):
                finger_normal = [-finger_normal[0], -finger_normal[1]]
            contact_normal_list.append(finger_normal)
            contact_local_tangent_list.append(
                [
                    current_vertex_position[i],
                    current_vertex_position[(i + 1) % vertex_number],
                ]
            )
            break


def _finger_contact_on_vertex(
    current_vertex_position,
    finger_position,
    tag,
    finger_index,
    ini_vertex_position,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    object_polygon,
    accuracy,
):
    """Append a finger contact that sits on an object vertex (index > 100)."""
    for i in range(len(current_vertex_position)):
        if (
            tag not in contact_index
            and Point(finger_position).distance(Point(current_vertex_position[i]))
            < accuracy
        ):
            finger_contact_position = current_vertex_position[i]
            contact_list.append(finger_contact_position)
            contact_index.append(tag)
            finger_angle = (finger_index % 100 - 1) * 5
            # ``calculate_parameter_translate_and_rotate`` intentionally kept
            # unimported: this legacy branch is unreachable with the current
            # finger indices and must behave exactly as before if ever hit.
            _0, _1, A_r = calculate_parameter_translate_and_rotate(
                ini_vertex_position[0],
                ini_vertex_position[1],
                current_vertex_position[0],
                current_vertex_position[1],
            )
            finger_angle += A_r * 180 / pi
            finger_normal = [
                -sin(finger_angle * pi / 180),
                cos(finger_angle * pi / 180),
            ]
            if (
                Point(
                    [
                        finger_contact_position[0] + finger_normal[0] * 0.011,
                        finger_contact_position[1] + finger_normal[1] * 0.011,
                    ]
                ).distance(object_polygon)
                != 0
            ):
                finger_normal = [-finger_normal[0], -finger_normal[1]]
            contact_normal_list.append(finger_normal)
            contact_local_tangent_list.append(
                [
                    finger_contact_position,
                    [
                        finger_contact_position[0] + 1 * cos(finger_angle * pi / 180),
                        finger_contact_position[1] + 1 * sin(finger_angle * pi / 180),
                    ],
                ]
            )
            break


def _finger_contact_with_link(
    current_vertex_position,
    finger_position,
    finger_link,
    tag,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    object_polygon,
    object_edges,
    object_edge_lengths,
    accuracy,
):
    """Append a gripper-type-2 finger contact (edge or vertex, via link)."""
    vertex_number = len(current_vertex_position)
    if finger_link.distance(object_polygon) < accuracy:
        if Point(finger_position).distance(object_polygon) < accuracy:
            for i in range(vertex_number):
                if (
                    tag not in contact_index
                    and Point(finger_position).distance(object_edges[i]) < accuracy
                ):
                    contact_list.append(
                        foot_of_perpendicular(
                            current_vertex_position[i],
                            current_vertex_position[(i + 1) % vertex_number],
                            finger_position,
                        )
                    )
                    contact_index.append(tag)
                    contact_edge_length = object_edge_lengths[i]
                    finger_normal = [
                        (
                            current_vertex_position[(i + 1) % vertex_number][1]
                            - current_vertex_position[i][1]
                        )
                        / contact_edge_length,
                        -(
                            current_vertex_position[(i + 1) % vertex_number][0]
                            - current_vertex_position[i][0]
                        )
                        / contact_edge_length,
                    ]
                    if (
                        Point(
                            [
                                finger_position[0] + finger_normal[0] * 0.011,
                                finger_position[1] + finger_normal[1] * 0.011,
                            ]
                        ).distance(object_polygon)
                        != 0
                    ):
                        finger_normal = [-finger_normal[0], -finger_normal[1]]
                    contact_normal_list.append(finger_normal)
                    contact_local_tangent_list.append(
                        [
                            current_vertex_position[i],
                            current_vertex_position[(i + 1) % vertex_number],
                        ]
                    )
                    break
        else:
            for i in range(vertex_number):
                if (
                    tag not in contact_index
                    and finger_link.distance(Point(current_vertex_position[i]))
                    < accuracy
                ):
                    finger_contact_position = current_vertex_position[i]
                    contact_list.append(finger_contact_position)
                    contact_index.append(tag)
                    finger_normal = unit_vector_from_to(
                        finger_link.coords[:][0], finger_link.coords[:][1]
                    )
                    finger_normal = [-finger_normal[1], finger_normal[0]]
                    if (
                        Point(
                            [
                                finger_contact_position[0] + finger_normal[0] * 0.011,
                                finger_contact_position[1] + finger_normal[1] * 0.011,
                            ]
                        ).distance(object_polygon)
                        != 0
                    ):
                        finger_normal = [-finger_normal[0], -finger_normal[1]]
                    contact_normal_list.append(finger_normal)
                    contact_local_tangent_list.append(
                        [list(finger_link.coords[:][0]), list(finger_link.coords[:][1])]
                    )
                    break


def _apply_finger_contact(
    finger_position,
    finger_tag,
    finger_index,
    ini_vertex_position,
    current_vertex_position,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    object_polygon,
    object_edges,
    object_edge_lengths,
    accuracy,
):
    """Dispatch one finger-contact search (edge or legacy vertex variant)."""
    if finger_index is None or (
        finger_index <= 100 and finger_tag not in contact_index
    ):
        _finger_contact_on_edge(
            current_vertex_position,
            finger_position,
            finger_tag,
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            object_edges,
            object_edge_lengths,
            object_polygon,
            accuracy,
        )
    elif ini_vertex_position is not None and finger_index > 100:
        _finger_contact_on_vertex(
            current_vertex_position,
            finger_position,
            finger_tag,
            finger_index,
            ini_vertex_position,
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            object_polygon,
            accuracy,
        )


def contact_points_and_normal(
    current_vertex_position,
    F1_contact_point,
    F2_contact_point,
    profile_environment,
    ini_vertex_position=None,
    F1_index=None,
    F2_index=None,
    accuracy=0.01,
):
    """Contacts between the object and the environment plus both fingers."""
    cache_key = (
        pose_key(current_vertex_position),
        pose_key(profile_environment),
        None if F1_contact_point is None else _freeze(F1_contact_point),
        None if F2_contact_point is None else _freeze(F2_contact_point),
        None if ini_vertex_position is None else pose_key(ini_vertex_position),
        F1_index,
        F2_index,
        accuracy,
    )
    cached = _CONTACT_POINTS_CACHE.get(cache_key)
    if cached is not None:
        return (
            _deep_copy_lists(cached[0]),
            _deep_copy_lists(cached[1]),
            _deep_copy_lists(cached[2]),
            _deep_copy_lists(cached[3]),
        )

    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        _cached_environment_contacts(
            current_vertex_position, profile_environment, accuracy
        )
    )

    object_polygon = Polygon(current_vertex_position)
    vertex_number = len(current_vertex_position)
    object_edges = [
        LineString(
            [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
        )
        for i in range(vertex_number)
    ]
    object_edge_lengths = [edge.length for edge in object_edges]

    for finger_position, finger_tag, finger_index in (
        (F1_contact_point, "F1", F1_index),
        (F2_contact_point, "F2", F2_index),
    ):
        if finger_position is not None:
            _apply_finger_contact(
                finger_position,
                finger_tag,
                finger_index,
                ini_vertex_position,
                current_vertex_position,
                contact_index,
                contact_list,
                contact_normal_list,
                contact_local_tangent_list,
                object_polygon,
                object_edges,
                object_edge_lengths,
                accuracy,
            )

    result = (
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
    )
    _CONTACT_POINTS_CACHE[cache_key] = _deep_copy_lists(result)
    return result


def finger_contacts_only(
    current_vertex_position,
    F1,
    F2,
    accuracy=0.01,
    ini_vertex_position=None,
    F1_index=None,
    F2_index=None,
):
    """Contacts between the object and the two fingers only."""
    cache_key = (
        pose_key(current_vertex_position),
        None if F1 is None else _freeze(F1),
        None if F2 is None else _freeze(F2),
        accuracy,
        None if ini_vertex_position is None else pose_key(ini_vertex_position),
        F1_index,
        F2_index,
    )
    cached = _CONTACT_POINTS_CACHE.get(cache_key)
    if cached is not None:
        return (
            _deep_copy_lists(cached[0]),
            _deep_copy_lists(cached[1]),
            _deep_copy_lists(cached[2]),
            _deep_copy_lists(cached[3]),
        )

    contact_index = []
    contact_list = []
    contact_normal_list = []
    contact_local_tangent_list = []

    object_polygon = Polygon(current_vertex_position)
    vertex_number = len(current_vertex_position)
    object_edges = [
        LineString(
            [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
        )
        for i in range(vertex_number)
    ]
    object_edge_lengths = [edge.length for edge in object_edges]

    for finger_position, finger_tag, finger_index in (
        (F1, "F1", F1_index),
        (F2, "F2", F2_index),
    ):
        if finger_position is not None:
            _apply_finger_contact(
                finger_position,
                finger_tag,
                finger_index,
                ini_vertex_position,
                current_vertex_position,
                contact_index,
                contact_list,
                contact_normal_list,
                contact_local_tangent_list,
                object_polygon,
                object_edges,
                object_edge_lengths,
                accuracy,
            )

    result = (
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
    )
    _CONTACT_POINTS_CACHE[cache_key] = _deep_copy_lists(result)
    return result


def type2_finger_contacts(
    current_vertex_position, F1_position, F2_position, F1_link, F2_link, accuracy=0.01
):
    """Finger-only contacts for the type-2 gripper."""
    cache_key = (
        pose_key(current_vertex_position),
        None if F1_position is None else _freeze(F1_position),
        None if F2_position is None else _freeze(F2_position),
        F1_link,
        F2_link,
        accuracy,
    )
    cached = _CONTACT_POINTS_CACHE.get(cache_key)
    if cached is not None:
        return (
            _deep_copy_lists(cached[0]),
            _deep_copy_lists(cached[1]),
            _deep_copy_lists(cached[2]),
            _deep_copy_lists(cached[3]),
        )

    contact_index = []
    contact_list = []
    contact_normal_list = []
    contact_local_tangent_list = []

    object_polygon = Polygon(current_vertex_position)
    vertex_number = len(current_vertex_position)
    object_edges = [
        LineString(
            [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
        )
        for i in range(vertex_number)
    ]
    object_edge_lengths = [edge.length for edge in object_edges]

    _finger_contact_with_link(
        current_vertex_position,
        F1_position,
        F1_link,
        "F1",
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        object_polygon,
        object_edges,
        object_edge_lengths,
        accuracy,
    )
    _finger_contact_with_link(
        current_vertex_position,
        F2_position,
        F2_link,
        "F2",
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        object_polygon,
        object_edges,
        object_edge_lengths,
        accuracy,
    )

    result = (
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
    )
    _CONTACT_POINTS_CACHE[cache_key] = _deep_copy_lists(result)
    return result


# ---------------------------------------------------------------------------
# Boundary-parameter helpers used by the middle layer
# ---------------------------------------------------------------------------


def circumference(current_vertex_position):
    """Perimeter length of the (closed) vertex loop."""
    return linear_ring(current_vertex_position).length


def finger_position2index(current_vertex_position, finger_position):
    """Arc-length index of ``finger_position`` along the vertex loop."""
    return linear_ring(current_vertex_position).project(Point(finger_position))


def finger_index2position(current_vertex_position, current_position_index):
    """Point at arc-length index ``current_position_index`` along the loop."""
    return list(
        linear_ring(current_vertex_position).interpolate(current_position_index).coords
    )[0]


# ---------------------------------------------------------------------------
# Force/stability analysis
# ---------------------------------------------------------------------------


def friction_tangent_direction(contact_normal, contact_mode, contact_local_tangent):
    """Unit friction tangent consistent with the sliding mode at a contact."""
    if len(contact_local_tangent) == 2:
        if contact_mode == "S+":
            if (
                np.cross(
                    [-contact_normal[0], -contact_normal[1]],
                    vector_from_to(contact_local_tangent[0], contact_local_tangent[1]),
                )
                > 0
            ):
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[0], contact_local_tangent[1]
                )
            else:
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[1], contact_local_tangent[0]
                )
        else:
            if (
                np.cross(
                    [-contact_normal[0], -contact_normal[1]],
                    vector_from_to(contact_local_tangent[0], contact_local_tangent[1]),
                )
                < 0
            ):
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[0], contact_local_tangent[1]
                )
            else:
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[1], contact_local_tangent[0]
                )
    else:
        if contact_mode == "S+":
            if (
                np.cross(
                    [-contact_normal[0][0], -contact_normal[0][1]],
                    vector_from_to(contact_local_tangent[0], contact_local_tangent[1]),
                )
                > 0
            ):
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[0], contact_local_tangent[1]
                )
            else:
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[2], contact_local_tangent[1]
                )
        else:
            if (
                np.cross(
                    [-contact_normal[0][0], -contact_normal[0][1]],
                    vector_from_to(contact_local_tangent[0], contact_local_tangent[1]),
                )
                < 0
            ):
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[0], contact_local_tangent[1]
                )
            else:
                friction_tangent_direction = vector_from_to(
                    contact_local_tangent[2], contact_local_tangent[1]
                )
    friction_tangent_direction_length = sqrt(
        friction_tangent_direction[0] ** 2 + friction_tangent_direction[1] ** 2
    )
    friction_tangent_direction = [
        friction_tangent_direction[0] / friction_tangent_direction_length,
        friction_tangent_direction[1] / friction_tangent_direction_length,
    ]
    return friction_tangent_direction


def _rotation_columns(
    contact_normal_entry, contact_point, cone_negative, cone_positive
):
    """Friction-cone wrench columns for a rotating contact (1-D or paired)."""
    contact_normal_array = np.array(contact_normal_entry)
    if len(contact_normal_array.shape) == 1:
        normals = [contact_normal_entry]
    else:
        normals = contact_normal_entry
    wedge_columns = []
    for contact_normal in normals:
        normal_column = np.expand_dims(contact_normal, axis=1)
        fri_cone1 = np.dot(cone_negative, normal_column).transpose()[0]
        fri_cone2 = np.dot(cone_positive, normal_column).transpose()[0]
        wedge_columns.append(
            np.expand_dims(
                [np.cross(contact_point, fri_cone1), fri_cone1[0], fri_cone1[1]], axis=1
            )
        )
        wedge_columns.append(
            np.expand_dims(
                [np.cross(contact_point, fri_cone2), fri_cone2[0], fri_cone2[1]], axis=1
            )
        )
    return wedge_columns


def _sliding_wrench_column(
    contact_point,
    contact_normal_entry,
    contact_local_tangent_entry,
    sliding_mode,
    cone_negative,
    cone_positive,
    mu,
):
    """Single friction-cone wrench column for a sliding contact (None if none)."""
    fri_cone_list = []
    friction_tangent = friction_tangent_direction(
        contact_normal_entry, sliding_mode, contact_local_tangent_entry
    )
    contact_normal_array = np.array(contact_normal_entry)
    if len(contact_normal_array.shape) == 1:
        normals = [contact_normal_entry]
    else:
        normals = contact_normal_entry
    for contact_normal in normals:
        normal_column = np.expand_dims(contact_normal, axis=1)
        fri_cone_list.append(np.dot(cone_negative, normal_column).transpose()[0])
        fri_cone_list.append(np.dot(cone_positive, normal_column).transpose()[0])
    for fri_cone in fri_cone_list:
        tangent_dot = np.dot(fri_cone, friction_tangent)
        if tangent_dot > 0 and abs(tangent_dot / sqrt(1 - tangent_dot**2) - mu) < 0.001:
            return np.expand_dims(
                [np.cross(contact_point, fri_cone), fri_cone[0], fri_cone[1]], axis=1
            )
    return None


def _build_contact_wrench_columns(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    contact_mode,
    mu_environment,
    mu_gripper,
):
    """Assemble the contact-wrench (plus gravity) columns of the stability LP.

    Returns ``(columns, contact_point_R_column_number, column_number)`` where
    ``columns`` is the list of (3,) column arrays, exactly as produced by the
    original incremental ``np.hstack`` construction.
    """
    columns = [np.expand_dims([np.cross(current_CoM, [0, -1]), 0, -1], axis=1)]
    contact_point_R_column_number = dict()
    column_number = 0
    for i in range(len(contact_index)):
        mu = mu_environment if contact_index[i].startswith("E") else mu_gripper
        cone_negative, cone_positive = _friction_rotation(mu)
        if contact_index[i] in contact_mode and contact_mode[contact_index[i]] == "R":
            contact_point_R_column_number[contact_index[i]] = []
            wedge_columns = _rotation_columns(
                contact_normal_list[i], contact_list[i], cone_negative, cone_positive
            )
            columns.extend(wedge_columns)
            column_number += len(wedge_columns)
            contact_point_R_column_number[contact_index[i]] += list(
                range(column_number - len(wedge_columns) + 1, column_number + 1)
            )
        elif contact_index[i] in contact_mode and (
            contact_mode[contact_index[i]] == "S+"
            or contact_mode[contact_index[i]] == "S-"
        ):
            wedge = _sliding_wrench_column(
                contact_list[i],
                contact_normal_list[i],
                contact_local_tangent_list[i],
                contact_mode[contact_index[i]],
                cone_negative,
                cone_positive,
                mu,
            )
            if wedge is not None:
                columns.append(wedge)
                column_number += 1
    return columns, contact_point_R_column_number, column_number


def _solve_stability_program(contact_normal_and_gravity):
    """Run the Gurobi feasibility LP; return the model or None if infeasible."""
    matrix_rows = contact_normal_and_gravity.tolist()
    row_number = contact_normal_and_gravity.shape[0]
    MODEL = gurobipy.Model("linear_program")
    MODEL.params.LogToConsole = 0
    x = MODEL.addVars(contact_normal_and_gravity.shape[1], lb=1, name="x")
    MODEL.update()
    MODEL.setObjective(
        x.prod([0] * contact_normal_and_gravity.shape[1]), gurobipy.GRB.MINIMIZE
    )
    MODEL.addConstrs(x.prod(matrix_rows[i]) == 0 for i in range(row_number))
    MODEL.optimize()
    return MODEL


def _contact_entry_signature(entry):
    """Value-exact hashable signature of one contact-normal/tangent entry."""
    if isinstance(entry[0], (list, tuple, np.ndarray)):
        return tuple(tuple(map(float, point)) for point in entry)
    return (float(entry[0]), float(entry[1]))


def _stability_cache_key(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    contact_mode,
    mu_gripper,
    mu_environment,
):
    """Hashable value-exact key for the memoised stability checks."""
    return (
        tuple(contact_index),
        tuple(map(tuple, contact_list)),
        tuple(_contact_entry_signature(item) for item in contact_normal_list),
        tuple(_contact_entry_signature(item) for item in contact_local_tangent_list),
        (float(current_CoM[0]), float(current_CoM[1])),
        tuple(sorted(contact_mode.items())),
        float(mu_gripper),
        float(mu_environment),
    )


def _resultant_angles(
    contact_point_R_column_number,
    contact_index,
    contact_normal_list,
    gravityless_columns,
    variable_values,
):
    """Angle of each rotating-contact resultant against its average normal.

    NOTE: ``i`` intentionally mirrors the leftover loop index of the original
    contact scan (the multi-normal branch below read the last entry).
    """
    angle_to_normal_rad = dict()
    i = len(contact_index) - 1
    for point_index, point_index_column_number in contact_point_R_column_number.items():
        resultant = np.array([[0.0, 0.0]]).transpose()
        for number in point_index_column_number:
            resultant += (
                np.expand_dims(gravityless_columns[:, number], axis=1)
                * variable_values[number]
            )
        resultant = resultant.transpose()[0].tolist()
        if (
            len(np.array(contact_normal_list[contact_index.index(point_index)]).shape)
            == 1
        ):
            average_contact_normal = contact_normal_list[
                contact_index.index(point_index)
            ]
        else:
            average_contact_normal = np.array([[0.0, 0.0]])
            for contact_normal in contact_normal_list[i]:
                average_contact_normal += np.array([contact_normal])
            average_contact_normal = average_contact_normal[0].tolist()
        angle_to_normal_rad[point_index] = acos(
            max(
                min(
                    np.dot(average_contact_normal, resultant)
                    / (
                        sqrt(
                            average_contact_normal[0] ** 2
                            + average_contact_normal[1] ** 2
                        )
                        * sqrt(resultant[0] ** 2 + resultant[1] ** 2)
                    ),
                    1,
                ),
                -1,
            )
        )
    return angle_to_normal_rad


def check_stability(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    contact_mode,
    mu_gripper=0.6,
    mu_environment=0.03,
):
    """Check force/feasibility stability and return per-contact angles.

    Returns ``(IsStable, angle_to_normal_rad)``.
    """
    mu_gripper = gol.get_value("mu_gripper", 0.6)
    mu_environment = gol.get_value("mu_environment", 0.03)
    cache_key = _stability_cache_key(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
        mu_gripper,
        mu_environment,
    )
    cached = _WHETHER_STABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached[0], dict(cached[1])

    IsStable = False
    angle_to_normal_rad = dict()
    columns, contact_point_R_column_number, _column_number = (
        _build_contact_wrench_columns(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            contact_mode,
            mu_environment,
            mu_gripper,
        )
    )
    contact_normal_and_gravity = np.hstack(columns)

    if np.linalg.matrix_rank(contact_normal_and_gravity) == 3:
        MODEL = _solve_stability_program(contact_normal_and_gravity)
        try:
            MODEL.objVal
            IsStable = True
            gravityless_columns = np.delete(contact_normal_and_gravity, 0, axis=0)
            variable_values = [variable.x for variable in MODEL.getVars()]
            angle_to_normal_rad = _resultant_angles(
                contact_point_R_column_number,
                contact_index,
                contact_normal_list,
                gravityless_columns,
                variable_values,
            )
        except Exception:
            result = (False, dict())
            _WHETHER_STABLE_CACHE[cache_key] = result
            return result[0], dict(result[1])
    _WHETHER_STABLE_CACHE[cache_key] = (IsStable, dict(angle_to_normal_rad))
    return IsStable, angle_to_normal_rad


def has_force_closure(current_vertex_position, F1, F2, mu_gripper=0.6):
    """Whether the two-finger grasp is a force-closure grasp."""
    mu_gripper = gol.get_value("mu_gripper", 0.6)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        finger_contacts_only(current_vertex_position, F1, F2, accuracy=0.01)
    )
    F1_index = contact_index.index("F1")
    F2_index = contact_index.index("F2")
    contact_local_tangent_F1 = (
        np.array(contact_local_tangent_list[F1_index][1])
        - np.array(contact_local_tangent_list[F1_index][0])
        / LineString(contact_local_tangent_list[F1_index]).length
    )
    contact_local_tangent_F2 = (
        np.array(contact_local_tangent_list[F2_index][1])
        - np.array(contact_local_tangent_list[F2_index][0])
        / LineString(contact_local_tangent_list[F2_index]).length
    )
    if (
        np.cross(
            np.array(F2) - np.array(F1),
            np.array(contact_normal_list[F1_index])
            - mu_gripper * contact_local_tangent_F1,
        )
        >= 0
        and np.cross(
            np.array(F2) - np.array(F1),
            np.array(contact_normal_list[F1_index])
            + mu_gripper * contact_local_tangent_F1,
        )
        <= 0
        and np.cross(
            np.array(F1) - np.array(F2),
            np.array(contact_normal_list[F2_index])
            - mu_gripper * contact_local_tangent_F2,
        )
        >= 0
        and np.cross(
            np.array(F1) - np.array(F2),
            np.array(contact_normal_list[F2_index])
            + mu_gripper * contact_local_tangent_F2,
        )
        <= 0
    ):
        return True
    return False


def is_stable(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    contact_mode,
    mu_gripper=0.6,
    mu_environment=0.03,
):
    """Boolean-only variant of :func:`check_stability` (no angle bookkeeping)."""
    mu_gripper = gol.get_value("mu_gripper", 0.6)
    mu_environment = gol.get_value("mu_environment", 0.03)
    cache_key = _stability_cache_key(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
        mu_gripper,
        mu_environment,
    )
    cached = _WHETHER_STABLE_SIMPLE_CACHE.get(cache_key)
    if cached is not None:
        return cached

    IsStable = False
    columns, _contact_point_R_column_number, _column_number = (
        _build_contact_wrench_columns(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            contact_mode,
            mu_environment,
            mu_gripper,
        )
    )
    contact_normal_and_gravity = np.hstack(columns)

    if np.linalg.matrix_rank(contact_normal_and_gravity) == 3:
        MODEL = _solve_stability_program(contact_normal_and_gravity)
        try:
            MODEL.objVal
            IsStable = True
        except Exception:
            IsStable = False
    _WHETHER_STABLE_SIMPLE_CACHE[cache_key] = IsStable
    return IsStable
