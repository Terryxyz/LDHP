#!/usr/bin/env python
"""Bottom planning layer for the Type 2 open-frame gripper.

Extends the Type 1 layer with finger links (contacts along the gripper
frame), close-slide actions (``*Close``), flip pivots and the ``+``/``-``
gripper orientation switch; gripper poses carry a fifth orientation element.
"""

from itertools import chain
from math import ceil, cos, pi, sin, sqrt

import numpy as np
from general_functions import (
    angle_between_segments,
    check_stability,
    circumference,
    contact_points_and_normal,
    finger_contacts_only,
    finger_index2position,
    finger_position2index,
    foot_of_perpendicular,
    has_force_closure,
    inclination_angle,
    linear_ring,
    point_position_after_rotation,
    pose_key,
    reflection_matrix_coeffs,
    track_current_com,
    transform_params_move_a,
    type2_finger_contacts,
    vector_from_to,
)
from jerk import xtuple
from shapely.affinity import affine_transform, rotate, translate
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon
from top_and_middle_layer import (
    obtain_contact_state,
    tilted_vertex_positions,
    tilting_contact_edges,
)

_MULTI_POINT_CACHE = {}
_FINGER_POSITION_CACHE = {}


def _cached_multi_point(points):
    """Cached ``MultiPoint`` for a vertex list (same geometry, built once)."""
    key = pose_key(points)
    multi_point = _MULTI_POINT_CACHE.get(key)
    if multi_point is None:
        multi_point = MultiPoint(points)
        _MULTI_POINT_CACHE[key] = multi_point
    return multi_point


def finger_position_at_index(current_vertex_position, finger_index):
    if finger_index <= 0:
        return None
    elif finger_index > 100:
        return current_vertex_position[finger_index / 100 - 1]
    else:
        cache_key = (pose_key(current_vertex_position), finger_index)
        cached = _FINGER_POSITION_CACHE.get(cache_key)
        if cached is not None:
            return list(cached)
        point_index_temp = (finger_index - 0.5) * (
            circumference(current_vertex_position) / 100.0
        )
        point = finger_index2position(current_vertex_position, point_index_temp)
        _FINGER_POSITION_CACHE[cache_key] = point
        return list(point)


def _finger_clear_of_vertices(finger_position, ini_vertex_position):
    """Whether a finger position keeps 0.1 clearance from the object vertices."""
    return (
        _cached_multi_point([finger_position]).distance(
            _cached_multi_point(ini_vertex_position)
        )
        >= 0.1
    )


def _perpendicular_finger_position(stationary_contact, contact_angle, finger_position):
    """Foot of the perpendicular from ``finger_position`` onto the stationary
    finger direction line."""
    direction_end = [
        stationary_contact[0] + 1 * cos(contact_angle * pi / 180),
        stationary_contact[1] + 1 * sin(contact_angle * pi / 180),
    ]
    return foot_of_perpendicular(stationary_contact, direction_end, finger_position)


def _finger_pair_geometry(ini_vertex_position, F1_index, F2_index):
    """Finger contact points for a (possibly vertex-based) finger pair."""
    if F1_index <= 100 and F2_index <= 100:
        return finger_position_at_index(
            ini_vertex_position, F1_index
        ), finger_position_at_index(ini_vertex_position, F2_index)
    if F1_index > 100:
        F1_contact_position = ini_vertex_position[int(F1_index / 100) - 1]
        F1_angle = (F1_index % 100 - 1) * 5
        F1_direction_end = [
            F1_contact_position[0] + 1 * cos(F1_angle * pi / 180),
            F1_contact_position[1] + 1 * sin(F1_angle * pi / 180),
        ]
    else:
        F2_contact_position = ini_vertex_position[int(F2_index / 100) - 1]
        F2_angle = (F2_index % 100 - 1) * 5
        F2_direction_end = [
            F2_contact_position[0] + 1 * cos(F2_angle * pi / 180),
            F2_contact_position[1] + 1 * sin(F2_angle * pi / 180),
        ]
    if F2_index <= 100:
        F2_position = finger_position_at_index(ini_vertex_position, F2_index)
        F1_position = _perpendicular_finger_position(
            F1_contact_position, F1_angle, F2_position
        )
    elif F1_index <= 100:
        F1_position = finger_position_at_index(ini_vertex_position, F1_index)
        F2_position = _perpendicular_finger_position(
            F2_contact_position, F2_angle, F1_position
        )
    return F1_position, F2_position


def _vertex_vertex_pair_valid(ini_vertex_position, F1_index, F2_index):
    """Validity of a pair of vertex-based finger contacts."""
    F1_contact_position = ini_vertex_position[int(F1_index / 100) - 1]
    F1_angle = (F1_index % 100 - 1) * 5
    F1_direction_end = [
        F1_contact_position[0] + 1 * cos(F1_angle * pi / 180),
        F1_contact_position[1] + 1 * sin(F1_angle * pi / 180),
    ]
    F2_contact_position = ini_vertex_position[int(F2_index / 100) - 1]
    F2_angle = (F2_index % 100 - 1) * 5
    F2_direction_end = [
        F2_contact_position[0] + 1 * cos(F2_angle * pi / 180),
        F2_contact_position[1] + 1 * sin(F2_angle * pi / 180),
    ]
    parallel_distance = Point(F2_contact_position).distance(
        foot_of_perpendicular(
            F1_contact_position, F1_direction_end, F2_contact_position
        )
    )
    if (
        sqrt(parallel_distance**2 + 2**2)
        < (Point(F1_contact_position).distance(Point(F2_contact_position))) ** 2
    ):
        return False
    return True


def _mixed_pair_clear(
    ini_vertex_position, F1_position, F2_position, F1_index, F2_index
):
    """Whether the real-indexed finger of a mixed pair keeps its clearance."""
    if F2_index <= 100:
        return (
            _cached_multi_point([F2_position]).distance(
                _cached_multi_point(ini_vertex_position)
            )
            < 0.1
        )
    return (
        _cached_multi_point([F1_position]).distance(
            _cached_multi_point(ini_vertex_position)
        )
        < 0.1
    )


def is_valid_finger_pair(
    ini_vertex_position, ini_vertex_position_contract, F1_index, F2_index
):
    """Whether a finger contact pair can grasp the object in its initial pose."""
    if F1_index <= 100 and F2_index <= 100:
        F1_position, F2_position = _finger_pair_geometry(
            ini_vertex_position, F1_index, F2_index
        )
        if (
            _cached_multi_point([F1_position, F2_position]).distance(
                _cached_multi_point(ini_vertex_position)
            )
            < 0.1
        ):
            return False
    elif F1_index > 100 and F2_index > 100:
        if (
            F1_index % 100 == F2_index % 100
            or F1_index % 100 == F2_index % 100 + 36
            or F2_index % 100 == F1_index % 100 + 36
        ) == False:
            return False
        return _vertex_vertex_pair_valid(ini_vertex_position, F1_index, F2_index)
    else:
        F1_position, F2_position = _finger_pair_geometry(
            ini_vertex_position, F1_index, F2_index
        )
        if _mixed_pair_clear(
            ini_vertex_position, F1_position, F2_position, F1_index, F2_index
        ):
            return False
    if Point(F1_position).distance(Point(F2_position)) < 0.05:
        return False
    if Point(F1_position).distance(Point(F2_position)) > 1.4:
        return False
    return _finger_links_clear_object(
        F1_position, F2_position, ini_vertex_position_contract
    )


def _finger_links_clear_object(F1_position, F2_position, ini_vertex_position_contract):
    """Whether the gripper finger links clear the contracted object hull.

    Mirrors the original: either perpendicular link side clearing the object
    makes the pair valid.
    """
    F1_F2_vector = [
        (F2_position[0] - F1_position[0])
        / LineString([F1_position, F2_position]).length,
        (F2_position[1] - F1_position[1])
        / LineString([F1_position, F2_position]).length,
    ]
    F2_F1_vector = [-F1_F2_vector[0], -F1_F2_vector[1]]
    F1_F2_perp1 = [-F1_F2_vector[1], F1_F2_vector[0]]
    F1_F2_perp2 = [F1_F2_vector[1], -F1_F2_vector[0]]
    F1_F1_F2_perp1 = [
        F1_position,
        [F1_position[0] + 2 * F1_F2_perp1[0], F1_position[1] + 2 * F1_F2_perp1[1]],
    ]
    F2_F1_F2_perp1 = [
        F2_position,
        [F2_position[0] + 2 * F1_F2_perp1[0], F2_position[1] + 2 * F1_F2_perp1[1]],
    ]
    F1_perp1_out = [
        [F1_position[0] + 0.8 * F1_F2_perp1[0], F1_position[1] + 0.8 * F1_F2_perp1[1]],
        [
            F1_position[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F2_F1_vector[0],
            F1_position[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F2_F1_vector[1],
        ],
    ]
    F2_perp1_out = [
        [F2_position[0] + 0.8 * F1_F2_perp1[0], F2_position[1] + 0.8 * F1_F2_perp1[1]],
        [
            F2_position[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F1_F2_vector[0],
            F2_position[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F1_F2_vector[1],
        ],
    ]
    F1_F1_F2_perp2 = [
        F1_position,
        [F1_position[0] + 2 * F1_F2_perp2[0], F1_position[1] + 2 * F1_F2_perp2[1]],
    ]
    F2_F1_F2_perp2 = [
        F2_position,
        [F2_position[0] + 2 * F1_F2_perp2[0], F2_position[1] + 2 * F1_F2_perp2[1]],
    ]
    F1_perp2_out = [
        [F1_position[0] + 0.8 * F1_F2_perp2[0], F1_position[1] + 0.8 * F1_F2_perp2[1]],
        [
            F1_position[0] + 0.8 * F1_F2_perp2[0] + 0.35 * F2_F1_vector[0],
            F1_position[1] + 0.8 * F1_F2_perp2[1] + 0.35 * F2_F1_vector[1],
        ],
    ]
    F2_perp2_out = [
        [F2_position[0] + 0.8 * F1_F2_perp2[0], F2_position[1] + 0.8 * F1_F2_perp2[1]],
        [
            F2_position[0] + 0.8 * F1_F2_perp2[0] + 0.35 * F1_F2_vector[0],
            F2_position[1] + 0.8 * F1_F2_perp2[1] + 0.35 * F1_F2_vector[1],
        ],
    ]
    if (
        MultiLineString(
            [F1_F1_F2_perp1, F2_F1_F2_perp1, F1_perp1_out, F2_perp1_out]
        ).distance(ini_vertex_position_contract)
        > 0
        or MultiLineString(
            [F1_F1_F2_perp2, F2_F1_F2_perp2, F1_perp2_out, F2_perp2_out]
        ).distance(ini_vertex_position_contract)
        > 0
    ):
        return True
    return False


def feasible_finger_pairs(ini_vertex_position):
    F1_index_set = range(1, 101)
    F2_index_set = range(1, 101)
    grasp_index_list = [(i, j) for i in F1_index_set for j in F2_index_set]
    temp_list = grasp_index_list[:]
    ini_vertex_position_contract = Polygon(ini_vertex_position).buffer(-0.01)
    for grasp_index in temp_list:
        if grasp_index[0] == grasp_index[1]:
            grasp_index_list.remove(grasp_index)
        elif (
            is_valid_finger_pair(
                ini_vertex_position,
                ini_vertex_position_contract,
                grasp_index[0],
                grasp_index[1],
            )
            == False
        ):
            grasp_index_list.remove(grasp_index)
    return grasp_index_list


def pairs_avoiding_collision(
    current_vertex_position,
    feasible_fcp_set,
    ini_vertex_position,
    profile_environment,
    accuracy=0.002,
):
    environment_line = LineString(profile_environment)
    avoid_index_set = []
    for index in range(1, 101):
        finger_position = finger_position_at_index(current_vertex_position, index)
        if Point(finger_position).distance(environment_line) < accuracy:
            avoid_index_set.append(index)
    for vertex_index in range(len(current_vertex_position)):
        if (
            Point(current_vertex_position[vertex_index]).distance(environment_line)
            < accuracy
        ):
            avoid_index_set += range(
                100 * (vertex_index + 1) + 1, 100 * (vertex_index + 1) + 73
            )
    feasible_fcp_set0 = np.array(feasible_fcp_set)
    if avoid_index_set:
        determine_condition = np.isin(
            feasible_fcp_set0[:, 0], avoid_index_set
        ) | np.isin(feasible_fcp_set0[:, 1], avoid_index_set)
    else:
        determine_condition = np.zeros(feasible_fcp_set0.shape[0], dtype=bool)
    feasible_fcp_set1 = feasible_fcp_set0[~determine_condition]
    feasible_fcp_set1 = list(xtuple(feasible_fcp_set1.tolist()))
    feasible_fcp_set2 = feasible_fcp_set1
    current_vertex_position_contract = Polygon(current_vertex_position).buffer(-0.005)
    feasible_gripper_pose_set = []
    for fcp in feasible_fcp_set2:
        gripper_pose_set = gripper_pose_for_pair(
            current_vertex_position,
            current_vertex_position_contract,
            fcp[0],
            fcp[1],
            ini_vertex_position,
            profile_environment,
        )
        if gripper_pose_set == []:
            feasible_fcp_set1.remove(fcp)
        feasible_gripper_pose_set += gripper_pose_set
    return feasible_fcp_set1, feasible_gripper_pose_set


def feasible_pairs_per_pose(
    feasible_fcp_set,
    object_pose_trajectory,
    ini_vertex_position,
    profile_environment,
    fcp_set_index_memory=dict(),
    gripper_pose_set_index_memory=dict(),
):
    feasible_fcp_set_list = []
    feasible_gripper_pose_set_list = []
    for i in range(len(object_pose_trajectory)):
        object_pose_discrete = [
            [(round(vertex[0] * 100) / 100), (round(vertex[1] * 100) / 100)]
            for vertex in object_pose_trajectory[i]
        ]
        if (
            xtuple(object_pose_discrete) in fcp_set_index_memory
            and xtuple(object_pose_discrete) in gripper_pose_set_index_memory
        ):
            feasible_fcp_set_list.append(
                fcp_set_index_memory[xtuple(object_pose_discrete)]
            )
            feasible_gripper_pose_set_list.append(
                gripper_pose_set_index_memory[xtuple(object_pose_discrete)]
            )
        else:
            fcp_index_list_temp = feasible_fcp_set[:]
            feasible_fcp_set1, feasible_gripper_pose_set1 = pairs_avoiding_collision(
                object_pose_trajectory[i],
                fcp_index_list_temp,
                ini_vertex_position,
                profile_environment,
            )
            feasible_fcp_set_list.append(feasible_fcp_set1)
            feasible_gripper_pose_set_list.append(feasible_gripper_pose_set1)
            fcp_set_index_memory[xtuple(object_pose_discrete)] = feasible_fcp_set1
            gripper_pose_set_index_memory[xtuple(object_pose_discrete)] = (
                feasible_gripper_pose_set1
            )
    return (
        feasible_fcp_set_list,
        fcp_set_index_memory,
        feasible_gripper_pose_set_list,
        gripper_pose_set_index_memory,
    )


# time1=time.time()
# aaa=feasible_finger_pairs([[0.5,0], [1.2,0], [1.2,1.5], [0.5,1.5]])


def gripper_pose_for_pair(
    current_vertex_position,
    current_vertex_position_contract,
    F1_index,
    F2_index,
    ini_vertex_position,
    profile_environment,
):
    if F1_index <= 100 and F2_index <= 100:
        F1_position = finger_position_at_index(current_vertex_position, F1_index)
        F2_position = finger_position_at_index(current_vertex_position, F2_index)
        aperture = Point(F1_position).distance(Point(F2_position))
        if aperture < 0.01:
            return []
        center_position = [
            (F1_position[0] + F2_position[0]) / 2,
            (F1_position[1] + F2_position[1]) / 2,
        ]
        angle = inclination_angle(F1_position, F2_position) * 180 / pi
        F1_F2_vector = [
            (F2_position[0] - F1_position[0])
            / LineString([F1_position, F2_position]).length,
            (F2_position[1] - F1_position[1])
            / LineString([F1_position, F2_position]).length,
        ]
        F2_F1_vector = [-F1_F2_vector[0], -F1_F2_vector[1]]
        F1_F2_perp1 = [cos(angle * pi / 180 + pi / 2), sin(angle * pi / 180 + pi / 2)]
        F1_F2_perp2 = [cos(angle * pi / 180 - pi / 2), sin(angle * pi / 180 - pi / 2)]
        F1_F1_F2_perp1 = [
            F1_position,
            [F1_position[0] + 2 * F1_F2_perp1[0], F1_position[1] + 2 * F1_F2_perp1[1]],
        ]
        F2_F1_F2_perp1 = [
            F2_position,
            [F2_position[0] + 2 * F1_F2_perp1[0], F2_position[1] + 2 * F1_F2_perp1[1]],
        ]
        F1_perp1_out = [
            [
                F1_position[0] + 0.8 * F1_F2_perp1[0],
                F1_position[1] + 0.8 * F1_F2_perp1[1],
            ],
            [
                F1_position[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F2_F1_vector[0],
                F1_position[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F2_F1_vector[1],
            ],
        ]
        F2_perp1_out = [
            [
                F2_position[0] + 0.8 * F1_F2_perp1[0],
                F2_position[1] + 0.8 * F1_F2_perp1[1],
            ],
            [
                F2_position[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F1_F2_vector[0],
                F2_position[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F1_F2_vector[1],
            ],
        ]
        F1_F1_F2_perp2 = [
            F1_position,
            [F1_position[0] + 2 * F1_F2_perp2[0], F1_position[1] + 2 * F1_F2_perp2[1]],
        ]
        F2_F1_F2_perp2 = [
            F2_position,
            [F2_position[0] + 2 * F1_F2_perp2[0], F2_position[1] + 2 * F1_F2_perp2[1]],
        ]
        F1_perp2_out = [
            [
                F1_position[0] + 0.8 * F1_F2_perp2[0],
                F1_position[1] + 0.8 * F1_F2_perp2[1],
            ],
            [
                F1_position[0] + 0.8 * F1_F2_perp2[0] + 0.35 * F2_F1_vector[0],
                F1_position[1] + 0.8 * F1_F2_perp2[1] + 0.35 * F2_F1_vector[1],
            ],
        ]
        F2_perp2_out = [
            [
                F2_position[0] + 0.8 * F1_F2_perp2[0],
                F2_position[1] + 0.8 * F1_F2_perp2[1],
            ],
            [
                F2_position[0] + 0.8 * F1_F2_perp2[0] + 0.35 * F1_F2_vector[0],
                F2_position[1] + 0.8 * F1_F2_perp2[1] + 0.35 * F1_F2_vector[1],
            ],
        ]
        gripper_pose_set = []
        if (
            MultiLineString(
                [F1_F1_F2_perp1, F2_F1_F2_perp1, F1_perp1_out, F2_perp1_out]
            ).distance(LineString(profile_environment))
            > 0.002
            and MultiLineString(
                [F1_F1_F2_perp1, F2_F1_F2_perp1, F1_perp1_out, F2_perp1_out]
            ).distance(current_vertex_position_contract)
            > 0
        ):
            gripper_pose_set.append(
                (center_position[0], center_position[1], aperture, angle + 90, "+")
            )
        if (
            MultiLineString(
                [F1_F1_F2_perp2, F2_F1_F2_perp2, F1_perp2_out, F2_perp2_out]
            ).distance(LineString(profile_environment))
            > 0.002
            and MultiLineString(
                [F1_F1_F2_perp2, F2_F1_F2_perp2, F1_perp2_out, F2_perp2_out]
            ).distance(current_vertex_position_contract)
            > 0
        ):
            gripper_pose_set.append(
                (center_position[0], center_position[1], aperture, angle - 90, "-")
            )
        return gripper_pose_set


# time1=time.time()


def system_config_list_tip(
    current_vertex_position,
    current_F1,
    current_F2,
    pole,
    direction,
    rotate_angle,
    tip_step=5,
):
    object_pose_list = []
    F1_list = []
    F2_list = []
    for angle in np.arange(0, rotate_angle, tip_step):
        if direction == "CCW":
            object_pose = [
                point_position_after_rotation(vertex, pole, angle)
                for vertex in current_vertex_position
            ]
            object_pose_list.append(object_pose)
            F1 = point_position_after_rotation(current_F1, pole, angle)
            F1_list.append(F1)
            F2 = point_position_after_rotation(current_F2, pole, angle)
            F2_list.append(F2)
        else:
            object_pose = [
                point_position_after_rotation(vertex, pole, -angle)
                for vertex in current_vertex_position
            ]
            object_pose_list.append(object_pose)
            F1 = point_position_after_rotation(current_F1, pole, -angle)
            F1_list.append(F1)
            F2 = point_position_after_rotation(current_F2, pole, -angle)
            F2_list.append(F2)
    if direction == "CCW":
        object_pose = [
            point_position_after_rotation(vertex, pole, rotate_angle)
            for vertex in current_vertex_position
        ]
        object_pose_list.append(object_pose)
        F1 = point_position_after_rotation(current_F1, pole, rotate_angle)
        F1_list.append(F1)
        F2 = point_position_after_rotation(current_F2, pole, rotate_angle)
        F2_list.append(F2)
    else:
        object_pose = [
            point_position_after_rotation(vertex, pole, -rotate_angle)
            for vertex in current_vertex_position
        ]
        object_pose_list.append(object_pose)
        F1 = point_position_after_rotation(current_F1, pole, -rotate_angle)
        F1_list.append(F1)
        F2 = point_position_after_rotation(current_F2, pole, -rotate_angle)
        F2_list.append(F2)
    return object_pose_list, F1_list, F2_list


def system_config_list_push(
    current_vertex_position,
    current_F1,
    current_F2,
    direction,
    distance,
    translate_step=0.1,
):
    object_pose_list = []
    F1_list = []
    F2_list = []
    for translate_step in np.arange(0, distance, (distance - 0.1) / 20):
        object_pose = [
            [
                vertex[0] + translate_step * direction[0],
                vertex[1] + translate_step * direction[1],
            ]
            for vertex in current_vertex_position
        ]
        object_pose_list.append(object_pose)
        F1 = [
            current_F1[0] + translate_step * direction[0],
            current_F1[1] + translate_step * direction[1],
        ]
        F1_list.append(F1)
        F2 = [
            current_F2[0] + translate_step * direction[0],
            current_F2[1] + translate_step * direction[1],
        ]
        F2_list.append(F2)
    object_pose = [
        [vertex[0] + distance * direction[0], vertex[1] + distance * direction[1]]
        for vertex in current_vertex_position
    ]
    object_pose_list.append(object_pose)
    F1 = [
        current_F1[0] + distance * direction[0],
        current_F1[1] + distance * direction[1],
    ]
    F1_list.append(F1)
    F2 = [
        current_F2[0] + distance * direction[0],
        current_F2[1] + distance * direction[1],
    ]
    F2_list.append(F2)
    return object_pose_list, F1_list, F2_list


def system_config_list_move_in_air(
    current_vertex_position,
    current_F1,
    current_F2,
    direction,
    distance,
    translate_step=0.1,
):
    object_pose_list = []
    F1_list = []
    F2_list = []
    for translate_step in np.arange(0, distance, (distance - 0.1) / 20):
        object_pose = [
            [
                vertex[0] + translate_step * direction[0],
                vertex[1] + translate_step * direction[1],
            ]
            for vertex in current_vertex_position
        ]
        object_pose_list.append(object_pose)
        F1 = [
            current_F1[0] + translate_step * direction[0],
            current_F1[1] + translate_step * direction[1],
        ]
        F1_list.append(F1)
        F2 = [
            current_F2[0] + translate_step * direction[0],
            current_F2[1] + translate_step * direction[1],
        ]
        F2_list.append(F2)
    object_pose = [
        [vertex[0] + distance * direction[0], vertex[1] + distance * direction[1]]
        for vertex in current_vertex_position
    ]
    object_pose_list.append(object_pose)
    F1 = [
        current_F1[0] + distance * direction[0],
        current_F1[1] + distance * direction[1],
    ]
    F1_list.append(F1)
    F2 = [
        current_F2[0] + distance * direction[0],
        current_F2[1] + distance * direction[1],
    ]
    F2_list.append(F2)
    return object_pose_list, F1_list, F2_list


def tilting_system_configs(
    current_vertex_position,
    current_F1,
    current_F2,
    target_contact_state,
    total_angle,
    profile_environment,
):
    object_pose_list = []
    F1_list = []
    F2_list = []
    current_contact_state = obtain_contact_state(
        current_vertex_position, profile_environment
    )
    contact_edge_point = dict()
    contact_edge_point = tilting_contact_edges(
        current_vertex_position, target_contact_state, profile_environment
    )
    if total_angle > 0:
        rotate_step = 0.5
    else:
        rotate_step = -0.5
    for angle in np.append(np.arange(0, total_angle, rotate_step), total_angle):
        new_vertex_position = tilted_vertex_positions(
            contact_edge_point, angle, current_vertex_position, profile_environment
        )
        object_pose_list.append(new_vertex_position)
        [new_F1, new_F2] = tilted_vertex_positions(
            contact_edge_point, angle, [current_F1, current_F2], profile_environment
        )
        F1_list.append(new_F1)
        F2_list.append(new_F2)
    return object_pose_list, F1_list, F2_list


def system_config_list(
    current_vertex_position,
    current_F1,
    current_F2,
    target_action,
    action_parameter,
    profile_environment,
):
    if target_action == "Tip":
        [rotation_pole, rotation_direction, rotation_angle] = action_parameter
        return system_config_list_tip(
            current_vertex_position,
            current_F1,
            current_F2,
            rotation_pole,
            rotation_direction,
            rotation_angle,
        )
    elif target_action == "Push":
        [push_direction, push_distance] = action_parameter
        return system_config_list_push(
            current_vertex_position,
            current_F1,
            current_F2,
            push_direction,
            push_distance,
        )
    elif target_action == "Tilting-slide":
        [target_contact_state, A_r] = action_parameter
        return tilting_system_configs(
            current_vertex_position,
            current_F1,
            current_F2,
            target_contact_state,
            A_r,
            profile_environment,
        )
    elif target_action == "Move-in-air":
        [move_direction, move_distance] = action_parameter
        return system_config_list_move_in_air(
            current_vertex_position,
            current_F1,
            current_F2,
            move_direction,
            move_distance,
            profile_environment,
        )
    else:
        return "Wrong input"


def tip_stability_at_pose(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    pole,
    direction,
    profile_environment,
    accuracy=0.002,
):
    """Instantaneous grasp stability of a tipping motion."""
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(
            current_vertex_position,
            current_F1,
            current_F2,
            profile_environment,
            ini_vertex_position,
            F1_index,
            F2_index,
        )
    )
    contact_index_E, contact_list_E, contact_normal_list_E = (
        _environment_contact_triples(contact_index, contact_list, contact_normal_list)
    )
    contact_mode = {"F1": "R", "F2": "R"}
    for i in range(len(contact_index_E)):
        # The mixed indexing below (E-list then full list) mirrors the original;
        # environment contacts precede finger contacts, so entries coincide.
        radius = [contact_list_E[i][0] - pole[0], contact_list[i][1] - pole[1]]
        velocity = [-radius[1], radius[0]]
        if np.cross(radius, velocity) < 0 and direction == "CCW":
            velocity = [-velocity[0], -velocity[1]]
        elif np.cross(radius, velocity) > 0 and direction == "CW":
            velocity = [-velocity[0], -velocity[1]]
        contact_mode[contact_index_E[i]] = _classify_contact_mode(
            velocity, contact_normal_list_E[i], 0.001
        )
    current_CoM = track_current_com(
        ini_vertex_position, current_vertex_position, ini_CoM_position
    )
    is_stable_now, angle_to_normal_rad = check_stability(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
    )
    if is_stable_now == False:
        return False, None
    return True, max(angle_to_normal_rad.values())


def Suitable_Grasp_tip(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    pole,
    direction,
    rotate_angle,
    profile_environment,
):
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    object_pose_list, F1_list, F2_list = system_config_list_tip(
        current_vertex_position, current_F1, current_F2, pole, direction, rotate_angle
    )
    cost = 0
    for i in range(len(object_pose_list)):
        IsStable_instantaneous, angle_to_normal_rad = tip_stability_at_pose(
            object_pose_list[i],
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            pole,
            direction,
            profile_environment,
        )
        if IsStable_instantaneous == False:
            return False, None
        else:
            cost += angle_to_normal_rad / (pi / 2.0)
    return True, cost / len(object_pose_list)


def push_stability_at_pose(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    direction,
    profile_environment,
):
    """Instantaneous grasp stability of a pushing motion."""
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(
            current_vertex_position,
            current_F1,
            current_F2,
            profile_environment,
            ini_vertex_position,
            F1_index,
            F2_index,
        )
    )
    contact_index_E, _contact_list_E, contact_normal_list_E = (
        _environment_contact_triples(contact_index, contact_list, contact_normal_list)
    )
    contact_mode = {"F1": "R", "F2": "R"}
    for i in range(len(contact_index_E)):
        contact_mode_i = _classify_contact_mode(
            direction, contact_normal_list_E[i], 0.00001, multi_normal_unset=True
        )
        if contact_mode_i is not None:
            contact_mode[contact_index_E[i]] = contact_mode_i

    current_CoM = track_current_com(
        ini_vertex_position, current_vertex_position, ini_CoM_position
    )
    is_stable_now, angle_to_normal_rad = check_stability(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
    )
    if is_stable_now == False:
        return False, None
    return True, max(angle_to_normal_rad.values())


def Suitable_Grasp_push(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    direction,
    distance,
    profile_environment,
):
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    object_pose_list, F1_list, F2_list = system_config_list_push(
        current_vertex_position, current_F1, current_F2, direction, distance
    )
    if (
        abs(
            np.cross(
                [
                    (current_F2[0] - current_F1[0])
                    / LineString([current_F1, current_F2]).length,
                    (current_F2[1] - current_F1[1])
                    / LineString([current_F1, current_F2]).length,
                ],
                direction,
            )
        )
        < 0.001
    ):
        return False, None
    cost = 0
    for i in np.arange(0, len(object_pose_list) - 2, len(object_pose_list) - 3):
        IsStable_instantaneous, angle_to_normal_rad = push_stability_at_pose(
            object_pose_list[i],
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            direction,
            profile_environment,
        )
        if IsStable_instantaneous == False:
            return False, None
        else:
            cost += angle_to_normal_rad / (pi / 2.0)
        return True, cost / len(object_pose_list)


def air_move_stability_at_pose(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    direction,
    profile_environment,
):
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(
            current_vertex_position,
            current_F1,
            current_F2,
            profile_environment,
            ini_vertex_position,
            F1_index,
            F2_index,
        )
    )
    contact_index_E = []
    contact_list_E = []
    contact_normal_list_E = []
    for i in range(len(contact_index)):
        if contact_index[i].startswith("E"):
            contact_index_E.append(contact_index[i])
            contact_list_E.append(contact_list[i])
            contact_normal_list_E.append(contact_normal_list[i])
    contact_mode = {"F1": "R", "F2": "R"}
    for i in range(len(contact_index_E)):
        contact_mode[contact_index_E[i]] = "B"
    current_CoM = track_current_com(
        ini_vertex_position, current_vertex_position, ini_CoM_position
    )
    IsStable, angle_to_normal_rad = check_stability(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
    )
    if IsStable == False:
        return False, None
    else:
        angle_to_normal_rad = max(angle_to_normal_rad.values())
        return True, angle_to_normal_rad


def air_move_grasp_suitable(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    direction,
    distance,
    profile_environment,
):
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    object_pose_list, F1_list, F2_list = system_config_list_push(
        current_vertex_position, current_F1, current_F2, direction, distance
    )
    cost = 0
    for i in np.arange(0, len(object_pose_list) - 2, len(object_pose_list) - 3):
        IsStable_instantaneous, angle_to_normal_rad = air_move_stability_at_pose(
            object_pose_list[i],
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            direction,
            profile_environment,
        )
        if IsStable_instantaneous == False:
            return False, None
        else:
            cost += angle_to_normal_rad / (pi / 2.0)
        return True, cost / len(object_pose_list)


def tilt_stability_at_pose(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    target_contact_state,
    rotate_angle_direction,
    profile_environment,
):
    """Instantaneous grasp stability of a tilting-slide motion."""
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(
            current_vertex_position,
            current_F1,
            current_F2,
            profile_environment,
            ini_vertex_position,
            F1_index,
            F2_index,
        )
    )
    contact_index_E, contact_list_E, contact_normal_list_E = (
        _environment_contact_triples(contact_index, contact_list, contact_normal_list)
    )
    contact_edge_point = tilting_contact_edges(
        current_vertex_position, target_contact_state, profile_environment
    )
    contact_mode = {"F1": "R", "F2": "R"}
    for i in range(len(contact_index_E)):
        moved_point = tilted_vertex_positions(
            contact_edge_point,
            rotate_angle_direction,
            [contact_list_E[i]],
            profile_environment,
        )[0]
        velocity = [
            moved_point[0] - contact_list_E[i][0],
            moved_point[1] - contact_list_E[i][1],
        ]
        contact_mode_i = _classify_contact_mode(
            velocity, contact_normal_list_E[i], 0.00001, multi_normal_unset=True
        )
        if contact_mode_i is not None:
            contact_mode[contact_index_E[i]] = contact_mode_i

    current_CoM = track_current_com(
        ini_vertex_position, current_vertex_position, ini_CoM_position
    )
    is_stable_now, angle_to_normal_rad = check_stability(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        contact_mode,
    )
    if is_stable_now == False:
        return False, None
    return True, max(angle_to_normal_rad.values())


def tilt_grasp_suitable(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    target_contact_state,
    A_r,
    profile_environment,
):
    current_F1 = finger_position_at_index(current_vertex_position, F1_index)
    current_F2 = finger_position_at_index(current_vertex_position, F2_index)
    object_pose_list, F1_list, F2_list = tilting_system_configs(
        current_vertex_position,
        current_F1,
        current_F2,
        target_contact_state,
        A_r,
        profile_environment,
    )
    cost = 0
    if A_r > 0:
        rotate_angle_direction = 1
    else:
        rotate_angle_direction = -1
    for i in np.arange(1, len(object_pose_list) - 2, 8):
        IsStable_instantaneous, angle_to_normal_rad = tilt_stability_at_pose(
            object_pose_list[i],
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            target_contact_state,
            rotate_angle_direction,
            profile_environment,
        )
        if IsStable_instantaneous == False:
            return False, None
        else:
            cost += angle_to_normal_rad / (pi / 2.0)
        return True, cost / len(object_pose_list)


def object_trajectory_moveobject(
    current_vertex_position, action, parameter, profile_environment
):
    trajectory = [current_vertex_position]
    if action == "Tip":
        for angle in np.hstack(
            (np.arange(0, parameter[2], 5 * np.sign(parameter[2])), parameter[2])
        ):
            if parameter[1] == "CW":
                new_vertex_position = [
                    point_position_after_rotation(point, parameter[0], -angle)
                    for point in current_vertex_position
                ]
            else:
                new_vertex_position = [
                    point_position_after_rotation(point, parameter[0], angle)
                    for point in current_vertex_position
                ]
            trajectory.append(new_vertex_position)
    elif action == "Push" or action == "Move-in-air":
        for distance in np.hstack(
            (np.arange(0, parameter[1], 0.1 * np.sign(parameter[1])), parameter[1])
        ):
            new_vertex_position = [
                [
                    point[0] + distance * parameter[0][0],
                    point[1] + distance * parameter[0][1],
                ]
                for point in current_vertex_position
            ]
            trajectory.append(new_vertex_position)
    elif action == "Tilting-slide":
        contact_edge_point = tilting_contact_edges(
            current_vertex_position, parameter[0], profile_environment
        )
        for angle in np.hstack(
            (np.arange(0, parameter[1], 2 * np.sign(parameter[1])), parameter[1])
        ):
            trajectory.append(
                tilted_vertex_positions(
                    contact_edge_point,
                    angle,
                    current_vertex_position,
                    profile_environment,
                )
            )
    return trajectory


def gripper_trajectory_moveobject(
    current_vertex_position,
    current_gripper_pose,
    action,
    parameter,
    profile_environment,
):
    trajectory = [current_gripper_pose]
    _0, _1, current_gripper_profile = gripper_profile(current_gripper_pose)
    if action == "Tip":
        rotation_point = Point(parameter[0])
        for angle in np.hstack(
            (np.arange(0, parameter[2], 5 * np.sign(parameter[2])), parameter[2])
        ):
            if parameter[1] == "CW":
                new_gripper_profile = rotate(
                    current_gripper_profile, -angle, origin=rotation_point
                )
            else:
                new_gripper_profile = rotate(
                    current_gripper_profile, angle, origin=rotation_point
                )
            trajectory.append(gripper_pose_of_profile(new_gripper_profile))
    elif action == "Push" or action == "Move-in-air":
        for distance in np.hstack(
            (np.arange(0, parameter[1], 0.1 * np.sign(parameter[1])), parameter[1])
        ):
            new_gripper_profile = translate(
                current_gripper_profile,
                xoff=distance * parameter[0][0],
                yoff=distance * parameter[0][1],
            )
            trajectory.append(gripper_pose_of_profile(new_gripper_profile))
    elif action == "Tilting-slide":
        contact_edge_point = tilting_contact_edges(
            current_vertex_position, parameter[0], profile_environment
        )
        pole_point = Point(current_vertex_position[0])
        for angle in np.hstack(
            (np.arange(0, parameter[1], 2 * np.sign(parameter[1])), parameter[1])
        ):
            new_object_vertex_position = tilted_vertex_positions(
                contact_edge_point, angle, current_vertex_position, profile_environment
            )
            delta_translate, D_r, A_r = transform_params_move_a(
                current_vertex_position[0],
                current_vertex_position[1],
                new_object_vertex_position[0],
                new_object_vertex_position[1],
            )
            new_gripper_profile = rotate(
                current_gripper_profile, A_r, origin=pole_point, use_radians=True
            )
            new_gripper_profile = translate(
                new_gripper_profile, xoff=delta_translate[0], yoff=delta_translate[1]
            )
            trajectory.append(gripper_pose_of_profile(new_gripper_profile))
    return trajectory


def is_fcp_suitable(
    current_vertex_position,
    F1_index,
    F2_index,
    ini_vertex_position,
    ini_CoM_position,
    target_action,
    action_parameter,
    profile_environment,
):
    F1_position = finger_position_at_index(current_vertex_position, F1_index)
    F2_position = finger_position_at_index(current_vertex_position, F2_index)
    Is_force_closure = has_force_closure(
        current_vertex_position, F1_position, F2_position
    )
    if Is_force_closure == True:
        cost = 0.5
    else:
        cost = 1
    if target_action == "Tip":
        [rotation_pole, rotation_direction, rotation_angle] = action_parameter
        whether_suitable, cost_add = Suitable_Grasp_tip(
            current_vertex_position,
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            rotation_pole,
            rotation_direction,
            rotation_angle,
            profile_environment,
        )
        if whether_suitable == True:
            return True, cost + cost_add
        else:
            return False, None
    elif target_action == "Push":
        [push_direction, push_distance] = action_parameter
        whether_suitable, cost_add = Suitable_Grasp_push(
            current_vertex_position,
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            push_direction,
            push_distance,
            profile_environment,
        )
        if whether_suitable == True:
            return True, cost + cost_add
        else:
            return False, None
    elif target_action == "Tilting-slide":
        [target_contact_state, A_r] = action_parameter
        whether_suitable, cost_add = tilt_grasp_suitable(
            current_vertex_position,
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            target_contact_state,
            A_r,
            profile_environment,
        )
        if whether_suitable == True:
            return True, cost + cost_add
        else:
            return False, None
    elif target_action == "Move-in-air":
        [move_direction, move_distance] = action_parameter
        whether_suitable, cost_add = air_move_grasp_suitable(
            current_vertex_position,
            F1_index,
            F2_index,
            ini_vertex_position,
            ini_CoM_position,
            move_direction,
            move_distance,
            profile_environment,
        )
        if whether_suitable == True:
            return True, cost + cost_add
        else:
            return False, None
    else:
        return False, None


"""
for i in range(1,100):
    for j in range(1,100):
        if is_fcp_suitable([[1.0, 0.4950000000000001], [1.495, 0.0], [2.556, 1.06], [2.06, 1.556]], i, j, [[1,0.7], [1,0], [2.5,0], [2.5,0.7]], [1.75,0.35] , 'Move-in-air', [[0, 1], 1.0], [[0,0.75], [0,0], [3,0], [3,0.75]])[0]==True:
            print i,j
"""


def suitable_pairs_per_action(
    action_sequence,
    action_parameter_sequence,
    object_pose_trajectory_plus_ini,
    feasible_grasp_set_list_plus_ini,
    ini_vertex_position,
    ini_CoM_position,
    profile_environment,
):
    suitable_grasp_list_sequence = []
    suitable_grasp_cost_list_sequence = []
    for i in range(len(action_sequence)):
        suitable_grasp_list = []
        suitable_grasp_cost_list = []
        current_feasible_grasp_set = list(
            set(feasible_grasp_set_list_plus_ini[i]).intersection(
                set(feasible_grasp_set_list_plus_ini[i + 1])
            )
        )
        for grasp in current_feasible_grasp_set:
            if grasp[0] == 0 or grasp[1] == 0:
                continue
            whether_suitable, cost = is_fcp_suitable(
                object_pose_trajectory_plus_ini[i],
                grasp[0],
                grasp[1],
                ini_vertex_position,
                ini_CoM_position,
                action_sequence[i],
                action_parameter_sequence[i],
                profile_environment,
            )
            if whether_suitable == True:
                suitable_grasp_list.append(grasp)
                suitable_grasp_cost_list.append(cost)
        suitable_grasp_list_sequence.append(suitable_grasp_list)
        suitable_grasp_cost_list_sequence.append(suitable_grasp_cost_list)
    return suitable_grasp_list_sequence, suitable_grasp_cost_list_sequence


# feasible_fcp_set = feasible_finger_pairs([[1,0.7], [1,0], [2.5,0], [2.5,0.7]])
# object_pose_trajectory_plus_ini = [[[1,0.7], [1,0], [2.5,0], [2.5,0.7]], [[5.551115123125783e-17, 0.7], [5.551115123125783e-17, 0.0], [1.4999999999999998, 0.0], [1.4999999999999998, 0.7]], [[5.551115123125783e-17, 0.6062177826491071], [0.3499999999999999, 0.0], [1.6490381056766577, 0.7499999999999997], [1.2990381056766578, 1.3562177826491069]], [[0.20000000000000007, 0.6062177826491071], [0.5499999999999999, 0.0], [1.8490381056766576, 0.7499999999999997], [1.4990381056766577, 1.3562177826491069]], [[0.05502525316941681, 0.49497474683058335], [0.5499999999999999, 0.0], [1.6106601717798212, 1.0606601717798207], [1.115685424949238, 1.5556349186104044]], [[1.0, 0.4950000000000001], [1.495, 0.0], [2.556, 1.06], [2.06, 1.556]], [[1, 1.495], [1.495, 1], [2.556, 2.06], [2.06, 2.556]]]
# environment = [[0,0.75], [0,0], [3,0], [3,0.75]]
# initial_object_vertex_position = [[1,0.7], [1,0], [2.5,0], [2.5,0.7]]
# initial_CoM_position = [1.75, 0.35]
# feasible_fcp_set_list, _0 = feasible_pairs_per_pose(feasible_fcp_set, object_pose_trajectory_plus_ini, environment)
# action_sequence = ['Push', 'Tilting-slide', 'Push', 'Tip', 'Push', 'Move-in-air']
# action_parameter_sequence = [[[-1.0, 0.0], 1.0], [['V1E3', 'V2E2', 'double_contact'], 30], [[1.0, 0.0], 0.2], [[0.5499999999999999, 0.0], 'CCW', 14.999999999999996], [[1.0, 0.0], 0.9450000000000002], [[0, 1], 1.0]]
# suitable_fcp_list_sequence, _1 = suitable_pairs_per_action(action_sequence, action_parameter_sequence, object_pose_trajectory_plus_ini, feasible_fcp_set_list, initial_object_vertex_position, initial_CoM_position, environment)

# for i in range(len(feasible_fcp_set_list)):
# for j in range(len(suitable_fcp_list_sequence)):


def gripper_pose_map_moveobject(
    action_sequence,
    action_parameter_sequence,
    object_pose_trajectory_plus_ini,
    suitable_fcp_list_sequence,
    profile_environment,
):
    gripper_pose_map_moveobject_link_set = []
    environment_line = LineString(profile_environment)
    for i in range(len(action_sequence)):
        object_pose_trajectory_plus_ini_i_contract = Polygon(
            object_pose_trajectory_plus_ini[i]
        ).buffer(-0.005)
        for j in range(len(suitable_fcp_list_sequence[i])):
            gripper_pose_set_begin = gripper_pose_for_pair(
                object_pose_trajectory_plus_ini[i],
                object_pose_trajectory_plus_ini_i_contract,
                suitable_fcp_list_sequence[i][j][0],
                suitable_fcp_list_sequence[i][j][1],
                object_pose_trajectory_plus_ini[0],
                profile_environment,
            )
            for k in range(len(gripper_pose_set_begin)):
                action_gripper_pose_trajectory = gripper_trajectory_moveobject(
                    object_pose_trajectory_plus_ini[i],
                    gripper_pose_set_begin[k],
                    action_sequence[i],
                    action_parameter_sequence[i],
                    profile_environment,
                )
                for l in range(len(action_gripper_pose_trajectory)):
                    _0, _1, gripper_profile0 = gripper_profile(
                        action_gripper_pose_trajectory[l]
                    )
                    if gripper_profile0.distance(environment_line) < 0.01:
                        break
                else:
                    gripper_pose_map_moveobject_link_set.append(
                        [
                            [i, gripper_pose_set_begin[k]],
                            [i + 1, action_gripper_pose_trajectory[-1]],
                            0.1,
                            action_sequence[i],
                            action_parameter_sequence[i],
                        ]
                    )
    return gripper_pose_map_moveobject_link_set


# above not need changed


def _poses_close_enough(pose_a, pose_b):
    """0.015/0.015/0.01/1 plus-orientation match used by the adjust search."""
    return (
        abs(pose_a[0] - pose_b[0]) < 0.015
        and abs(pose_a[1] - pose_b[1]) < 0.015
        and abs(pose_a[2] - pose_b[2]) < 0.01
        and abs(pose_a[3] - pose_b[3]) < 1
        and pose_a[4] == pose_b[4]
    )


def _adjust_link(i, from_pose, to_pose, cost, action_parameter):
    """One adjust-grasp graph link."""
    return [[i, from_pose], [i, to_pose], cost, action_parameter]


def _moveobject_poses_at(
    gripper_pose_map_moveobject_link_set,
    links_by_end,
    feasible_gripper_pose_set_list,
    i,
):
    """Move-object end poses at pose index ``i``."""
    if i == 0:
        return feasible_gripper_pose_set_list[i]
    return [
        gripper_pose_map_moveobject_link_set[k][1][1] for k in links_by_end.get(i, [])
    ]


def _moveobject_start_poses(gripper_pose_map_moveobject_link_set, links_by_start, i):
    """Move-object start poses at pose index ``i``."""
    return [
        gripper_pose_map_moveobject_link_set[k][0][1] for k in links_by_start.get(i, [])
    ]


def _reachable_now(
    gripper_pose_reachable_last_i,
    gripper_pose_map_moveobject_link_set,
    links_by_start,
    i,
):
    """Move-object end poses at ``i`` reached from ``i-1`` (empty for i == 0)."""
    reachable_current_i = []
    if i >= 1:
        for item0 in gripper_pose_reachable_last_i:
            for k in links_by_start.get(i - 1, []):
                item1 = gripper_pose_map_moveobject_link_set[k]
                if item1[0][1] == item0 and item1[1][0] == i:
                    reachable_current_i.append(item1[1][1])
    return reachable_current_i


def _initial_grasp_can_move(
    ini_gripper_pose, initial_pose, current_CoM, profile_environment
):
    """Whether the initial grasp may move freely (MoveGripper stability)."""
    ini_F1, ini_F2, ini_gripper_profile = gripper_profile(ini_gripper_pose)
    ini_F1_link = ini_gripper_profile.geoms[0]
    ini_F2_link = ini_gripper_profile.geoms[1]
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        type2_finger_contacts(initial_pose, ini_F1, ini_F2, ini_F1_link, ini_F2_link)
    )
    return (
        is_adjust_action_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            "MoveGripper",
        )
        == True
    )


def _links_for_target_items(
    i,
    end_pose,
    target_gripper_pose_set,
    feasible_gripper_pose_set_i,
    start_poses,
    links,
    reachable,
    subset,
):
    """Match reached target poses against the feasible set and start poses."""
    for item in target_gripper_pose_set:
        for feasible_gripper_pose in feasible_gripper_pose_set_i:
            if _poses_close_enough(item[0], feasible_gripper_pose):
                links.append(
                    _adjust_link(i, end_pose, feasible_gripper_pose, item[1], item[2])
                )
                subset.append(feasible_gripper_pose)
        for feasible_gripper_pose in start_poses:
            if _poses_close_enough(item[0], feasible_gripper_pose):
                links.append(
                    _adjust_link(i, end_pose, feasible_gripper_pose, item[1], item[2])
                )
                reachable.append(feasible_gripper_pose)
    return links, reachable, subset


def _links_for_end_pose(
    i,
    end_pose,
    start_poses,
    reachable_current_i,
    environment_contacts,
    object_pose_i,
    current_CoM,
    environment,
    ini_vertex_position,
    ini_CoM_position,
    feasible_gripper_pose_set_i,
):
    """Adjust links from one move-object end pose.

    Returns ``(links, reachable_poses, subset_poses)``.
    """
    links = []
    reachable = []
    subset = []
    if i >= 1 and end_pose not in reachable_current_i:
        return links, reachable, subset
    for feasible_gripper_pose in start_poses:
        if _poses_close_enough(end_pose, feasible_gripper_pose):
            links.append(
                _adjust_link(
                    i,
                    end_pose,
                    feasible_gripper_pose,
                    0.00001,
                    ["MoveGripper", feasible_gripper_pose],
                )
            )
            reachable.append(feasible_gripper_pose)
    current_F1, current_F2, current_gripper_profile = gripper_profile(end_pose)
    current_F1_link = current_gripper_profile.geoms[0]
    current_F2_link = current_gripper_profile.geoms[1]
    finger_contacts = type2_finger_contacts(
        object_pose_i, current_F1, current_F2, current_F1_link, current_F2_link
    )
    contact_index = environment_contacts[0] + finger_contacts[0]
    contact_list = environment_contacts[1] + finger_contacts[1]
    contact_normal_list = environment_contacts[2] + finger_contacts[2]
    contact_local_tangent_list = environment_contacts[3] + finger_contacts[3]
    feasible_action_list = feasible_adjust_actions(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
    )
    for action in feasible_action_list:
        if action == "MoveGripper":
            for feasible_gripper_pose in start_poses:
                links.append(
                    _adjust_link(
                        i,
                        end_pose,
                        feasible_gripper_pose,
                        0.005,
                        ["MoveGripper", feasible_gripper_pose],
                    )
                )
                reachable.append(feasible_gripper_pose)
            break
        target_gripper_pose_set = gripper_poses_after_action(
            object_pose_i,
            end_pose,
            action,
            environment,
            ini_vertex_position,
            ini_CoM_position,
            accuracy=0.01,
        )
        links, reachable, subset = _links_for_target_items(
            i,
            end_pose,
            target_gripper_pose_set,
            feasible_gripper_pose_set_i,
            start_poses,
            links,
            reachable,
            subset,
        )
    return links, reachable, subset


def _links_for_subset_pose(
    i,
    subset_pose,
    start_poses,
    environment_contacts,
    object_pose_i,
    current_CoM,
    environment,
    ini_vertex_position,
    ini_CoM_position,
):
    """Adjust links from one already-reached feasible grasp pose."""
    links = []
    current_F1, current_F2, current_gripper_profile = gripper_profile(subset_pose)
    current_F1_link = current_gripper_profile.geoms[0]
    current_F2_link = current_gripper_profile.geoms[1]
    finger_contacts = type2_finger_contacts(
        object_pose_i, current_F1, current_F2, current_F1_link, current_F2_link
    )
    contact_index = environment_contacts[0] + finger_contacts[0]
    contact_list = environment_contacts[1] + finger_contacts[1]
    contact_normal_list = environment_contacts[2] + finger_contacts[2]
    contact_local_tangent_list = environment_contacts[3] + finger_contacts[3]
    feasible_action_list = feasible_adjust_actions(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
    )
    for action in feasible_action_list:
        target_gripper_pose_set = gripper_poses_after_action(
            object_pose_i,
            subset_pose,
            action,
            environment,
            ini_vertex_position,
            ini_CoM_position,
            accuracy=0.01,
        )
        for item in target_gripper_pose_set:
            for feasible_gripper_pose in start_poses:
                if _poses_close_enough(item[0], feasible_gripper_pose):
                    links.append(
                        _adjust_link(
                            i, subset_pose, feasible_gripper_pose, item[1], item[2]
                        )
                    )
    return links


def _expand_adjustgrasp_links(
    i,
    object_pose_trajectory_plus_ini,
    current_CoM,
    environment,
    ini_vertex_position,
    ini_CoM_position,
    start_poses,
    end_poses,
    feasible_gripper_pose_set_i,
    links_by_start,
    moveobject_links,
    gripper_pose_reachable_last_i,
):
    """Expand adjust links for a non-initial, non-final object pose.

    Returns ``(links, reachable_poses, subset_poses)``.
    """
    environment_contacts = contact_points_and_normal(
        object_pose_trajectory_plus_ini[i], None, None, environment
    )
    reachable_current_i = _reachable_now(
        gripper_pose_reachable_last_i, moveobject_links, links_by_start, i
    )
    links = []
    reachable = []
    subset = []
    for j in range(len(end_poses)):
        new_links, new_reachable, new_subset = _links_for_end_pose(
            i,
            end_poses[j],
            start_poses,
            reachable_current_i,
            environment_contacts,
            object_pose_trajectory_plus_ini[i],
            current_CoM,
            environment,
            ini_vertex_position,
            ini_CoM_position,
            feasible_gripper_pose_set_i,
        )
        links.extend(new_links)
        reachable.extend(new_reachable)
        subset.extend(new_subset)
    for j in range(len(subset)):
        links.extend(
            _links_for_subset_pose(
                i,
                subset[j],
                start_poses,
                environment_contacts,
                object_pose_trajectory_plus_ini[i],
                current_CoM,
                environment,
                ini_vertex_position,
                ini_CoM_position,
            )
        )
    return links, reachable, subset


def gripper_pose_map_adjustgrasp(
    object_pose_trajectory_plus_ini,
    feasible_fcp_set_list,
    feasible_gripper_pose_set_list,
    gripper_pose_map_moveobject_link_set,
    ini_gripper_pose,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
):
    """Adjust-grasp links between gripper poses at every object pose."""
    gripper_pose_map_adjustgrasp_link_set = []
    links_by_end = dict()
    links_by_start = dict()
    for k in range(len(gripper_pose_map_moveobject_link_set)):
        links_by_end.setdefault(
            gripper_pose_map_moveobject_link_set[k][1][0], []
        ).append(k)
        links_by_start.setdefault(
            gripper_pose_map_moveobject_link_set[k][0][0], []
        ).append(k)
    gripper_pose_reachable_i = []
    for i in range(len(object_pose_trajectory_plus_ini)):
        print("i", i)
        current_CoM = track_current_com(
            ini_vertex_position, object_pose_trajectory_plus_ini[i], ini_CoM_position
        )
        moveobj_link_end_equal_i_gripper_pose = _moveobject_poses_at(
            gripper_pose_map_moveobject_link_set,
            links_by_end,
            feasible_gripper_pose_set_list,
            i,
        )
        moveobj_link_start_equal_i_gripper_pose = _moveobject_start_poses(
            gripper_pose_map_moveobject_link_set, links_by_start, i
        )
        if (
            i == 0
            and ini_gripper_pose is not None
            and _initial_grasp_can_move(
                ini_gripper_pose,
                object_pose_trajectory_plus_ini[0],
                current_CoM,
                profile_environment,
            )
        ):
            for feasible_gripper_pose in moveobj_link_start_equal_i_gripper_pose:
                gripper_pose_map_adjustgrasp_link_set.append(
                    _adjust_link(
                        i,
                        ini_gripper_pose,
                        feasible_gripper_pose,
                        0.005,
                        ["MoveGripper", feasible_gripper_pose],
                    )
                )
            gripper_pose_reachable_i = moveobj_link_start_equal_i_gripper_pose
            continue
        if i == len(object_pose_trajectory_plus_ini) - 1:
            continue
        new_links, gripper_pose_reachable_i, _subset = _expand_adjustgrasp_links(
            i,
            object_pose_trajectory_plus_ini,
            current_CoM,
            profile_environment,
            ini_vertex_position,
            ini_CoM_position,
            moveobj_link_start_equal_i_gripper_pose,
            moveobj_link_end_equal_i_gripper_pose,
            feasible_gripper_pose_set_list[i],
            links_by_start,
            gripper_pose_map_moveobject_link_set,
            gripper_pose_reachable_i,
        )
        gripper_pose_map_adjustgrasp_link_set.extend(new_links)
    achievable_index = 0
    for link in gripper_pose_map_adjustgrasp_link_set:
        if link[1][0] > achievable_index:
            achievable_index = link[1][0]
    if achievable_index != len(object_pose_trajectory_plus_ini) - 2:
        print(achievable_index, len(object_pose_trajectory_plus_ini) - 2)
        return []
    return gripper_pose_map_adjustgrasp_link_set


def _snap_initial_gripper_pose(
    ini_gripper_pose,
    object_pose_trajectory_plus_ini,
    feasible_fcp_set_list,
    initial_CoM_position,
    profile_environment,
):
    """Snap the initial pose to a discrete feasible one (False when invalid)."""
    ini_F1, ini_F2, _ini_profile = gripper_profile(ini_gripper_pose)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(
            object_pose_trajectory_plus_ini[0], ini_F1, ini_F2, profile_environment
        )
    )
    if (
        is_adjust_action_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            initial_CoM_position,
            "MoveGripper",
            ini_F1,
            ini_F2,
        )
        == True
    ):
        return ini_gripper_pose
    ini_feasible_gripper_pose_subset = []
    object_pose_contract = Polygon(object_pose_trajectory_plus_ini[0]).buffer(-0.005)
    for j in range(len(feasible_fcp_set_list[0])):
        ini_feasible_gripper_pose_subset += gripper_pose_for_pair(
            object_pose_trajectory_plus_ini[0],
            object_pose_contract,
            feasible_fcp_set_list[0][j][0],
            feasible_fcp_set_list[0][j][1],
            object_pose_trajectory_plus_ini[0],
            profile_environment,
        )
    for discrete_gripper_pose in ini_feasible_gripper_pose_subset:
        if (
            abs(ini_gripper_pose[0] - discrete_gripper_pose[0]) < 0.015
            and abs(ini_gripper_pose[1] - discrete_gripper_pose[1]) < 0.015
            and abs(ini_gripper_pose[2] - discrete_gripper_pose[2]) < 0.01
            and abs(ini_gripper_pose[3] - discrete_gripper_pose[3]) < 1
        ):
            return discrete_gripper_pose
    print("Error! Initial gripper pose not valid!")
    return False


def _reconstruct_gripper_path(
    initial_node, final_node, parent_node, action_parameter_from_parent_to_current
):
    """Backtrack the A* parent chain into nodes and action parameters."""
    action_and_parameter_sequence = []
    gripper_trajectory_node_sequence = []
    while final_node != initial_node:
        action_and_parameter_sequence.append(
            action_parameter_from_parent_to_current[final_node]
        )
        gripper_trajectory_node_sequence.append(final_node)
        final_node = parent_node[final_node]
    gripper_trajectory_node_sequence.append(initial_node)
    return gripper_trajectory_node_sequence[::-1], action_and_parameter_sequence[::-1]


def _search_gripper_graph(initial_node, total_obj_pose_num, map_link_set):
    """A* main loop.

    Returns ``(final_node, parent_node, action_parameter_map)`` or
    ``(None, None, None)`` when no path exists.
    """
    OPEN = {initial_node}
    CLOSED = set()
    past_cost = dict()
    past_cost[initial_node] = 0
    parent_node = dict()
    action_parameter_from_parent_to_current = dict()
    links_by_start_index = dict()
    for link in map_link_set:
        links_by_start_index.setdefault(link[0][0], []).append(link)
    while OPEN != set():
        open_nodes = list(OPEN)
        min_past_cost = past_cost[open_nodes[0]] + (
            total_obj_pose_num - open_nodes[0][0]
        )
        first_node = open_nodes[0]
        for node in open_nodes:
            if past_cost[node] + (total_obj_pose_num - node[0]) < min_past_cost:
                min_past_cost = past_cost[node] + (total_obj_pose_num - node[0])
                first_node = node
        print(first_node)
        OPEN.remove(first_node)
        CLOSED.add(first_node)
        if first_node[0] == total_obj_pose_num - 1:
            return first_node, parent_node, action_parameter_from_parent_to_current
        for link in links_by_start_index.get(first_node[0], []):
            _relax_gripper_link(
                link,
                first_node,
                CLOSED,
                past_cost,
                parent_node,
                action_parameter_from_parent_to_current,
                OPEN,
            )
    print("Error! There is no feasible path.")
    return None, None, None


def _link_matches_node(link, first_node):
    """Whether an outgoing link starts at ``first_node`` (tolerance pose match)."""
    return (
        abs(link[0][1][0] - first_node[1][0]) < 0.01
        and abs(link[0][1][1] - first_node[1][1]) < 0.01
        and abs(link[0][1][2] - first_node[1][2]) < 0.01
        and abs(link[0][1][3] - first_node[1][3]) < 1
    )


def _relax_gripper_link(
    link,
    first_node,
    CLOSED,
    past_cost,
    parent_node,
    action_parameter_from_parent_to_current,
    OPEN,
):
    """Relax one outgoing link of the expanded node."""
    if tuple(link[1]) in CLOSED or not _link_matches_node(link, first_node):
        return
    tentative_past_cost = past_cost[first_node] + link[2]
    if (
        tuple(link[1]) not in past_cost
        or tentative_past_cost < past_cost[tuple(link[1])]
    ):
        past_cost[tuple(link[1])] = tentative_past_cost
        parent_node[tuple(link[1])] = first_node
        if link[1][0] != link[0][0]:
            action_parameter_from_parent_to_current[tuple(link[1])] = [
                "MoveObject",
                link[3],
                link[4],
            ]
        else:
            action_parameter_from_parent_to_current[tuple(link[1])] = [
                "AdjustGrasp",
                link[3],
            ]
        OPEN.add(tuple(link[1]))


def search_action_path(
    ini_gripper_pose,
    gripper_pose_map_moveobject_link_set,
    gripper_pose_map_adjustgrasp_link_set,
    object_pose_trajectory_plus_ini,
    feasible_fcp_set_list,
    initial_CoM_position,
    profile_environment,
):
    """A* search over the gripper-pose graph for the cheapest action path."""
    total_obj_pose_num = len(object_pose_trajectory_plus_ini)
    map_link_set = (
        gripper_pose_map_moveobject_link_set + gripper_pose_map_adjustgrasp_link_set
    )
    snapped_pose = _snap_initial_gripper_pose(
        ini_gripper_pose,
        object_pose_trajectory_plus_ini,
        feasible_fcp_set_list,
        initial_CoM_position,
        profile_environment,
    )
    if snapped_pose == False:
        return False
    initial_node = (0, snapped_pose)
    final_node, parent_node, action_parameter_from_parent_to_current = (
        _search_gripper_graph(initial_node, total_obj_pose_num, map_link_set)
    )
    if final_node is None:
        return False
    return _reconstruct_gripper_path(
        initial_node, final_node, parent_node, action_parameter_from_parent_to_current
    )


# the following need changed


def feasible_adjust_actions(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    F1_contact_point=None,
    F2_contact_point=None,
):
    feasible_action_list = []
    for action in [
        "MoveGripper",
        "PivotF1CW",
        "PivotF1CCW",
        "PivotF2CW",
        "PivotF2CCW",
        "Pivot+Flip+Pivot_F1CW",
        "Pivot+Flip+Pivot_F1CCW",
        "Pivot+Flip+Pivot_F2CW",
        "Pivot+Flip+Pivot_F2CCW",
        "Slide+PivotF1CW",
        "Slide+PivotF1CCW",
        "Slide-PivotF1CW",
        "Slide-PivotF1CCW",
        "Slide+PivotF2CW",
        "Slide+PivotF2CCW",
        "Slide-PivotF2CW",
        "Slide-PivotF2CCW",
        "Slide+PivotF1CWClose",
        "Slide+PivotF1CCWClose",
        "Slide-PivotF1CWClose",
        "Slide-PivotF1CCWClose",
        "Slide+PivotF2CWClose",
        "Slide+PivotF2CCWClose",
        "Slide-PivotF2CWClose",
        "Slide-PivotF2CCWClose",
    ]:
        if (
            is_adjust_action_feasible(
                contact_index,
                contact_list,
                contact_normal_list,
                contact_local_tangent_list,
                current_CoM,
                action,
                F1_contact_point,
                F2_contact_point,
            )
            == True
        ):
            feasible_action_list.append(action)
    return feasible_action_list


# done

# only consider stability


def _environment_contact_triples(contact_index, contact_list, contact_normal_list):
    """The (label, point, normal) triples of environment contacts, in order."""
    labels = []
    points = []
    normals = []
    for i in range(len(contact_index)):
        if contact_index[i].startswith("E"):
            labels.append(contact_index[i])
            points.append(contact_list[i])
            normals.append(contact_normal_list[i])
    return labels, points, normals


def _classify_contact_mode(
    velocity, contact_normal_entry, stationary_threshold, multi_normal_unset=False
):
    """R / S- / S+ / B / None mode of one environment contact for a velocity.

    Original branch semantics preserved exactly:

    * slow contact (norm below ``stationary_threshold``) -> 'R';
    * single normal perpendicular to the velocity -> 'S-' / 'S+';
    * single normal otherwise -> 'B';
    * several normals:
      - tip branch (``multi_normal_unset=False``): its for-else had no break,
        so the else unconditionally overwrote any match with 'B';
      - push/tilt branches (``multi_normal_unset=True``): no else clause, so a
        match yields 'S-' / 'S+' and no match leaves the mode unset (None),
        meaning the contact contributes nothing to the stability matrix.
    """
    if abs(sqrt(velocity[0] ** 2 + velocity[1] ** 2)) < stationary_threshold:
        return "R"
    if len((np.array(contact_normal_entry)).shape) == 1:
        if abs(np.dot(velocity, contact_normal_entry)) < 0.00001:
            if np.cross(velocity, contact_normal_entry) > 0:
                return "S-"
            return "S+"
        return "B"
    if multi_normal_unset:
        for j in contact_normal_entry:
            if abs(np.dot(velocity, j)) < 0.00001:
                return "S-" if np.cross(velocity, j) > 0 else "S+"
        return None
    return "B"


def _swap_finger_labels(
    contact_index, contact_list, current_F1_position, current_F2_position
):
    """Relabel finger contacts sitting on the other finger's position.

    Mutates ``contact_index`` exactly like the original implementation."""
    temp_contact_index = contact_index[:]
    if (
        current_F2_position is not None
        and "F1" in temp_contact_index
        and Point(contact_list[temp_contact_index.index("F1")]).distance(
            Point(current_F2_position)
        )
        < 0.01
    ):
        contact_index[temp_contact_index.index("F1")] = "F2"
    if (
        current_F1_position is not None
        and "F2" in temp_contact_index
        and Point(contact_list[temp_contact_index.index("F2")]).distance(
            Point(current_F1_position)
        )
        < 0.01
    ):
        contact_index[temp_contact_index.index("F2")] = "F1"
    return contact_index


def _stable_with_finger_modes(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    finger_modes,
    contact_index_E,
):
    """Stability of the contact set under per-finger modes plus rolling env."""
    contact_mode = dict(finger_modes, **dict.fromkeys(contact_index_E, "R"))
    return (
        check_stability(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            contact_mode,
        )[0]
        == True
    )


def _single_finger_adjust_feasible(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    action,
    contact_index_E,
):
    """Stability checks for exactly one contacting finger."""
    finger_tag = "F1" if "F1" in contact_index else "F2"
    supported_modes = (
        (action == "MoveGripper", "B"),
        (
            action
            in (
                "PivotF1CW",
                "PivotF1CCW",
                "Pivot+Flip+Pivot_F1CCW",
                "Pivot+Flip+Pivot_F1CW",
            )
            if finger_tag == "F1"
            else action
            in (
                "PivotF2CW",
                "PivotF2CCW",
                "Pivot+Flip+Pivot_F2CCW",
                "Pivot+Flip+Pivot_F2CW",
            ),
            "R",
        ),
        (
            action
            in (
                "Slide+PivotF1CW",
                "Slide+PivotF1CCW",
                "Slide+PivotF1CWClose",
                "Slide+PivotF1CCWClose",
            )
            if finger_tag == "F1"
            else action
            in (
                "Slide+PivotF2CW",
                "Slide+PivotF2CCW",
                "Slide+PivotF2CWClose",
                "Slide+PivotF2CCWClose",
            ),
            "S+",
        ),
        (
            action
            in (
                "Slide-PivotF1CW",
                "Slide-PivotF1CCW",
                "Slide-PivotF1CWClose",
                "Slide-PivotF1CCWClose",
            )
            if finger_tag == "F1"
            else action
            in (
                "Slide-PivotF2CW",
                "Slide-PivotF2CCW",
                "Slide-PivotF2CWClose",
                "Slide-PivotF2CCWClose",
            ),
            "S-",
        ),
    )
    for supported, finger_mode in supported_modes:
        if supported and _stable_with_finger_modes(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            {finger_tag: finger_mode},
            contact_index_E,
        ):
            return True
    return False


def _two_finger_slide_feasible(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    action,
    contact_index_E,
):
    """Two-finger slide stability gated by the upward normal of the sliding finger."""
    F1_contact_normal = contact_normal_list[contact_index.index("F1")]
    F2_contact_normal = contact_normal_list[contact_index.index("F2")]
    slide_pivot_modes = (
        (
            (
                "Slide+PivotF1CW",
                "Slide+PivotF1CCW",
                "Slide+PivotF1CWClose",
                "Slide+PivotF1CCWClose",
            ),
            "F1",
            "S+",
            {"F1": "S+", "F2": "B"},
        ),
        (
            (
                "Slide-PivotF1CW",
                "Slide-PivotF1CCW",
                "Slide-PivotF1CWClose",
                "Slide-PivotF1CCWClose",
            ),
            "F1",
            "S-",
            {"F1": "S-", "F2": "B"},
        ),
        (
            (
                "Slide+PivotF2CW",
                "Slide+PivotF2CCW",
                "Slide+PivotF2CWClose",
                "Slide+PivotF2CCWClose",
            ),
            "F2",
            "S+",
            {"F1": "B", "F2": "S+"},
        ),
        (
            (
                "Slide-PivotF2CW",
                "Slide-PivotF2CCW",
                "Slide-PivotF2CWClose",
                "Slide-PivotF2CCWClose",
            ),
            "F2",
            "S-",
            {"F1": "B", "F2": "S-"},
        ),
    )
    for group, finger_tag, finger_mode, finger_modes in slide_pivot_modes:
        if (
            action in group
            and contact_normal_list[contact_index.index(finger_tag)][1] > 0
        ):
            if _stable_with_finger_modes(
                contact_index,
                contact_list,
                contact_normal_list,
                contact_local_tangent_list,
                current_CoM,
                finger_modes,
                contact_index_E,
            ):
                return True
    return False


def _two_finger_adjust_feasible(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    action,
    contact_index_E,
):
    """Stability checks for exactly two contacting fingers.

    The original used independent ``if`` statements here (behaviourally
    equivalent to ``elif`` since the action groups are disjoint); preserved.
    """
    if action == "MoveGripper" and _stable_with_finger_modes(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        {"F1": "B", "F2": "B"},
        contact_index_E,
    ):
        return True
    if action in (
        "PivotF1CW",
        "PivotF1CCW",
        "Pivot+Flip+Pivot_F1CCW",
        "Pivot+Flip+Pivot_F1CW",
    ) and _stable_with_finger_modes(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        {"F1": "R", "F2": "B"},
        contact_index_E,
    ):
        return True
    if action in (
        "PivotF2CW",
        "PivotF2CCW",
        "Pivot+Flip+Pivot_F2CCW",
        "Pivot+Flip+Pivot_F2CW",
    ) and _stable_with_finger_modes(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        {"F1": "B", "F2": "R"},
        contact_index_E,
    ):
        return True
    if action in (
        "Slide+PivotF1CW",
        "Slide+PivotF1CCW",
        "Slide-PivotF1CW",
        "Slide-PivotF1CCW",
        "Slide+PivotF2CW",
        "Slide+PivotF2CCW",
        "Slide-PivotF2CW",
        "Slide-PivotF2CCW",
        "Slide+PivotF1CWClose",
        "Slide+PivotF1CCWClose",
        "Slide-PivotF1CWClose",
        "Slide-PivotF1CCWClose",
        "Slide+PivotF2CWClose",
        "Slide+PivotF2CCWClose",
        "Slide-PivotF2CWClose",
        "Slide-PivotF2CCWClose",
    ):
        return _two_finger_slide_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            action,
            contact_index_E,
        )
    return False


def is_adjust_action_feasible(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    action,
    F1_contact_point=None,
    F2_contact_point=None,
):
    """Whether an adjust action keeps the object stable in this contact set."""
    contact_index = _swap_finger_labels(
        contact_index, contact_list, F1_contact_point, F2_contact_point
    )
    contact_index_E = []
    for i in range(len(contact_index)):
        if contact_index[i].startswith("E"):
            contact_index_E.append(contact_index[i])
    finger_number = len(contact_index) - len(contact_index_E)
    if finger_number == 0:
        return action == "MoveGripper"
    if finger_number == 1:
        return _single_finger_adjust_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            action,
            contact_index_E,
        )
    return _two_finger_adjust_feasible(
        contact_index,
        contact_list,
        contact_normal_list,
        contact_local_tangent_list,
        current_CoM,
        action,
        contact_index_E,
    )


# done


def _circle_boundary_points(pole_point, moving_point, vertex_ring):
    """Boundary points where the moving finger's circle meets the object ring,
    excluding points closer than 0.02 to the current moving point."""
    finger_span = LineString([pole_point, moving_point]).length
    intersection_circle_object = (
        Point(pole_point).buffer(finger_span).boundary.intersection(vertex_ring)
    )
    circle_points = [
        list(point.coords[0]) for point in intersection_circle_object.geoms
    ]
    circle_points_copy = circle_points[:]
    for point in circle_points_copy:
        if Point(point).distance(Point(moving_point)) < 0.02:
            circle_points.remove(point)
    return circle_points


def _pivot_rotation_choice(
    circle_points, pole_point, moving_point, current_angle, direction
):
    """Rotation target angle/point plus the sweep step/padding for a direction."""
    if direction == "CCW":
        target_rotation_angle_set = [
            (inclination_angle(pole_point, point) - current_angle) % (2 * pi)
            for point in circle_points
        ]
        target_rotation_angle = min(target_rotation_angle_set)
        return (
            target_rotation_angle,
            circle_points[target_rotation_angle_set.index(target_rotation_angle)],
            1 * pi / 180,
            0.2 * pi / 180,
        )
    target_rotation_angle_set = [
        (inclination_angle(pole_point, point) - current_angle) % (-2 * pi)
        for point in circle_points
    ]
    target_rotation_angle = max(target_rotation_angle_set)
    return (
        target_rotation_angle,
        circle_points[target_rotation_angle_set.index(target_rotation_angle)],
        -1 * pi / 180,
        -0.2 * pi / 180,
    )


def _rotated_profile_sweep(
    gripper_profile, pivot_point, rotation_step, stop_padding, target_rotation_angle
):
    """Sweep the gripper profile around ``pivot_point`` up to the target angle."""
    return MultiLineString(
        list(
            chain(
                *[
                    rotate(
                        gripper_profile, angle, origin=pivot_point, use_radians=True
                    ).geoms
                    for angle in np.arange(
                        rotation_step,
                        target_rotation_angle - stop_padding,
                        rotation_step,
                    )
                ]
            )
        )
    )


def _pivot_finger_blocked(object_polygon, action, F1_point, F2_point):
    """Whether a 1-degree swing of the moving finger would leave the object."""
    swing_finger = F2_point if "F1" in action else F1_point
    swing_pole = F1_point if "F1" in action else F2_point
    swing_sign = 1 if "CCW" in action else -1
    swing_point = point_position_after_rotation(swing_finger, swing_pole, swing_sign)
    return object_polygon.distance(Point(swing_point)) == 0


def _snap_slide_finger(
    action,
    current_F1,
    current_F2,
    current_vertex_position,
    object_edges,
    vertex_number,
    temp_contact_index,
    temp_contact_normal_list,
):
    """Project the sliding finger onto its nearest edge; orient the direction.

    Returns ``(snapped_F1, snapped_F2, slide_direction)``.
    """
    finger = current_F1 if "F1" in action else current_F2
    finger_tag = "F1" if "F1" in action else "F2"
    min_distance = float("inf")
    contact_edge = None
    for i in range(vertex_number):
        if Point(finger).distance(object_edges[i]) < min_distance:
            contact_edge = [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
            min_distance = Point(finger).distance(object_edges[i])
    snapped_finger = foot_of_perpendicular(contact_edge[0], contact_edge[1], finger)
    contact_edge_length = LineString(contact_edge).length
    slide_direction = [
        (contact_edge[1][0] - contact_edge[0][0]) / contact_edge_length,
        (contact_edge[1][1] - contact_edge[0][1]) / contact_edge_length,
    ]
    finger_normal = temp_contact_normal_list[temp_contact_index.index(finger_tag)]
    slide_sign = "+" if "+" in action else "-"
    if slide_sign == "+" and np.cross(finger_normal, slide_direction) > 0:
        slide_direction = [-slide_direction[0], -slide_direction[1]]
    elif slide_sign == "-" and np.cross(finger_normal, slide_direction) < 0:
        slide_direction = [-slide_direction[0], -slide_direction[1]]
    if "F1" in action:
        return snapped_finger, current_F2, slide_direction
    return current_F1, snapped_finger, slide_direction


def _drop_finger_contacts(
    temp_contact_index,
    temp_contact_list,
    temp_contact_normal_list,
    temp_contact_local_tangent_list,
):
    """Remove both finger entries from the contact quadruple."""
    temp0_contact_index = temp_contact_index[:]
    temp0_contact_list = temp_contact_list[:]
    temp0_contact_normal_list = temp_contact_normal_list[:]
    temp0_contact_local_tangent_list = temp_contact_local_tangent_list[:]
    for i in range(len(temp0_contact_index)):
        if temp0_contact_index[i] == "F1" or temp0_contact_index[i] == "F2":
            temp_contact_index.remove(temp0_contact_index[i])
            temp_contact_list.remove(temp0_contact_list[i])
            temp_contact_normal_list.remove(temp0_contact_normal_list[i])
            temp_contact_local_tangent_list.remove(temp0_contact_local_tangent_list[i])
    return (
        temp_contact_index,
        temp_contact_list,
        temp_contact_normal_list,
        temp_contact_local_tangent_list,
    )


def _slide_limit(
    current_vertex_position,
    current_F1,
    current_F2,
    slide_direction,
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    action,
    ini_vertex_position,
    ini_CoM_position,
):
    """Binary-search the largest slide distance keeping the grasp stable."""
    max_sliding_distance = 1.6
    min_sliding_distance = 0
    i = 0
    while i < 5:
        target_F1 = [
            current_F1[0] + max_sliding_distance * slide_direction[0],
            current_F1[1] + max_sliding_distance * slide_direction[1],
        ]
        target_F2 = [
            current_F2[0] + max_sliding_distance * slide_direction[0],
            current_F2[1] + max_sliding_distance * slide_direction[1],
        ]
        finger_index, finger_list, finger_normal_list, finger_tangent_list = (
            finger_contacts_only(current_vertex_position, target_F1, target_F2)
        )
        combined_index = contact_index + finger_index
        combined_list = contact_list + finger_list
        combined_normal_list = contact_normal_list + finger_normal_list
        combined_tangent_list = contact_local_tangent_list + finger_tangent_list
        current_CoM = track_current_com(
            ini_vertex_position, current_vertex_position, ini_CoM_position
        )
        if (
            is_adjust_action_feasible(
                combined_index,
                combined_list,
                combined_normal_list,
                combined_tangent_list,
                current_CoM,
                action,
                target_F1,
                target_F2,
            )
            == True
        ):
            if max_sliding_distance == 1.6:
                break
            delta_distance = max_sliding_distance - min_sliding_distance
            min_sliding_distance = max_sliding_distance
            max_sliding_distance = max_sliding_distance + delta_distance / 2
        else:
            delta_distance = max_sliding_distance - min_sliding_distance
            max_sliding_distance = min_sliding_distance + delta_distance / 2
        i += 1
    return max_sliding_distance


def _slide_setup_g2(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    profile_environment,
    object_polygon,
    object_edges,
    vertex_number,
    accuracy,
):
    """Shared slide-branch prologue.

    Returns ``(filtered_contacts, F1, F2, slide_direction)`` or ``None`` when
    the grasping finger has left the object boundary.
    """
    grasping_finger = current_F1 if "F1" in action else current_F2
    if Point(grasping_finger).distance(object_polygon) > accuracy:
        return None
    contacts = contact_points_and_normal(
        current_vertex_position, current_F1, current_F2, profile_environment
    )
    current_F1, current_F2, slide_direction = _snap_slide_finger(
        action,
        current_F1,
        current_F2,
        current_vertex_position,
        object_edges,
        vertex_number,
        contacts[0],
        contacts[2],
    )
    filtered_contacts = _drop_finger_contacts(*contacts)
    return filtered_contacts, current_F1, current_F2, slide_direction


def _pivot_gripper_poses_g2(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    current_gripper_pose,
    gripper_profile0,
    object_polygon,
    object_polygon_buffered,
    environment_line,
    vertex_ring,
    accuracy,
):
    """Rotate one finger around the other to a neighbouring boundary point."""
    pole = current_F1 if "F1" in action else current_F2
    if Point(pole).distance(object_polygon) > accuracy:
        return []
    pivot_point = Point(pole)
    rotate_direction = "CCW" if "CCW" in action else "CW"
    if _pivot_finger_blocked(object_polygon, action, current_F1, current_F2):
        return []
    moving_point = current_F2 if "F1" in action else current_F1
    if "F1" in action:
        target_F1 = current_F1
        current_angle = inclination_angle(current_F1, current_F2)
    else:
        target_F2 = current_F2
        current_angle = inclination_angle(current_F2, current_F1)
    circle_points = _circle_boundary_points(pole, moving_point, vertex_ring)
    target_rotation_angle, target_point, rotation_step, stop_padding = (
        _pivot_rotation_choice(
            circle_points, pole, moving_point, current_angle, rotate_direction
        )
    )
    if "F1" in action:
        target_F2 = target_point
    else:
        target_F1 = target_point
    effector_trajectory = _rotated_profile_sweep(
        gripper_profile0,
        pivot_point,
        rotation_step,
        stop_padding,
        target_rotation_angle,
    )
    if (
        effector_trajectory.distance(object_polygon_buffered) == 0
        or effector_trajectory.distance(environment_line) < 0.01
    ):
        return []
    cost = LineString([current_F1, current_F2]).length * abs(target_rotation_angle) + 1
    aperture = Point(target_F1).distance(Point(target_F2))
    center_position = [
        (target_F1[0] + target_F2[0]) / 2,
        (target_F1[1] + target_F2[1]) / 2,
    ]
    angle = current_gripper_pose[3] + target_rotation_angle * 180 / pi
    return [
        [
            (
                center_position[0],
                center_position[1],
                aperture,
                angle,
                current_gripper_pose[4],
            ),
            cost,
            [["rotate", pole, rotate_direction, abs(target_rotation_angle * 180 / pi)]],
        ]
    ]


def _slide_pivot_rotation_g2(
    current_vertex_position,
    action,
    pole,
    moving_point,
    rotate_direction,
    current_F1_new,
    current_F2_new,
    gripper_profile_new,
):
    """Circle/angle/trajectory for the pivoted slid grasp; None on degeneracy."""
    if "F1" in action:
        target_F1 = current_F1_new
        current_angle = inclination_angle(current_F1_new, current_F2_new)
    else:
        target_F2 = current_F2_new
        current_angle = inclination_angle(current_F2_new, current_F1_new)
    finger_span = LineString([current_F1_new, current_F2_new]).length
    intersection_circle_object = (
        Point(pole)
        .buffer(finger_span)
        .boundary.intersection(linear_ring(current_vertex_position))
    )
    try:
        circle_points = [
            list(point.coords[0]) for point in intersection_circle_object.geoms
        ]
    except Exception:
        return None
    circle_points_copy = circle_points[:]
    for point in circle_points_copy:
        if Point(point).distance(Point(moving_point)) < 0.02:
            circle_points.remove(point)
    target_rotation_angle, target_point, rotation_step, stop_padding = (
        _pivot_rotation_choice(
            circle_points, pole, moving_point, current_angle, rotate_direction
        )
    )
    effector_trajectory = _rotated_profile_sweep(
        gripper_profile_new,
        Point(pole),
        rotation_step,
        stop_padding,
        target_rotation_angle,
    )
    return target_rotation_angle, target_point, effector_trajectory


def _slide_pivot_candidate_g2(
    current_vertex_position,
    action,
    current_gripper_pose,
    object_polygon,
    object_polygon_buffered,
    environment_line,
    vertex_ring,
    current_vertex_position_contract,
    object_multi_point,
    current_F1,
    current_F2,
    slide_direction,
    sliding_length,
    accuracy,
):
    """Evaluate one slid grasp for the follow-up pivot.

    Returns ``(pose_entry_or_None, stop)`` where ``stop`` mirrors the original
    ``break`` on an infeasible slid grasp.
    """
    current_gripper_pose_new = [
        current_gripper_pose[0] + sliding_length * slide_direction[0],
        current_gripper_pose[1] + sliding_length * slide_direction[1],
        current_gripper_pose[2],
        current_gripper_pose[3],
        current_gripper_pose[4],
    ]
    current_F1_new, current_F2_new, gripper_profile_new = gripper_profile(
        current_gripper_pose_new
    )
    pole = current_F1_new if "F1" in action else current_F2_new
    pivot_point_new = Point(pole)
    rotate_direction = "CCW" if "CCW" in action else "CW"
    if (
        gripper_profile_new.distance(current_vertex_position_contract) == 0
        or gripper_profile_new.distance(environment_line) < 0.01
        or MultiPoint([current_F1_new, current_F2_new]).distance(object_multi_point)
        < 0.01
    ):
        return None, True
    if _pivot_finger_blocked(object_polygon, action, current_F1_new, current_F2_new):
        return None, False
    if "F1" in action:
        target_F1 = current_F1_new
    else:
        target_F2 = current_F2_new
    moving_point = current_F2_new if "F1" in action else current_F1_new
    rotation = _slide_pivot_rotation_g2(
        current_vertex_position,
        action,
        pole,
        moving_point,
        rotate_direction,
        current_F1_new,
        current_F2_new,
        gripper_profile_new,
    )
    if rotation is None:
        return None, False
    target_rotation_angle, target_point, effector_trajectory = rotation
    if "F1" in action:
        target_F2 = target_point
    else:
        target_F1 = target_point
    if (
        effector_trajectory.distance(object_polygon_buffered) == 0
        or effector_trajectory.distance(environment_line) < 0.01
    ):
        return None, False
    cost = (
        sliding_length
        + LineString([current_F1_new, current_F2_new]).length
        * abs(target_rotation_angle)
        + 2
    )
    aperture = Point(target_F1).distance(Point(target_F2))
    center_position = [
        (target_F1[0] + target_F2[0]) / 2,
        (target_F1[1] + target_F2[1]) / 2,
    ]
    angle = current_gripper_pose[3] + target_rotation_angle * 180 / pi
    entry = [
        (
            center_position[0],
            center_position[1],
            aperture,
            angle,
            current_gripper_pose[4],
        ),
        cost,
        [
            ["slide", slide_direction, sliding_length],
            ["rotate", pole, rotate_direction, abs(target_rotation_angle * 180 / pi)],
        ],
    ]
    return entry, False


def _slide_pivot_gripper_poses_g2(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    current_gripper_pose,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
    object_polygon,
    object_polygon_buffered,
    environment_line,
    vertex_ring,
    current_vertex_position_contract,
    object_multi_point,
    object_edges,
    vertex_number,
    accuracy,
):
    """Slide the grasp along an edge, then pivot one finger at each step."""
    setup = _slide_setup_g2(
        current_vertex_position,
        current_F1,
        current_F2,
        action,
        profile_environment,
        object_polygon,
        object_edges,
        vertex_number,
        accuracy,
    )
    if setup is None:
        return []
    filtered_contacts, current_F1, current_F2, slide_direction = setup
    max_sliding_distance = _slide_limit(
        current_vertex_position,
        current_F1,
        current_F2,
        slide_direction,
        filtered_contacts[0],
        filtered_contacts[1],
        filtered_contacts[2],
        filtered_contacts[3],
        action,
        ini_vertex_position,
        ini_CoM_position,
    )
    target_gripper_pose_set = []
    for sliding_length in np.arange(0.05, max_sliding_distance, 0.05):
        pose_entry, stop = _slide_pivot_candidate_g2(
            current_vertex_position,
            action,
            current_gripper_pose,
            object_polygon,
            object_polygon_buffered,
            environment_line,
            vertex_ring,
            current_vertex_position_contract,
            object_multi_point,
            current_F1,
            current_F2,
            slide_direction,
            sliding_length,
            accuracy,
        )
        if stop:
            break
        if pose_entry is not None:
            target_gripper_pose_set.append(pose_entry)
    return target_gripper_pose_set


def _close_step_finger2(
    gripper_profile_new,
    action,
    current_F1,
    current_F2,
    current_F1_new,
    current_F2_new,
    sliding_length,
    slide_direction,
    accumulate_angle,
    current_vertex_position,
    current_vertex_position_contract,
    profile_environment,
    target_gripper_pose_set,
):
    """One close step moving finger 2 toward finger 1 (appends when clear)."""
    F2_to_F1_vector = (
        np.array(gripper_profile_new.geoms[0].coords[:][0])
        - np.array(gripper_profile_new.geoms[1].coords[:][0])
    ).tolist()
    F2_to_F1_vector_length = sqrt(F2_to_F1_vector[0] ** 2 + F2_to_F1_vector[1] ** 2)
    F2_to_F1_vector = [
        F2_to_F1_vector[0] / F2_to_F1_vector_length,
        F2_to_F1_vector[1] / F2_to_F1_vector_length,
    ]
    gripper_profile_new0 = gripper_profile_new
    gripper_profile_new1 = gripper_profile_new
    max_closing_distance = F2_to_F1_vector_length
    min_closing_distance = 0
    i0 = 0
    while i0 < 6:
        i0 += 1
        geoms1 = translate(
            gripper_profile_new0.geoms[1],
            xoff=max_closing_distance * F2_to_F1_vector[0],
            yoff=max_closing_distance * F2_to_F1_vector[1],
        )
        geoms3 = translate(
            gripper_profile_new0.geoms[3],
            xoff=max_closing_distance * F2_to_F1_vector[0],
            yoff=max_closing_distance * F2_to_F1_vector[1],
        )
        gripper_profile_new1 = MultiLineString(
            [
                gripper_profile_new1.geoms[0],
                geoms1,
                gripper_profile_new1.geoms[2],
                geoms3,
            ]
        )
        if geoms1.distance(Polygon(current_vertex_position)) < 0.005:
            delta_distance = max_closing_distance - min_closing_distance
            max_closing_distance = min_closing_distance + delta_distance / 2
        else:
            delta_distance = max_closing_distance - min_closing_distance
            min_closing_distance = max_closing_distance
            max_closing_distance = max_closing_distance + delta_distance / 2
    if (
        gripper_profile_new1.distance(LineString(profile_environment)) > 0.01
        and Polygon(
            gripper_profile_new0.geoms[1].coords[:] + geoms1.coords[:]
        ).distance(current_vertex_position_contract)
        > 0
    ):
        cost = (
            sliding_length
            + LineString([current_F1, current_F2]).length * accumulate_angle * pi / 180
            + max_closing_distance
            + 3
        )
        rotate_direction = "CCW" if "CCW" in action else "CW"
        target_gripper_pose_set.append(
            [
                gripper_pose_of_profile(gripper_profile_new1),
                cost,
                [
                    ["slide", slide_direction, sliding_length],
                    ["rotate", current_F1_new, rotate_direction, abs(accumulate_angle)],
                    ["close", "F2", F2_to_F1_vector, max_closing_distance],
                ],
            ]
        )


def _close_step_finger1(
    gripper_profile_new,
    action,
    current_F1,
    current_F2,
    current_F1_new,
    current_F2_new,
    sliding_length,
    slide_direction,
    accumulate_angle,
    current_vertex_position,
    current_vertex_position_contract,
    profile_environment,
    target_gripper_pose_set,
):
    """One close step moving finger 1 toward finger 2 (appends when clear)."""
    F1_to_F2_vector = (
        np.array(gripper_profile_new.geoms[1].coords[:][0])
        - np.array(gripper_profile_new.geoms[0].coords[:][0])
    ).tolist()
    F1_to_F2_vector_length = sqrt(F1_to_F2_vector[0] ** 2 + F1_to_F2_vector[1] ** 2)
    F1_to_F2_vector = [
        F1_to_F2_vector[0] / F1_to_F2_vector_length,
        F1_to_F2_vector[1] / F1_to_F2_vector_length,
    ]
    gripper_profile_new0 = gripper_profile_new
    gripper_profile_new1 = gripper_profile_new
    max_closing_distance = F1_to_F2_vector_length
    min_closing_distance = 0
    i0 = 0
    while i0 < 6:
        i0 += 1
        geoms0 = translate(
            gripper_profile_new0.geoms[0],
            xoff=max_closing_distance * F1_to_F2_vector[0],
            yoff=max_closing_distance * F1_to_F2_vector[1],
        )
        geoms2 = translate(
            gripper_profile_new0.geoms[2],
            xoff=max_closing_distance * F1_to_F2_vector[0],
            yoff=max_closing_distance * F1_to_F2_vector[1],
        )
        gripper_profile_new1 = MultiLineString(
            [
                geoms0,
                gripper_profile_new1.geoms[1],
                geoms2,
                gripper_profile_new1.geoms[3],
            ]
        )
        if geoms0.distance(Polygon(current_vertex_position)) < 0.005:
            delta_distance = max_closing_distance - min_closing_distance
            max_closing_distance = min_closing_distance + delta_distance / 2
        else:
            delta_distance = max_closing_distance - min_closing_distance
            min_closing_distance = max_closing_distance
            max_closing_distance = max_closing_distance + delta_distance / 2
    if (
        gripper_profile_new1.distance(LineString(profile_environment)) > 0.01
        and Polygon(
            gripper_profile_new0.geoms[0].coords[:] + geoms0.coords[:]
        ).distance(current_vertex_position_contract)
        > 0
    ):
        cost = (
            sliding_length
            + LineString([current_F1, current_F2]).length * accumulate_angle * pi / 180
            + max_closing_distance
            + 3
        )
        rotate_direction = "CCW" if "CCW" in action else "CW"
        target_gripper_pose_set.append(
            [
                gripper_pose_of_profile(gripper_profile_new1),
                cost,
                [
                    ["slide", slide_direction, sliding_length],
                    ["rotate", current_F2_new, rotate_direction, abs(accumulate_angle)],
                    ["close", "F1", F1_to_F2_vector, max_closing_distance],
                ],
            ]
        )


def _close_slide_candidates(
    current_vertex_position,
    action,
    current_gripper_pose,
    profile_environment,
    object_polygon,
    current_F1,
    current_F2,
    slide_direction,
    filtered_contacts,
    ini_vertex_position,
    ini_CoM_position,
    current_vertex_position_contract,
    environment_line,
    object_multi_point,
    max_sliding_distance,
):
    """Slide, then sweep-and-close at every step (appends into the result set)."""
    target_gripper_pose_set = []
    for sliding_length in np.arange(0.05, max_sliding_distance, 0.05):
        current_gripper_pose_new = [
            current_gripper_pose[0] + sliding_length * slide_direction[0],
            current_gripper_pose[1] + sliding_length * slide_direction[1],
            current_gripper_pose[2],
            current_gripper_pose[3],
            current_gripper_pose[4],
        ]
        current_F1_new, current_F2_new, gripper_profile_new = gripper_profile(
            current_gripper_pose_new
        )
        if (
            gripper_profile_new.distance(current_vertex_position_contract) == 0
            or gripper_profile_new.distance(environment_line) < 0.01
            or MultiPoint([current_F1_new, current_F2_new]).distance(object_multi_point)
            < 0.01
        ):
            break
        pivot_point_new = Point(current_F1_new if "F1" in action else current_F2_new)
        accumulate_angle = 0
        rotation_sign = 1 if "CCW" in action else -1
        while accumulate_angle < 360:
            accumulate_angle += 1
            gripper_profile_new = rotate(
                gripper_profile_new, rotation_sign, origin=pivot_point_new
            )
            if (
                gripper_profile_new.distance(current_vertex_position_contract) == 0
                or gripper_profile_new.distance(environment_line) < 0.01
            ):
                break
            if "F1" in action:
                _close_step_finger2(
                    gripper_profile_new,
                    action,
                    current_F1,
                    current_F2,
                    current_F1_new,
                    current_F2_new,
                    sliding_length,
                    slide_direction,
                    accumulate_angle,
                    current_vertex_position,
                    current_vertex_position_contract,
                    profile_environment,
                    target_gripper_pose_set,
                )
            else:
                _close_step_finger1(
                    gripper_profile_new,
                    action,
                    current_F1,
                    current_F2,
                    current_F1_new,
                    current_F2_new,
                    sliding_length,
                    slide_direction,
                    accumulate_angle,
                    current_vertex_position,
                    current_vertex_position_contract,
                    profile_environment,
                    target_gripper_pose_set,
                )
    return target_gripper_pose_set


def _slide_close_gripper_poses_g2(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    current_gripper_pose,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
    object_polygon,
    environment_line,
    current_vertex_position_contract,
    object_multi_point,
    object_edges,
    vertex_number,
    accuracy,
):
    """Slide the grasp, then rotate-and-close at every step."""
    setup = _slide_setup_g2(
        current_vertex_position,
        current_F1,
        current_F2,
        action,
        profile_environment,
        object_polygon,
        object_edges,
        vertex_number,
        accuracy,
    )
    if setup is None:
        return []
    filtered_contacts, current_F1, current_F2, slide_direction = setup
    max_sliding_distance = _slide_limit(
        current_vertex_position,
        current_F1,
        current_F2,
        slide_direction,
        filtered_contacts[0],
        filtered_contacts[1],
        filtered_contacts[2],
        filtered_contacts[3],
        action,
        ini_vertex_position,
        ini_CoM_position,
    )
    return _close_slide_candidates(
        current_vertex_position,
        action,
        current_gripper_pose,
        profile_environment,
        object_polygon,
        current_F1,
        current_F2,
        slide_direction,
        filtered_contacts,
        ini_vertex_position,
        ini_CoM_position,
        current_vertex_position_contract,
        environment_line,
        object_multi_point,
        max_sliding_distance,
    )


def _flip_axis(contact_edge, finger_point):
    """Reflection axis through ``finger_point`` perpendicular to the edge."""
    edge_direction = vector_from_to(contact_edge[0], contact_edge[1])
    return [
        finger_point[0] + edge_direction[1] * 1,
        finger_point[1] - edge_direction[0] * 1,
    ]


def _flip_aligned_profile(
    gripper_profile_new,
    action,
    pivot_point_f1,
    pivot_point_f2,
    contact_edge,
    current_vertex_position_contract,
    environment_line,
):
    """Rotate until the gripper aligns with the contact edge.

    Returns ``(profile, accumulate_angle)`` or ``None`` when blocked."""
    accumulate_angle = 0
    while (
        abs(
            angle_between_segments(
                contact_edge[0],
                contact_edge[1],
                gripper_profile_new.geoms[0].coords[:][0],
                gripper_profile_new.geoms[1].coords[:][0],
            )
        )
        > 1.5
        and abs(
            angle_between_segments(
                contact_edge[0],
                contact_edge[1],
                gripper_profile_new.geoms[0].coords[:][0],
                gripper_profile_new.geoms[1].coords[:][0],
            )
            - 180
        )
        > 1.5
        and abs(
            angle_between_segments(
                contact_edge[0],
                contact_edge[1],
                gripper_profile_new.geoms[0].coords[:][0],
                gripper_profile_new.geoms[1].coords[:][0],
            )
            + 180
        )
        > 1.5
    ):
        accumulate_angle += 1
        gripper_profile_new, blocked = _flip_rotate_step(
            gripper_profile_new,
            action,
            pivot_point_f1,
            pivot_point_f2,
            current_vertex_position_contract,
            environment_line,
        )
        if blocked:
            return None
    return gripper_profile_new, accumulate_angle


def _flip_pivot_gripper_poses_g2(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    current_gripper_pose,
    gripper_profile0,
    object_polygon,
    environment_line,
    current_vertex_position_contract,
    object_edges,
    vertex_number,
    accuracy,
):
    """Rotate to align with the edge, flip across it, rotate to re-contact."""
    grasping_finger = current_F1 if "F1" in action else current_F2
    if Point(grasping_finger).distance(object_polygon) > accuracy:
        return []
    snapping_finger = (
        current_F1
        if ("+" in action and "F1" in action) or ("-" in action and "F1" in action)
        else current_F2
    )
    min_distance = float("inf")
    contact_edge = None
    for i in range(vertex_number):
        if Point(snapping_finger).distance(object_edges[i]) < min_distance:
            contact_edge = [
                current_vertex_position[i],
                current_vertex_position[(i + 1) % vertex_number],
            ]
            min_distance = Point(snapping_finger).distance(object_edges[i])
    snapped_finger = foot_of_perpendicular(
        contact_edge[0], contact_edge[1], snapping_finger
    )
    if "F1" in action:
        current_F1 = snapped_finger
    else:
        current_F2 = snapped_finger
    pivot_point_f1 = Point(current_F1)
    pivot_point_f2 = Point(current_F2)
    aligned = _flip_aligned_profile(
        gripper_profile0,
        action,
        pivot_point_f1,
        pivot_point_f2,
        contact_edge,
        current_vertex_position_contract,
        environment_line,
    )
    if aligned is None:
        return []
    gripper_profile_new, accumulate_angle0 = aligned
    return _flip_second_stage(
        gripper_profile_new,
        action,
        current_F1,
        current_F2,
        contact_edge,
        pivot_point_f1,
        pivot_point_f2,
        accumulate_angle0,
        environment_line,
        current_vertex_position,
    )


def _flip_rotate_step(
    gripper_profile_new,
    action,
    pivot_point_f1,
    pivot_point_f2,
    current_vertex_position_contract,
    environment_line,
):
    """One 1-degree flip-stage rotation; returns (profile, blocked)."""
    if "F1CCW" in action:
        gripper_profile_new = rotate(gripper_profile_new, 1, origin=pivot_point_f1)
    elif "F1CW" in action:
        gripper_profile_new = rotate(gripper_profile_new, -1, origin=pivot_point_f1)
    elif "F2CCW" in action:
        gripper_profile_new = rotate(gripper_profile_new, 1, origin=pivot_point_f2)
    elif "F2CW" in action:
        gripper_profile_new = rotate(gripper_profile_new, -1, origin=pivot_point_f2)
    blocked = (
        gripper_profile_new.distance(current_vertex_position_contract) == 0
        or gripper_profile_new.distance(environment_line) < 0.01
    )
    return gripper_profile_new, blocked


def _flip_second_stage(
    gripper_profile_new,
    action,
    current_F1,
    current_F2,
    contact_edge,
    pivot_point_f1,
    pivot_point_f2,
    accumulate_angle0,
    environment_line,
    current_vertex_position,
):
    """Reflect across the contact-edge axis and rotate back to a contact."""
    cost0 = LineString([current_F1, current_F2]).length * accumulate_angle0 * pi / 180
    accumulate_angle = 0
    if "F1" in action:
        axis_A = current_F1
        axis_B = _flip_axis(contact_edge, current_F1)
    else:
        axis_A = current_F2
        axis_B = _flip_axis(contact_edge, current_F2)
    a, b, c, d, e, f = reflection_matrix_coeffs(axis_A, axis_B)
    gripper_profile_new = affine_transform(gripper_profile_new, [a, b, d, e, c, f])
    target_gripper_pose_set = []
    while True:
        accumulate_angle += 1
        if "F1CCW" in action:
            gripper_profile_new = rotate(gripper_profile_new, 1, origin=pivot_point_f1)
        elif "F1CW" in action:
            gripper_profile_new = rotate(gripper_profile_new, -1, origin=pivot_point_f1)
        elif "F2CCW" in action:
            gripper_profile_new = rotate(gripper_profile_new, 1, origin=pivot_point_f2)
        elif "F2CW" in action:
            gripper_profile_new = rotate(gripper_profile_new, -1, origin=pivot_point_f2)
        if gripper_profile_new.distance(environment_line) < 0.01:
            break
        watched_geom = (
            gripper_profile_new.geoms[1]
            if "F1" in action
            else gripper_profile_new.geoms[0]
        )
        if (
            Point(watched_geom.coords[:][0]).distance(Polygon(current_vertex_position))
            < 0.005
        ):
            cost = (
                cost0
                + LineString([current_F1, current_F2]).length
                * accumulate_angle
                * pi
                / 180
                + 3
            )
            rotate_direction = "CCW" if "CCW" in action else "CW"
            pivot = current_F1 if "F1" in action else current_F2
            target_gripper_pose_set.append(
                [
                    gripper_pose_of_profile(gripper_profile_new),
                    cost,
                    [
                        ["rotate", pivot, rotate_direction, abs(accumulate_angle0)],
                        ["flip", axis_A, axis_B],
                        ["rotate", pivot, rotate_direction, abs(accumulate_angle)],
                    ],
                ]
            )
            break
    return target_gripper_pose_set


def gripper_poses_after_action(
    current_vertex_position,
    current_gripper_pose,
    action,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
    accuracy=0.01,
):
    """Gripper poses reachable by one adjust action (empty set if infeasible)."""
    current_F1, current_F2, gripper_profile0 = gripper_profile(current_gripper_pose)
    object_polygon = Polygon(current_vertex_position)
    object_polygon_buffered = Polygon(current_vertex_position).buffer(-0.002)
    environment_line = LineString(profile_environment)
    current_vertex_position_contract = Polygon(current_vertex_position).buffer(-0.005)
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
    object_multi_point = _cached_multi_point(current_vertex_position)
    vertex_ring = linear_ring(current_vertex_position)
    if action in ("PivotF1CCW", "PivotF1CW", "PivotF2CCW", "PivotF2CW"):
        return _pivot_gripper_poses_g2(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            current_gripper_pose,
            gripper_profile0,
            object_polygon,
            object_polygon_buffered,
            environment_line,
            vertex_ring,
            accuracy,
        )
    if action in (
        "Slide+PivotF1CW",
        "Slide+PivotF1CCW",
        "Slide-PivotF1CW",
        "Slide-PivotF1CCW",
        "Slide+PivotF2CW",
        "Slide+PivotF2CCW",
        "Slide-PivotF2CW",
        "Slide-PivotF2CCW",
    ):
        return _slide_pivot_gripper_poses_g2(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            current_gripper_pose,
            profile_environment,
            ini_vertex_position,
            ini_CoM_position,
            object_polygon,
            object_polygon_buffered,
            environment_line,
            vertex_ring,
            current_vertex_position_contract,
            object_multi_point,
            object_edges,
            vertex_number,
            accuracy,
        )
    if action in (
        "Slide+PivotF1CWClose",
        "Slide+PivotF1CCWClose",
        "Slide-PivotF1CWClose",
        "Slide-PivotF1CCWClose",
        "Slide+PivotF2CWClose",
        "Slide+PivotF2CCWClose",
        "Slide-PivotF2CWClose",
        "Slide-PivotF2CCWClose",
    ):
        return _slide_close_gripper_poses_g2(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            current_gripper_pose,
            profile_environment,
            ini_vertex_position,
            ini_CoM_position,
            object_polygon,
            environment_line,
            current_vertex_position_contract,
            object_multi_point,
            object_edges,
            vertex_number,
            accuracy,
        )
    if action in (
        "Pivot+Flip+Pivot_F1CCW",
        "Pivot+Flip+Pivot_F1CW",
        "Pivot+Flip+Pivot_F2CCW",
        "Pivot+Flip+Pivot_F2CW",
    ):
        return _flip_pivot_gripper_poses_g2(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            current_gripper_pose,
            gripper_profile0,
            object_polygon,
            environment_line,
            current_vertex_position_contract,
            object_edges,
            vertex_number,
            accuracy,
        )
    return []


# done


def gripper_profile(current_gripper_pose):
    if current_gripper_pose[4] == "+":
        current_F1 = [
            current_gripper_pose[0]
            - current_gripper_pose[2]
            / 2.0
            * cos((current_gripper_pose[3] - 90) * pi / 180),
            current_gripper_pose[1]
            - current_gripper_pose[2]
            / 2.0
            * sin((current_gripper_pose[3] - 90) * pi / 180),
        ]
        current_F2 = [
            current_gripper_pose[0]
            + current_gripper_pose[2]
            / 2.0
            * cos((current_gripper_pose[3] - 90) * pi / 180),
            current_gripper_pose[1]
            + current_gripper_pose[2]
            / 2.0
            * sin((current_gripper_pose[3] - 90) * pi / 180),
        ]
    else:
        current_F1 = [
            current_gripper_pose[0]
            + current_gripper_pose[2]
            / 2.0
            * cos((current_gripper_pose[3] - 90) * pi / 180),
            current_gripper_pose[1]
            + current_gripper_pose[2]
            / 2.0
            * sin((current_gripper_pose[3] - 90) * pi / 180),
        ]
        current_F2 = [
            current_gripper_pose[0]
            - current_gripper_pose[2]
            / 2.0
            * cos((current_gripper_pose[3] - 90) * pi / 180),
            current_gripper_pose[1]
            - current_gripper_pose[2]
            / 2.0
            * sin((current_gripper_pose[3] - 90) * pi / 180),
        ]
    aperture = current_gripper_pose[2]
    F1_F2_vector = [
        (current_F2[0] - current_F1[0]) / LineString([current_F1, current_F2]).length,
        (current_F2[1] - current_F1[1]) / LineString([current_F1, current_F2]).length,
    ]
    F2_F1_vector = [-F1_F2_vector[0], -F1_F2_vector[1]]
    F1_F2_perp1 = [
        cos(current_gripper_pose[3] * pi / 180),
        sin(current_gripper_pose[3] * pi / 180),
    ]
    F1_F1_F2_perp1 = [
        current_F1,
        [current_F1[0] + 2 * F1_F2_perp1[0], current_F1[1] + 2 * F1_F2_perp1[1]],
    ]
    F2_F1_F2_perp1 = [
        current_F2,
        [current_F2[0] + 2 * F1_F2_perp1[0], current_F2[1] + 2 * F1_F2_perp1[1]],
    ]
    F1_perp1_out = [
        [current_F1[0] + 0.8 * F1_F2_perp1[0], current_F1[1] + 0.8 * F1_F2_perp1[1]],
        [
            current_F1[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F2_F1_vector[0],
            current_F1[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F2_F1_vector[1],
        ],
    ]
    F2_perp1_out = [
        [current_F2[0] + 0.8 * F1_F2_perp1[0], current_F2[1] + 0.8 * F1_F2_perp1[1]],
        [
            current_F2[0] + 0.8 * F1_F2_perp1[0] + 0.35 * F1_F2_vector[0],
            current_F2[1] + 0.8 * F1_F2_perp1[1] + 0.35 * F1_F2_vector[1],
        ],
    ]
    return (
        current_F1,
        current_F2,
        MultiLineString([F1_F1_F2_perp1, F2_F1_F2_perp1, F1_perp1_out, F2_perp1_out]),
    )


# done


def gripper_pose_of_profile(gripper_profile):
    current_F1 = gripper_profile.geoms[0].coords[:][0]
    current_F2 = gripper_profile.geoms[1].coords[:][0]
    center_position = [
        (current_F1[0] + current_F2[0]) / 2,
        (current_F1[1] + current_F2[1]) / 2,
    ]
    aperture = Point(current_F1).distance(Point(current_F2))
    angle = (
        inclination_angle(
            gripper_profile.geoms[0].coords[:][0], gripper_profile.geoms[0].coords[:][1]
        )
        * 180
        / pi
    )
    if (
        np.cross(
            vector_from_to(current_F1, current_F2),
            [cos(angle * pi / 180), sin(angle * pi / 180)],
        )
        < 0
    ):
        return (center_position[0], center_position[1], aperture, angle, "-")
    else:
        return (center_position[0], center_position[1], aperture, angle, "+")


# done


def action_trajectory(current_gripper_pose, parameter_set):
    trajectory = [current_gripper_pose]
    _0, _1, current_gripper_profile = gripper_profile(current_gripper_pose)
    for parameter in parameter_set:
        if parameter[0] == "rotate":
            rotation_point = Point(parameter[1])
            for angle in np.hstack((np.arange(0, parameter[3], 5), parameter[3])):
                if parameter[2] == "CW":
                    new_gripper_profile = rotate(
                        current_gripper_profile, -angle, origin=rotation_point
                    )
                else:
                    new_gripper_profile = rotate(
                        current_gripper_profile, angle, origin=rotation_point
                    )
                trajectory.append(gripper_pose_of_profile(new_gripper_profile))
            current_gripper_profile = new_gripper_profile
        elif parameter[0] == "slide":
            for distance in np.hstack((np.arange(0, parameter[2], 0.1), parameter[2])):
                new_gripper_profile = translate(
                    current_gripper_profile,
                    xoff=distance * parameter[1][0],
                    yoff=distance * parameter[1][1],
                )
                trajectory.append(gripper_pose_of_profile(new_gripper_profile))
            current_gripper_profile = new_gripper_profile
        elif parameter[0] == "flip":
            a, b, c, d, e, f = reflection_matrix_coeffs(parameter[1], parameter[2])
            current_gripper_profile = affine_transform(
                current_gripper_profile, [a, b, d, e, c, f]
            )
            trajectory.append(gripper_pose_of_profile(current_gripper_profile))
        elif parameter[0] == "close":
            if parameter[1] == "F1":
                for distance in np.hstack(
                    (np.arange(0, parameter[3], 0.1), parameter[3])
                ):
                    new_gripper_profile_0 = translate(
                        current_gripper_profile.geoms[0],
                        xoff=distance * parameter[2][0],
                        yoff=distance * parameter[2][1],
                    )
                    new_gripper_profile_2 = translate(
                        current_gripper_profile.geoms[2],
                        xoff=distance * parameter[2][0],
                        yoff=distance * parameter[2][1],
                    )
                    new_gripper_profile = MultiLineString(
                        [
                            new_gripper_profile_0,
                            current_gripper_profile.geoms[1],
                            new_gripper_profile_2,
                            current_gripper_profile.geoms[3],
                        ]
                    )
                    trajectory.append(gripper_pose_of_profile(new_gripper_profile))
            else:
                for distance in np.hstack(
                    (np.arange(0, parameter[3], 0.1), parameter[3])
                ):
                    new_gripper_profile_1 = translate(
                        current_gripper_profile.geoms[1],
                        xoff=distance * parameter[2][0],
                        yoff=distance * parameter[2][1],
                    )
                    new_gripper_profile_3 = translate(
                        current_gripper_profile.geoms[3],
                        xoff=distance * parameter[2][0],
                        yoff=distance * parameter[2][1],
                    )
                    new_gripper_profile = MultiLineString(
                        [
                            current_gripper_profile.geoms[0],
                            new_gripper_profile_1,
                            current_gripper_profile.geoms[2],
                            new_gripper_profile_3,
                        ]
                    )
                    trajectory.append(gripper_pose_of_profile(new_gripper_profile))
            current_gripper_profile = new_gripper_profile
    return trajectory


# done
