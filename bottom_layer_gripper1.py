#!/usr/bin/env python
"""Bottom planning layer for the Type 1 parallel gripper.

Converts an object-action sequence (Tip / Push / Tilting-slide / Move-in-air)
into finger-gait and gripper-pose trajectories:

* ``feasible_finger_pairs`` discretises the object boundary into
  100 arc-length finger positions and enumerates feasible finger pairs,
* ``suitable_pairs_per_action`` keeps the pairs that remain
  stable while an action executes,
* ``gripper_pose_map_moveobject`` / ``gripper_pose_map_adjustgrasp`` build the
  gripper-pose graph which ``search_action_path`` then searches.
"""

from math import ceil, cos, pi, sin, sqrt

import numpy as np
from general_functions import (
    check_stability,
    circumference,
    contact_points_and_normal,
    finger_contacts_only,
    finger_index2position,
    finger_position2index,
    foot_of_perpendicular,
    has_force_closure,
    inclination_angle,
    is_stable,
    linear_ring,
    point_position_after_rotation,
    pose_key,
    rotate_points_by_angles,
    track_current_com,
    transform_params_move_a,
)
from jerk import xtuple
from shapely.affinity import rotate, translate
from shapely.geometry import LineString, MultiPoint, Point, Polygon
from top_and_middle_layer import (
    obtain_contact_state,
    tilted_vertex_positions,
    tilting_contact_edges,
)

_MULTI_POINT_CACHE = {}
_FEASIBLE_GRASP_CACHE = {}
_FINGER_POSITION_CACHE = {}


def _cached_multi_point(points):
    """Cached ``MultiPoint`` for a vertex list (same geometry, built once)."""
    key = pose_key(points)
    multi_point = _MULTI_POINT_CACHE.get(key)
    if multi_point is None:
        multi_point = MultiPoint(points)
        _MULTI_POINT_CACHE[key] = multi_point
    return multi_point


def is_feasible_grasp(
    current_vertex_position,
    F1_position,
    F2_position,
    profile_environment,
    accuracy=0.002,
):
    cache_key = (
        pose_key(current_vertex_position),
        tuple(map(float, F1_position)),
        tuple(map(float, F2_position)),
        pose_key(profile_environment),
        accuracy,
    )
    cached = _FEASIBLE_GRASP_CACHE.get(cache_key)
    if cached is not None:
        return cached
    result = True
    if (
        MultiPoint([F1_position, F2_position]).distance(LineString(profile_environment))
        < 0.1
    ):
        result = False
    elif (
        Polygon(current_vertex_position)
        .buffer(-accuracy)
        .intersects(MultiPoint([F1_position, F2_position]))
        == True
    ):
        result = False
    elif (
        MultiPoint([F1_position, F2_position]).distance(
            _cached_multi_point(current_vertex_position)
        )
        < 0.1
    ):
        result = False
    _FEASIBLE_GRASP_CACHE[cache_key] = result
    return result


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


def is_valid_finger_pair(ini_vertex_position, F1_index, F2_index):
    F1_position = finger_position_at_index(ini_vertex_position, F1_index)
    F2_position = finger_position_at_index(ini_vertex_position, F2_index)
    if Point(F1_position).distance(Point(F2_position)) < 0.78:
        return False
    if Point(F1_position).distance(Point(F2_position)) > 0.82:
        return False
    if (
        MultiPoint([F1_position, F2_position]).distance(
            _cached_multi_point(ini_vertex_position)
        )
        < 0.1
    ):
        return False
    return True


def feasible_finger_pairs(ini_vertex_position):
    grasp_index_list = [(i, j) for i in range(1, 101) for j in range(1, 101)]
    temp_list = grasp_index_list[:]
    for grasp_index in temp_list:
        if (
            is_valid_finger_pair(ini_vertex_position, grasp_index[0], grasp_index[1])
            == False
        ):
            grasp_index_list.remove(grasp_index)
    return grasp_index_list


def pairs_avoiding_collision(
    current_vertex_position, feasible_fcp_set, profile_environment, accuracy=0.002
):
    environment_line = LineString(profile_environment)
    avoid_index_set = []
    for index in range(1, 101):
        finger_position = finger_position_at_index(current_vertex_position, index)
        if Point(finger_position).distance(environment_line) < accuracy:
            avoid_index_set.append(index)
    feasible_fcp_set0 = np.array(feasible_fcp_set)
    if avoid_index_set:
        determine_condition = np.isin(
            feasible_fcp_set0[:, 0], avoid_index_set
        ) | np.isin(feasible_fcp_set0[:, 1], avoid_index_set)
    else:
        determine_condition = np.zeros(feasible_fcp_set0.shape[0], dtype=bool)
    feasible_fcp_set1 = feasible_fcp_set0[~determine_condition]
    feasible_fcp_set2 = feasible_fcp_set1
    feasible_gripper_pose_set = []
    for fcp in feasible_fcp_set2:
        gripper_pose_set = gripper_pose_for_pair(
            current_vertex_position, fcp[0], fcp[1]
        )
        if gripper_pose_set == []:
            feasible_fcp_set1.remove(fcp)
        feasible_gripper_pose_set += gripper_pose_set
    return list(xtuple(feasible_fcp_set1.tolist())), feasible_gripper_pose_set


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
        if xtuple(object_pose_discrete) in fcp_set_index_memory:
            feasible_fcp_set_list.append(
                fcp_set_index_memory[xtuple(object_pose_discrete)]
            )
            feasible_gripper_pose_set_list.append(
                gripper_pose_set_index_memory[xtuple(object_pose_discrete)]
            )
        else:
            fcp_index_list_temp = feasible_fcp_set[:]
            feasible_fcp_set1, feasible_gripper_pose_set1 = pairs_avoiding_collision(
                object_pose_trajectory[i], fcp_index_list_temp, profile_environment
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


def gripper_pose_for_pair(current_vertex_position, F1_index, F2_index):
    F1_position = finger_position_at_index(current_vertex_position, F1_index)
    F2_position = finger_position_at_index(current_vertex_position, F2_index)
    aperture = Point(F1_position).distance(Point(F2_position))
    center_position = [
        (F1_position[0] + F2_position[0]) / 2,
        (F1_position[1] + F2_position[1]) / 2,
    ]
    angle = inclination_angle(F1_position, F2_position) * 180 / pi
    return [(center_position[0], center_position[1], aperture, angle + 90)]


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


# print object_trajectory_moveobject([[0.0,0], [0.7,0],[0.7,1.5],[0,1.5]], 'Tilting-slide', [['V1E2', 'V2E1', 'double_contact'], -20], [[0,3], [0,0], [3,0]])
# need check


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
        for j in range(len(suitable_fcp_list_sequence[i])):
            gripper_pose_set_begin = gripper_pose_for_pair(
                object_pose_trajectory_plus_ini[i],
                suitable_fcp_list_sequence[i][j][0],
                suitable_fcp_list_sequence[i][j][1],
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


def _poses_close_enough(pose_a, pose_b):
    """0.005/0.005/0.01/1 tolerance match used by the adjust-grasp search."""
    return (
        abs(pose_a[0] - pose_b[0]) < 0.005
        and abs(pose_a[1] - pose_b[1]) < 0.005
        and abs(pose_a[2] - pose_b[2]) < 0.01
        and abs(pose_a[3] - pose_b[3]) < 1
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
    ini_F1, ini_F2, _ini_profile = gripper_profile(ini_gripper_pose)
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        contact_points_and_normal(initial_pose, ini_F1, ini_F2, profile_environment)
    )
    return (
        is_adjust_action_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            "MoveGripper",
            ini_F1,
            ini_F2,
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
    current_F1, current_F2, _profile = gripper_profile(end_pose)
    finger_contacts = finger_contacts_only(object_pose_i, current_F1, current_F2)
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
        current_F1,
        current_F2,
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
    current_F1, current_F2, _ = gripper_profile(subset_pose)
    finger_contacts = finger_contacts_only(object_pose_i, current_F1, current_F2)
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
        current_F1,
        current_F2,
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
    for j in range(len(feasible_fcp_set_list[0])):
        ini_feasible_gripper_pose_subset += gripper_pose_for_pair(
            object_pose_trajectory_plus_ini[0],
            feasible_fcp_set_list[0][j][0],
            feasible_fcp_set_list[0][j][1],
        )
    for discrete_gripper_pose in ini_feasible_gripper_pose_subset:
        if (
            abs(ini_gripper_pose[0] - discrete_gripper_pose[0]) < 0.01
            and abs(ini_gripper_pose[1] - discrete_gripper_pose[1]) < 0.01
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
    if tuple(link[1]) in CLOSED or link[0][1] != first_node[1]:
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


# need change, smaller cost better

# print from_real_position_to_index([[0.5,0], [1.2,0], [1.2,1.5], [0.5,1.5]], [0.5,1.5])

# print is_fcp_suitable([[0,0], [0.7,0], [0.7,1.5], [0,1.5]], 32, 66, [[0,0], [0.7,0], [0.7,1.5], [0,1.5]], [0.35,0.75], 'Tilting-slide', [['V1E2', 'V2E1', 'double_contact'], -10], [[0,3], [0,0], [3,0]])


def feasible_adjust_actions(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    current_F1_position,
    current_F2_position,
):
    feasible_action_list = []
    for action in [
        "MoveGripper",
        "PivotF1CW",
        "PivotF1CCW",
        "PivotF2CW",
        "PivotF2CCW",
        "SlideF1+",
        "SlideF1-",
        "SlideF2+",
        "SlideF2-",
        "Slide+PivotF1CW",
        "Slide+PivotF1CCW",
        "Slide-PivotF1CW",
        "Slide-PivotF1CCW",
        "Slide+PivotF2CW",
        "Slide+PivotF2CCW",
        "Slide-PivotF2CW",
        "Slide-PivotF2CCW",
    ]:  # another action: move to target grasp
        if (
            is_adjust_action_feasible(
                contact_index,
                contact_list,
                contact_normal_list,
                contact_local_tangent_list,
                current_CoM,
                action,
                current_F1_position,
                current_F2_position,
            )
            == True
        ):
            feasible_action_list.append(action)
    return feasible_action_list


def _swap_finger_labels(
    contact_index, contact_list, current_F1_position, current_F2_position
):
    """Relabel finger contacts sitting on the other finger's position.

    Mutates ``contact_index`` exactly like the original implementation."""
    temp_contact_index = contact_index[:]
    if (
        "F1" in temp_contact_index
        and Point(contact_list[temp_contact_index.index("F1")]).distance(
            Point(current_F2_position)
        )
        < 0.01
    ):
        contact_index[temp_contact_index.index("F1")] = "F2"
    if (
        "F2" in temp_contact_index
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
        is_stable(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            contact_mode,
        )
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
            action in ("PivotF1CW", "PivotF1CCW")
            if finger_tag == "F1"
            else action in ("PivotF2CW", "PivotF2CCW"),
            "R",
        ),
        (
            action in ("Slide+PivotF1CW", "Slide+PivotF1CCW")
            if finger_tag == "F1"
            else action in ("Slide+PivotF2CW", "Slide+PivotF2CCW"),
            "S+",
        ),
        (
            action in ("Slide-PivotF1CW", "Slide-PivotF1CCW")
            if finger_tag == "F1"
            else action in ("Slide-PivotF2CW", "Slide-PivotF2CCW"),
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
    """Two-finger slide stability, including the original dead duplicate check."""
    F1_contact_normal = contact_normal_list[contact_index.index("F1")]
    F2_contact_normal = contact_normal_list[contact_index.index("F2")]
    opposite_normals = (
        abs(F1_contact_normal[0] + F2_contact_normal[0]) < 0.0001
        and abs(F1_contact_normal[1] + F2_contact_normal[1]) < 0.0001
    )
    if opposite_normals and action in ("SlideF1+", "SlideF2-"):
        if _stable_with_finger_modes(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            {"F1": "S+", "F2": "S-"},
            contact_index_E,
        ):
            return True
    elif opposite_normals and action in ("SlideF1-", "SlideF2+"):
        if _stable_with_finger_modes(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            {"F1": "S-", "F2": "S+"},
            contact_index_E,
        ):
            return True
    else:
        # The second 'SlideF1+' entry was dead in the original chain; kept to
        # preserve the exact evaluation order.
        candidate_modes = (
            ("SlideF1+", {"F1": "S+", "F2": "B"}),
            ("SlideF1+", {"F1": "S-", "F2": "B"}),
            ("SlideF2+", {"F1": "B", "F2": "S+"}),
            ("SlideF2-", {"F1": "B", "F2": "S-"}),
        )
        for supported, finger_modes in candidate_modes:
            if action == supported and _stable_with_finger_modes(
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
    """Stability checks for exactly two contacting fingers."""
    checks = (
        (action == "MoveGripper", {"F1": "B", "F2": "B"}),
        (action in ("PivotF1CW", "PivotF1CCW"), {"F1": "R", "F2": "B"}),
        (action in ("PivotF2CW", "PivotF2CCW"), {"F1": "B", "F2": "R"}),
    )
    for supported, finger_modes in checks:
        if supported and _stable_with_finger_modes(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            finger_modes,
            contact_index_E,
        ):
            return True
    if action in ("SlideF1+", "SlideF1-", "SlideF2+", "SlideF2-"):
        return _two_finger_slide_feasible(
            contact_index,
            contact_list,
            contact_normal_list,
            contact_local_tangent_list,
            current_CoM,
            action,
            contact_index_E,
        )
    slide_pivot_modes = (
        (("Slide+PivotF1CW", "Slide+PivotF1CCW"), {"F1": "S+", "F2": "B"}),
        (("Slide-PivotF1CW", "Slide-PivotF1CCW"), {"F1": "S-", "F2": "B"}),
        (("Slide+PivotF2CW", "Slide+PivotF2CCW"), {"F1": "B", "F2": "S+"}),
        (("Slide-PivotF2CW", "Slide-PivotF2CCW"), {"F1": "B", "F2": "S-"}),
    )
    for group, finger_modes in slide_pivot_modes:
        if action in group and _stable_with_finger_modes(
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


def is_adjust_action_feasible(
    contact_index,
    contact_list,
    contact_normal_list,
    contact_local_tangent_list,
    current_CoM,
    action,
    current_F1_position,
    current_F2_position,
):
    """Whether an adjust action keeps the object stable in this contact set."""
    contact_index = _swap_finger_labels(
        contact_index, contact_list, current_F1_position, current_F2_position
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


def _finger_points_of_pose(current_gripper_pose):
    """Finger contact points of a type-1 gripper pose."""
    angle_rad = (current_gripper_pose[3] - 90) * pi / 180
    offset_x = current_gripper_pose[2] / 2.0 * cos(angle_rad)
    offset_y = current_gripper_pose[2] / 2.0 * sin(angle_rad)
    return [current_gripper_pose[0] - offset_x, current_gripper_pose[1] - offset_y], [
        current_gripper_pose[0] + offset_x,
        current_gripper_pose[1] + offset_y,
    ]


def _pivot_pole(action, current_F1, current_F2):
    """The stationary finger acting as pivot for ``action``."""
    return current_F1 if "F1" in action else current_F2


def _pivot_rotation_target(
    pole_point, moving_point, current_angle, vertex_ring, direction
):
    """Rotation target where the moving finger's circle meets the boundary.

    Returns ``(target_rotation_angle, target_point, effector_trajectory)``.
    """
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
    if direction == "CCW":
        target_rotation_angle_set = [
            (inclination_angle(pole_point, point) - current_angle) % (2 * pi)
            for point in circle_points
        ]
        target_rotation_angle = min(target_rotation_angle_set)
        rotation_step = 1 * pi / 180
        stop_padding = 0.2 * pi / 180
    else:
        target_rotation_angle_set = [
            (inclination_angle(pole_point, point) - current_angle) % (-2 * pi)
            for point in circle_points
        ]
        target_rotation_angle = max(target_rotation_angle_set)
        rotation_step = -1 * pi / 180
        stop_padding = -0.2 * pi / 180
    target_point = circle_points[target_rotation_angle_set.index(target_rotation_angle)]
    effector_trajectory = rotate_points_by_angles(
        moving_point,
        pole_point,
        np.arange(rotation_step, target_rotation_angle - stop_padding, rotation_step)
        * 180
        / pi,
    )
    return target_rotation_angle, target_point, effector_trajectory


def _gripper_pose_entry(target_F1, target_F2, cost, action_parameter):
    """Pack a target grasp into the pose/cost/parameter triple."""
    aperture = Point(target_F1).distance(Point(target_F2))
    center_position = [
        (target_F1[0] + target_F2[0]) / 2,
        (target_F1[1] + target_F2[1]) / 2,
    ]
    angle = inclination_angle(target_F1, target_F2) * 180 / pi + 90
    return [
        (center_position[0], center_position[1], aperture, angle),
        cost,
        action_parameter,
    ]


def _pivot_swing_blocked(object_polygon, action, current_F1, current_F2):
    """Whether a 1-degree swing of the moving finger would leave the object."""
    if "F1CCW" in action or "F1CW" in action:
        swing_finger = current_F2
    else:
        swing_finger = current_F1
    swing_sign = 1 if "CCW" in action else -1
    swing_point = point_position_after_rotation(
        swing_finger, _pivot_pole(action, current_F1, current_F2), swing_sign
    )
    return object_polygon.distance(Point(swing_point)) == 0


def _pivot_gripper_poses(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    profile_environment,
    object_polygon,
    vertex_ring,
):
    """Rotate one finger around the other to a neighbouring boundary point."""
    pole = _pivot_pole(action, current_F1, current_F2)
    rotate_direction = "CCW" if "CCW" in action else "CW"
    if _pivot_swing_blocked(object_polygon, action, current_F1, current_F2):
        return []
    moving_point = current_F2 if "F1" in action else current_F1
    if "F1" in action:
        target_F1 = current_F1
        current_angle = inclination_angle(current_F1, current_F2)
    else:
        target_F2 = current_F2
        current_angle = inclination_angle(current_F2, current_F1)
    target_rotation_angle, target_point, effector_trajectory = _pivot_rotation_target(
        pole, moving_point, current_angle, vertex_ring, rotate_direction
    )
    if "F1" in action:
        target_F2 = target_point
    else:
        target_F1 = target_point
    effector_multi_point = MultiPoint(np.asarray(effector_trajectory, dtype=np.float64))
    if (
        effector_multi_point.distance(object_polygon) == 0
        or effector_multi_point.distance(LineString(profile_environment)) < 0.02
    ):
        return []
    cost = LineString([current_F1, current_F2]).length * abs(target_rotation_angle) + 1
    entry = _gripper_pose_entry(
        target_F1,
        target_F2,
        cost,
        [["rotate", pole, rotate_direction, abs(target_rotation_angle * 180 / pi)]],
    )
    return [entry]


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


def _slide_gripper_poses(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
    object_edges,
    vertex_number,
):
    """Slide both fingers along the contacted object edge."""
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
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        _drop_finger_contacts(*contacts)
    )
    max_sliding_distance = _slide_limit(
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
    )
    target_gripper_pose_set = []
    for sliding_length in np.arange(0.05, max_sliding_distance, 0.05):
        target_F1 = [
            current_F1[0] + sliding_length * slide_direction[0],
            current_F1[1] + sliding_length * slide_direction[1],
        ]
        target_F2 = [
            current_F2[0] + sliding_length * slide_direction[0],
            current_F2[1] + sliding_length * slide_direction[1],
        ]
        if (
            is_feasible_grasp(
                current_vertex_position, target_F1, target_F2, profile_environment
            )
            == False
        ):
            break
        target_gripper_pose_set.append(
            _gripper_pose_entry(
                target_F1,
                target_F2,
                sliding_length + 1,
                [["slide", slide_direction, sliding_length]],
            )
        )
    return target_gripper_pose_set


def _slide_pivot_candidate(
    current_vertex_position,
    action,
    profile_environment,
    object_polygon,
    vertex_ring,
    current_F1_new,
    current_F2_new,
    slide_direction,
    sliding_length,
):
    """Evaluate one slid grasp for the follow-up pivot.

    Returns ``(pose_entry_or_None, stop)`` where ``stop`` mirrors the original
    ``break`` on an infeasible slid grasp.
    """
    pole = _pivot_pole(action, current_F1_new, current_F2_new)
    rotate_direction = "CCW" if "CCW" in action else "CW"
    if (
        is_feasible_grasp(
            current_vertex_position, current_F1_new, current_F2_new, profile_environment
        )
        == False
    ):
        return None, True
    swing_sign = 1 if "CCW" in action else -1
    swing_finger = current_F2_new if "F1" in action else current_F1_new
    swing_pole = current_F1_new if "F1" in action else current_F2_new
    if (
        object_polygon.distance(
            Point(point_position_after_rotation(swing_finger, swing_pole, swing_sign))
        )
        == 0
    ):
        return None, False
    moving_point = current_F2_new if "F1" in action else current_F1_new
    if "F1" in action:
        target_F1 = current_F1_new
        current_angle = inclination_angle(current_F1_new, current_F2_new)
    else:
        target_F2 = current_F2_new
        current_angle = inclination_angle(current_F2_new, current_F1_new)
    target_rotation_angle, target_point, effector_trajectory = _pivot_rotation_target(
        pole, moving_point, current_angle, vertex_ring, rotate_direction
    )
    if "F1" in action:
        target_F2 = target_point
    else:
        target_F1 = target_point
    effector_multi_point = MultiPoint(np.asarray(effector_trajectory, dtype=np.float64))
    if (
        effector_multi_point.distance(object_polygon) == 0
        or effector_multi_point.distance(LineString(profile_environment)) < 0.02
    ):
        return None, False
    cost = (
        sliding_length
        + LineString([current_F1_new, current_F2_new]).length
        * abs(target_rotation_angle)
        + 2
    )
    entry = _gripper_pose_entry(
        target_F1,
        target_F2,
        cost,
        [
            ["slide", slide_direction, sliding_length],
            ["rotate", pole, rotate_direction, abs(target_rotation_angle * 180 / pi)],
        ],
    )
    return entry, False


def _slide_pivot_gripper_poses(
    current_vertex_position,
    current_F1,
    current_F2,
    action,
    profile_environment,
    ini_vertex_position,
    ini_CoM_position,
    object_polygon,
    vertex_ring,
    object_edges,
    vertex_number,
):
    """Slide the grasp along an edge, then pivot one finger at each step."""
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
    contact_index, contact_list, contact_normal_list, contact_local_tangent_list = (
        _drop_finger_contacts(*contacts)
    )
    max_sliding_distance = _slide_limit(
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
    )
    target_gripper_pose_set = []
    for sliding_length in np.arange(0.05, max_sliding_distance, 0.05):
        current_F1_new = [
            current_F1[0] + sliding_length * slide_direction[0],
            current_F1[1] + sliding_length * slide_direction[1],
        ]
        current_F2_new = [
            current_F2[0] + sliding_length * slide_direction[0],
            current_F2[1] + sliding_length * slide_direction[1],
        ]
        pose_entry, stop = _slide_pivot_candidate(
            current_vertex_position,
            action,
            profile_environment,
            object_polygon,
            vertex_ring,
            current_F1_new,
            current_F2_new,
            slide_direction,
            sliding_length,
        )
        if stop:
            break
        if pose_entry is not None:
            target_gripper_pose_set.append(pose_entry)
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
    current_F1, current_F2 = _finger_points_of_pose(current_gripper_pose)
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
    vertex_ring = linear_ring(current_vertex_position)
    if action.startswith("PivotF"):
        return _pivot_gripper_poses(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            profile_environment,
            object_polygon,
            vertex_ring,
        )
    if action.startswith("Slide+Pivot") or action.startswith("Slide-Pivot"):
        return _slide_pivot_gripper_poses(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            profile_environment,
            ini_vertex_position,
            ini_CoM_position,
            object_polygon,
            vertex_ring,
            object_edges,
            vertex_number,
        )
    if action.startswith("SlideF"):
        return _slide_gripper_poses(
            current_vertex_position,
            current_F1,
            current_F2,
            action,
            profile_environment,
            ini_vertex_position,
            ini_CoM_position,
            object_edges,
            vertex_number,
        )
    return []


def gripper_profile(current_gripper_pose):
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
    return current_F1, current_F2, LineString([current_F1, current_F2])


def gripper_pose_of_profile(gripper_profile):
    F1_position = gripper_profile.coords[:][0]
    F2_position = gripper_profile.coords[:][1]
    aperture = Point(F1_position).distance(Point(F2_position))
    center_position = [
        (F1_position[0] + F2_position[0]) / 2,
        (F1_position[1] + F2_position[1]) / 2,
    ]
    angle = inclination_angle(F1_position, F2_position) * 180 / pi + 90
    return (center_position[0], center_position[1], aperture, angle)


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
    return trajectory
