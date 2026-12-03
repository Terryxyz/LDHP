#!/usr/bin/env python
"""Top and middle layers of the manipulation planner.

The *top layer* builds a graph of principle contact states
(:class:`contact_state`) and plans a sequence of contact-state transitions
with Dijkstra search (:meth:`contact_state.plan_state_sequence`).

The *middle layer* realises each transition as a primitive manipulation
action (Tip / Push / Tilting-slide / Move-in-air) and computes the
corresponding object poses (:func:`object_pose_plan`).

Deterministic sub-searches are memoised on their exact float inputs, so
repeated configurations (e.g. during contact-state-map construction) reuse
earlier results without changing any computed value.
"""

import random
import re
from math import pi, sin, sqrt

import numpy as np
from general_functions import (
    angle_between_segments,
    line_intersection_point,
    point_line_distance,
    point_position_after_rotation,
    pose_key,
    transform_params_move_a,
    vector_from_to,
)
from jerk import xlist
from shapely.geometry import LineString, Point, Polygon

_FINDING_CONFIGURATION_CACHE = {}
_OBTAIN_CONTACT_STATE_CACHE = {}
_TILTING_ENV_CACHE = {}
_TILTING_NEXT_CACHE = {}


# ---------------------------------------------------------------------------
# Contact-state recognition
# ---------------------------------------------------------------------------


def _contact_state_special(
    current_vertex_position,
    profile_environment,
    current_vertex_position_buffer,
    accuracy,
):
    """The special ('Invalid'/'no_contact') state of a pose, or None."""
    environment_line = LineString(profile_environment)
    if current_vertex_position_buffer is None:
        if (
            Polygon(current_vertex_position)
            .buffer(-accuracy)
            .distance(environment_line)
            == 0
        ):
            return ["Invalid"]
    else:
        if Polygon(current_vertex_position_buffer).distance(environment_line) == 0:
            return ["Invalid"]
    if Polygon(current_vertex_position).distance(environment_line) > accuracy * 2:
        return ["no_contact"]
    return None


def _store_contact_state(cache_key, result):
    """Cache and return a copy of a contact-state result."""
    _OBTAIN_CONTACT_STATE_CACHE[cache_key] = result
    return list(result)


def obtain_contact_state(
    current_vertex_position,
    profile_environment,
    current_vertex_position_buffer=None,
    accuracy=0.004,
):
    """Classify the contact state of an object pose inside the environment.

    Returns a sorted list such as ``['l1E2', 'V2E1', 'double_contact']``,
    ``['single_contact']`` / ``['double_contact']`` markers included, or one
    of the special states ``['no_contact']`` and ``['Invalid']``.
    """
    cache_key = (
        pose_key(current_vertex_position),
        pose_key(profile_environment),
        None
        if current_vertex_position_buffer is None
        else pose_key(current_vertex_position_buffer),
        accuracy,
    )
    cached = _OBTAIN_CONTACT_STATE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    special = _contact_state_special(
        current_vertex_position,
        profile_environment,
        current_vertex_position_buffer,
        accuracy,
    )
    if special is not None:
        return _store_contact_state(cache_key, special)

    V = current_vertex_position
    vertex_number = len(V)
    E = dict()
    for i in range(len(profile_environment) - 1):
        E[i + 1] = [
            profile_environment[len(profile_environment) - i - 2],
            profile_environment[len(profile_environment) - i - 1],
        ]
    object_edges = [
        LineString([V[i], V[(i + 1) % vertex_number]]) for i in range(vertex_number)
    ]
    object_edge_lengths = [edge.length for edge in object_edges]
    object_points = [Point(vertex) for vertex in V]
    environment_edge_lines = {E_key: LineString(E[E_key]) for E_key in E}
    environment_edge_lengths = {
        E_key: environment_edge_lines[E_key].length for E_key in E
    }

    contact_state_list = []
    _edge_alignment_contacts(
        V,
        E,
        object_points,
        object_edge_lengths,
        environment_edge_lines,
        environment_edge_lengths,
        contact_state_list,
        accuracy,
    )
    _vertex_edge_contacts(
        V, E, object_points, environment_edge_lines, contact_state_list, accuracy
    )

    if len(contact_state_list) == 1:
        contact_state_list.append("single_contact")
    elif len(contact_state_list) == 2:
        contact_state_list.append("double_contact")
    else:
        return _store_contact_state(cache_key, ["Invalid"])
    return _store_contact_state(cache_key, sorted(contact_state_list))


def _edge_alignment_contacts(
    V,
    E,
    object_points,
    object_edge_lengths,
    environment_edge_lines,
    environment_edge_lengths,
    contact_state_list,
    accuracy,
):
    """Detect object edges lying flush on an environment edge (``lxEy`` contacts)."""
    vertex_number = len(V)
    for i in range(vertex_number):
        for E_key in E:
            if (
                abs(
                    np.cross(
                        vector_from_to(V[i], V[(i + 1) % vertex_number]),
                        vector_from_to(E[E_key][0], E[E_key][1]),
                    )
                    / (object_edge_lengths[i] * environment_edge_lengths[E_key])
                )
                > 0.017
            ):
                continue
            if (
                object_points[i].distance(environment_edge_lines[E_key]) < accuracy
                and object_points[(i + 1) % vertex_number].distance(
                    environment_edge_lines[E_key]
                )
                < accuracy
            ):
                contact_state_list.append("l" + str(i + 1) + "E" + str(E_key))
            else:
                temp_point0 = [
                    V[i][0] + (V[(i + 1) % vertex_number][0] - V[i][0]) / 10 * 3,
                    V[i][1] + (V[(i + 1) % vertex_number][1] - V[i][1]) / 10 * 2,
                ]
                if (
                    object_points[i].distance(environment_edge_lines[E_key]) < accuracy
                    and Point(temp_point0).distance(environment_edge_lines[E_key])
                    < accuracy
                ):
                    contact_state_list.append("l" + str(i + 1) + "E" + str(E_key))
                else:
                    temp_point1 = [
                        V[i][0] + (V[(i + 1) % vertex_number][0] - V[i][0]) / 10 * 8,
                        V[i][1] + (V[(i + 1) % vertex_number][1] - V[i][1]) / 10 * 8,
                    ]
                    if (
                        object_points[(i + 1) % vertex_number].distance(
                            environment_edge_lines[E_key]
                        )
                        < accuracy
                        and Point(temp_point1).distance(environment_edge_lines[E_key])
                        < accuracy
                    ):
                        contact_state_list.append("l" + str(i + 1) + "E" + str(E_key))


def _vertex_edge_contacts(
    V, E, object_points, environment_edge_lines, contact_state_list, accuracy
):
    """Detect object vertices touching an environment edge (``VxEy`` contacts)."""
    vertex_number = len(V)
    for i in range(vertex_number):
        for E_key in E:
            if ("l" + str(i + 1) + "E" + str(E_key)) not in contact_state_list and (
                "l" + str((i - 1) % vertex_number + 1) + "E" + str(E_key)
            ) not in contact_state_list:
                if object_points[i].distance(environment_edge_lines[E_key]) < accuracy:
                    contact_state_list.append("V" + str(i + 1) + "E" + str(E_key))


def contact_covers(
    principle_contact_state1, principle_contact_state2, object_edge_number
):
    """Whether one principle contact covers another on the same environment edge."""
    if principle_contact_state1 == principle_contact_state2:
        return False
    elif (
        principle_contact_state1[principle_contact_state1.index("E") : :]
        != principle_contact_state2[principle_contact_state2.index("E") : :]
    ):
        return False
    elif principle_contact_state1[0] == "V" and principle_contact_state2[0] == "l":
        return False
    elif principle_contact_state1[0] == principle_contact_state2[0]:
        return False
    elif (
        int(principle_contact_state1[1 : principle_contact_state1.index("E")])
        % object_edge_number
        + 1
    ) == int(principle_contact_state2[1 : principle_contact_state2.index("E")]):
        return True
    elif int(principle_contact_state1[1 : principle_contact_state1.index("E")]) == int(
        principle_contact_state2[1 : principle_contact_state2.index("E")]
    ):
        return True
    else:
        return False


def _principles_only(contact_state):
    """Copy of a contact state without its single/double marker element."""
    principles = contact_state[:]
    for marker in ("single_contact", "double_contact"):
        if marker in principles:
            principles.remove(marker)
    return principles


def _containment_map(principles2, principles1, object_edge_number):
    """For each principle in ``principles2``, the unique principles of
    ``principles1`` that cover it (empty when covered directly)."""
    contain_list = dict()
    for principle_contact in principles2:
        if principle_contact in principles1:
            continue
        contain_list[principle_contact] = []
        for principle_contact_state_1 in principles1:
            if (
                contact_covers(
                    principle_contact_state_1, principle_contact, object_edge_number
                )
                == True
            ):
                contain_list[principle_contact].append(principle_contact_state_1)
    return contain_list


def _containment_conflict(principles, contain_list):
    """Whether two contained principles share their covering contact."""
    for principle_contact in principles:
        for principle_contact0 in principles:
            if principle_contact0 == principle_contact:
                continue
            if (
                principle_contact in contain_list
                and principle_contact0 in contain_list
                and set(contain_list[principle_contact]).intersection(
                    set(contain_list[principle_contact0])
                )
                != set()
            ):
                return True
    return False


def is_less_constrained(contact_state1, contact_state2, object_edge_number):
    """Whether ``contact_state1`` is at least as constrained as ``contact_state2``."""
    if sorted(contact_state1) == sorted(contact_state2):
        return False
    temp_contact_state1 = _principles_only(contact_state1)
    temp_contact_state2 = _principles_only(contact_state2)
    if len(temp_contact_state1) < len(temp_contact_state2):
        return False
    contain_list = _containment_map(
        temp_contact_state2, temp_contact_state1, object_edge_number
    )
    satisfying_principle_contact_number = 0
    for principle_contact in temp_contact_state2:
        if principle_contact in temp_contact_state1:
            satisfying_principle_contact_number += 1
        elif len(contain_list[principle_contact]) == 1:
            satisfying_principle_contact_number += 1
    if satisfying_principle_contact_number == len(
        temp_contact_state2
    ) and not _containment_conflict(temp_contact_state2, contain_list):
        return True
    return False


# ---------------------------------------------------------------------------
# Configuration search for a desired contact state
# ---------------------------------------------------------------------------


def find_pose_for_contact_state(
    current_object_vertex,
    environment,
    target_contact_state,
    scope=[[-0.1, -0.1], [3.1, -0.1], [3.1, 3.1], [-0.1, 3.1]],
):
    """Search an object configuration realising ``target_contact_state``.

    Memoised on exact inputs; recursive sub-searches share the same cache.
    """
    cache_key = (
        pose_key(current_object_vertex),
        pose_key(environment),
        tuple(target_contact_state),
        pose_key(scope),
    )
    cached = _FINDING_CONFIGURATION_CACHE.get(cache_key)
    if cached is not None:
        return False if cached is False else [list(vertex) for vertex in cached]

    result = _search_contact_pose(
        current_object_vertex, environment, target_contact_state, scope
    )
    _FINDING_CONFIGURATION_CACHE[cache_key] = result
    return False if result is False else [list(vertex) for vertex in result]


def _search_contact_pose(
    current_object_vertex, environment, target_contact_state, scope
):
    """Actual search behind :func:`find_pose_for_contact_state`."""
    if target_contact_state == ["Invalid"] or target_contact_state == ["no_contact"]:
        return False
    if "single_contact" in target_contact_state:
        return _search_single_contact_pose(
            current_object_vertex, environment, target_contact_state, scope
        )
    return _search_double_contact_pose(
        current_object_vertex, environment, target_contact_state, scope
    )


def _environment_edge(environment, environment_index):
    """Environment edge labelled ``E<environment_index>`` (reversed indexing)."""
    return [
        environment[len(environment) - environment_index - 1],
        environment[len(environment) - environment_index],
    ]


def _translate_vertices(vertices, distance, direction):
    """Translate every vertex by ``distance`` along ``direction``."""
    return [
        [vertex[0] + distance * direction[0], vertex[1] + distance * direction[1]]
        for vertex in vertices
    ]


def _validated_pose(pose, environment, target_contact_state, scope):
    """``pose`` when it realises ``target_contact_state`` inside ``scope``."""
    if sorted(obtain_contact_state(pose, environment)) == sorted(target_contact_state):
        if Polygon(pose).within(Polygon(scope)) == True:
            return pose
    return None


def _search_single_contact_pose(
    current_object_vertex, environment, target_contact_state, scope
):
    """Search a pose mating one object edge/vertex with one environment edge."""
    temp_target_contact_state = target_contact_state[:]
    temp_target_contact_state.remove("single_contact")
    mating_label = temp_target_contact_state[0]
    if mating_label[0] == "l":
        pose = _mate_object_edge(
            current_object_vertex,
            environment,
            target_contact_state,
            mating_label,
            scope,
        )
        if pose is not None:
            return pose
    if mating_label[0] == "V":
        pose = _mate_object_vertex(
            current_object_vertex,
            environment,
            target_contact_state,
            mating_label,
            scope,
        )
        if pose is not None:
            return pose
    return False


def _mate_object_edge(
    current_object_vertex, environment, target_contact_state, mating_label, scope
):
    """Rotate an object edge parallel to its environment edge, mate it, and
    slide along the edge (with a 180-degree flip retry)."""
    vertex_number = len(current_object_vertex)
    mating_edge_index = int(mating_label[1 : mating_label.index("E")])
    mating_environment_index = int(mating_label[mating_label.index("E") + 1 : :])
    mating_edge = [
        current_object_vertex[mating_edge_index - 1],
        current_object_vertex[mating_edge_index % vertex_number],
    ]
    mating_environment_edge = _environment_edge(environment, mating_environment_index)
    rotate_angle = angle_between_segments(
        mating_edge[0],
        mating_edge[1],
        mating_environment_edge[0],
        mating_environment_edge[1],
    )
    after_rotation = [
        point_position_after_rotation(vertex, current_object_vertex[0], rotate_angle)
        for vertex in current_object_vertex
    ]
    mating_edge = [
        after_rotation[mating_edge_index - 1],
        after_rotation[mating_edge_index % vertex_number],
    ]
    translating_distance = abs(
        point_line_distance(
            mating_environment_edge[0], mating_environment_edge[1], mating_edge[0]
        )
    )
    translating_direction = vector_from_to(mating_edge[0], mating_edge[1])
    mating_edge_length = LineString(mating_edge).length
    translating_direction = [
        translating_direction[1] / mating_edge_length,
        translating_direction[0] / mating_edge_length,
    ]
    if (
        np.dot(
            translating_direction,
            vector_from_to(mating_environment_edge[0], mating_edge[0]),
        )
        > 0
    ):
        translating_direction = [-translating_direction[0], -translating_direction[1]]
    after_translation = _translate_vertices(
        after_rotation, translating_distance, translating_direction
    )
    pose = _validated_pose(after_translation, environment, target_contact_state, scope)
    if pose is not None:
        return pose
    before_translation, translating_direction, mating_edge = _touch_edge_perpendicular(
        after_translation, mating_edge_index, vertex_number, mating_environment_edge
    )
    total_edge_length = (
        LineString(mating_edge).length + LineString(mating_environment_edge).length
    )
    return _slide_mated_edge(
        before_translation,
        translating_direction,
        mating_edge,
        total_edge_length,
        environment,
        target_contact_state,
        scope,
    )


def _touch_edge_perpendicular(
    after_translation, mating_edge_index, vertex_number, mating_environment_edge
):
    """Shift the pose so the mated edge actually touches the environment edge.

    Returns ``(pose, shift_direction, mated_edge)`` for the subsequent slide.
    """
    mating_edge = [
        after_translation[mating_edge_index - 1],
        after_translation[mating_edge_index % vertex_number],
    ]
    translating_distance = LineString(mating_edge).distance(
        LineString(mating_environment_edge)
    )
    mating_edge_direction = vector_from_to(mating_edge[0], mating_edge[1])
    mating_edge_length = LineString(mating_edge).length
    translating_direction = [
        mating_edge_direction[0] / mating_edge_length,
        mating_edge_direction[1] / mating_edge_length,
    ]
    after_translation = _translate_vertices(
        after_translation, translating_distance, translating_direction
    )
    mating_edge = [
        after_translation[mating_edge_index - 1],
        after_translation[mating_edge_index % vertex_number],
    ]
    if LineString(mating_edge).distance(LineString(mating_environment_edge)) != 0:
        translating_direction = [-translating_direction[0], -translating_direction[1]]
        after_translation = _translate_vertices(
            after_translation, 2 * translating_distance, translating_direction
        )
    mating_edge = [
        after_translation[mating_edge_index - 1],
        after_translation[mating_edge_index % vertex_number],
    ]
    return after_translation, translating_direction, mating_edge


def _slide_mated_edge(
    before_translation,
    translating_direction,
    mating_edge,
    total_edge_length,
    environment,
    target_contact_state,
    scope,
):
    """Slide the mated edge along the environment edge (forward, then flipped)."""
    for translation_step in np.append(
        np.arange(0, -total_edge_length, -total_edge_length / 40),
        np.arange(0, total_edge_length, total_edge_length / 40),
    ):
        pose = _validated_pose(
            _translate_vertices(
                before_translation, translation_step, translating_direction
            ),
            environment,
            target_contact_state,
            scope,
        )
        if pose is not None:
            return pose
    # The original for-else always ran its flip branch (the loop has no break).
    before_translation = [
        point_position_after_rotation(vertex, mating_edge[0], 180)
        for vertex in before_translation
    ]
    for translation_step in np.append(
        np.arange(0, -total_edge_length, -total_edge_length / 15),
        np.arange(0, total_edge_length, total_edge_length / 15),
    ):
        pose = _validated_pose(
            _translate_vertices(
                before_translation, translation_step, translating_direction
            ),
            environment,
            target_contact_state,
            scope,
        )
        if pose is not None:
            return pose
    return None


def _mate_object_vertex(
    current_object_vertex, environment, target_contact_state, mating_label, scope
):
    """Move the object vertex onto the environment-edge midpoint and rotate."""
    mating_vertex_index = int(mating_label[1 : mating_label.index("E")])
    mating_environment_index = int(mating_label[mating_label.index("E") + 1 : :])
    mating_vertex = current_object_vertex[mating_vertex_index - 1]
    mating_environment_edge = _environment_edge(environment, mating_environment_index)
    mating_environment_edge_midpoint = [
        (mating_environment_edge[0][0] + mating_environment_edge[1][0]) / 2.0,
        (mating_environment_edge[0][1] + mating_environment_edge[1][1]) / 2.0,
    ]
    shift = vector_from_to(mating_vertex, mating_environment_edge_midpoint)
    after_translation = [
        [vertex[0] + shift[0], vertex[1] + shift[1]] for vertex in current_object_vertex
    ]
    mating_vertex = after_translation[mating_vertex_index - 1]
    for rotation_step in np.append(np.arange(0, 180, 5), np.arange(0, -180, -5)):
        pose = _validated_pose(
            [
                point_position_after_rotation(vertex, mating_vertex, rotation_step)
                for vertex in after_translation
            ],
            environment,
            target_contact_state,
            scope,
        )
        if pose is not None:
            return pose
    return None


def _search_double_contact_pose(
    current_object_vertex, environment, target_contact_state, scope
):
    """Search a pose mating two principle contacts at once."""
    temp_target_contact_state = target_contact_state[:]
    temp_target_contact_state.remove("double_contact")
    state0 = temp_target_contact_state[0]
    state1 = temp_target_contact_state[1]
    if state0 == state1:
        return False
    if (
        contact_covers(state0, state1, len(current_object_vertex)) == True
        or contact_covers(state1, state0, len(current_object_vertex)) == True
    ):
        return False
    if state0[state0.index("E") + 1 : :] == state1[state1.index("E") + 1 : :]:
        return _search_pair_same_edge(
            current_object_vertex,
            environment,
            target_contact_state,
            scope,
            state0,
            state1,
        )
    if state0[0] == "l" and state1[0] == "l":
        return _search_pair_edges_apart(
            current_object_vertex,
            environment,
            target_contact_state,
            scope,
            state0,
            state1,
        )
    return _search_pair_mixed(
        current_object_vertex, environment, target_contact_state, scope, state0, state1
    )


def _same_edge_pair_rejected(current_object_vertex, state0, state1):
    """Whether adjacent/identical object elements reject the same-edge pair."""
    same_kind = (state0[0] == "V" and state1[0] == "V") or (
        state0[0] == "l" and state1[0] == "l"
    )
    adjacent = int(state0[1 : state0.index("E")]) % len(
        current_object_vertex
    ) + 1 == int(state1[1 : state1.index("E")]) or int(
        state1[1 : state1.index("E")]
    ) % len(current_object_vertex) + 1 == int(state0[1 : state0.index("E")])
    return same_kind and adjacent


def _search_pair_same_edge(
    current_object_vertex, environment, target_contact_state, scope, state0, state1
):
    """Both contacts share one environment edge: collapse the bounded hull."""
    if _same_edge_pair_rejected(current_object_vertex, state0, state1):
        return False
    bounded = _bounded_vertices_same_edge(
        current_object_vertex, environment, scope, state0, state1
    )
    if bounded is None:
        return False
    bounded_object_vertex, mating_index_new = bounded
    return _slide_bounded_pair(
        current_object_vertex,
        bounded_object_vertex,
        mating_index_new,
        environment,
        target_contact_state,
        scope,
        state0,
        state1,
    )


def _search_pair_edges_apart(
    current_object_vertex, environment, target_contact_state, scope, state0, state1
):
    """Two edge contacts mating on different environment edges."""
    after_one_mate = find_pose_for_contact_state(
        current_object_vertex, environment, [state0, "single_contact"], scope
    )
    if after_one_mate == False:
        return False
    vertex_number = len(current_object_vertex)
    mating_edge_index = int(state1[1 : state1.index("E")])
    mating_environment_index = int(state1[state1.index("E") + 1 : :])
    mating_edge = [
        after_one_mate[mating_edge_index - 1],
        after_one_mate[mating_edge_index % vertex_number],
    ]
    mating_environment_edge = _environment_edge(environment, mating_environment_index)
    if _edge_pair_link_deviant(mating_edge, mating_environment_edge):
        return False
    translating_distance = abs(
        point_line_distance(
            mating_environment_edge[0], mating_environment_edge[1], mating_edge[0]
        )
    )
    translating_environment_index = int(state0[state0.index("E") + 1 : :])
    translating_environment_edge = _environment_edge(
        environment, translating_environment_index
    )
    translating_direction = vector_from_to(
        translating_environment_edge[0], translating_environment_edge[1]
    )
    translating_environment_edge_length = LineString(
        translating_environment_edge
    ).length
    translating_direction = [
        translating_direction[0] / translating_environment_edge_length,
        translating_direction[1] / translating_environment_edge_length,
    ]
    pose = _validated_pose(
        _translate_vertices(
            after_one_mate, translating_distance, translating_direction
        ),
        environment,
        target_contact_state,
        scope,
    )
    if pose is not None:
        return pose
    pose = _validated_pose(
        _translate_vertices(
            after_one_mate, -translating_distance, translating_direction
        ),
        environment,
        target_contact_state,
        scope,
    )
    if pose is not None:
        return pose
    return False


def _search_pair_mixed(
    current_object_vertex, environment, target_contact_state, scope, state0, state1
):
    """A vertex and an edge contact (in either order) on different edges."""
    if state0[0] == "V" and state1[0] == "l":
        state0, state1 = state1, state0
    after_one_mate = find_pose_for_contact_state(
        current_object_vertex, environment, [state0, "single_contact"], scope
    )
    if after_one_mate == False:
        return False
    rotate_time = 0
    while True:
        mating_vertex_index = int(state1[1 : state1.index("E")])
        mating_environment_index = int(state1[state1.index("E") + 1 : :])
        mating_vertex = after_one_mate[mating_vertex_index - 1]
        mating_environment_edge = _environment_edge(
            environment, mating_environment_index
        )
        translating_environment_index = int(state0[state0.index("E") + 1 : :])
        translating_environment_edge = _environment_edge(
            environment, translating_environment_index
        )
        translating_direction = vector_from_to(
            translating_environment_edge[0], translating_environment_edge[1]
        )
        translating_environment_edge_length = LineString(
            translating_environment_edge
        ).length
        translating_direction = [
            translating_direction[0] / translating_environment_edge_length,
            translating_direction[1] / translating_environment_edge_length,
        ]
        intersect_point = line_intersection_point(
            mating_environment_edge[0],
            mating_environment_edge[1],
            mating_vertex,
            [
                mating_vertex[0] + translating_direction[0],
                mating_vertex[1] + translating_direction[1],
            ],
        )
        try:
            translating_distance = LineString([intersect_point, mating_vertex]).length
        except Exception:
            break
        pose = _validated_pose(
            _translate_vertices(
                after_one_mate, translating_distance, translating_direction
            ),
            environment,
            target_contact_state,
            scope,
        )
        if pose is not None:
            return pose
        pose = _validated_pose(
            _translate_vertices(
                after_one_mate, -translating_distance, translating_direction
            ),
            environment,
            target_contact_state,
            scope,
        )
        if pose is not None:
            return pose
        if state0[0] == "V" and state1[0] == "V" and rotate_time < 360.0 / 1.0:
            rotate_time += 1
            after_one_mate = [
                point_position_after_rotation(
                    vertex, after_one_mate[int(state0[1 : state0.index("E")]) - 1], 1
                )
                for vertex in after_one_mate
            ]
        else:
            break
    return False


def _edge_pair_link_deviant(mating_edge, link):
    """Whether an edge-to-edge link bends more than the 0.017 tolerance."""
    return (
        abs(
            np.cross(
                vector_from_to(mating_edge[0], mating_edge[1]),
                vector_from_to(link[0], link[1]),
            )
        )
        / (LineString(mating_edge).length * LineString(link).length)
        > 0.017
    )


def _bounded_two_edges(current_object_vertex, state0, state1):
    """Bounded hull of two edge contacts on one environment edge."""
    mating_edge_index0 = int(state0[1 : state0.index("E")])
    mating_edge_index1 = int(state1[1 : state1.index("E")])
    mating_edge0 = [
        current_object_vertex[mating_edge_index0 - 1],
        current_object_vertex[mating_edge_index0 % len(current_object_vertex)],
    ]
    mating_edge1 = [
        current_object_vertex[mating_edge_index1 - 1],
        current_object_vertex[mating_edge_index1 % len(current_object_vertex)],
    ]
    mating_edge0_edge1_link = [mating_edge0[1], mating_edge1[0]]
    if _edge_pair_link_deviant(mating_edge0, mating_edge0_edge1_link):
        return None
    if _edge_pair_link_deviant(mating_edge1, mating_edge0_edge1_link):
        return None
    if mating_edge_index0 < mating_edge_index1:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_edge_index0 - 1)]
            + [
                current_object_vertex[mating_edge_index0 - 1],
                current_object_vertex[mating_edge_index1],
            ]
            + current_object_vertex[(mating_edge_index1 + 1) : :]
        )
        mating_index_new = mating_edge_index0
    else:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_edge_index1 - 1)]
            + [
                current_object_vertex[mating_edge_index1 - 1],
                current_object_vertex[mating_edge_index0],
            ]
            + current_object_vertex[(mating_edge_index0 + 1) : :]
        )
        mating_index_new = mating_edge_index1
    return bounded_object_vertex, mating_index_new


def _vertex_pair_covered_by_edge(
    current_object_vertex, environment, scope, state0, state1
):
    """Whether either vertex contact is realisable as an edge contact."""
    vertex_number = len(current_object_vertex)
    candidates = [
        "l" + state0[1::],
        "l"
        + str((int(state0[1 : state0.index("E")]) - 2) % vertex_number + 1)
        + state0[state0.index("E") : :],
        "l" + state1[1::],
        "l"
        + str((int(state1[1 : state1.index("E")]) - 2) % vertex_number + 1)
        + state1[state1.index("E") : :],
    ]
    partners = [state1, state1, state0, state0]
    for candidate, partner in zip(candidates, partners):
        if (
            find_pose_for_contact_state(
                current_object_vertex,
                environment,
                [candidate, partner, "double_contact"],
                scope,
            )
            != False
        ):
            return True
    return False


def _bounded_two_vertices(current_object_vertex, state0, state1):
    """Bounded hull of two vertex contacts on one environment edge."""
    mating_vertex_index0 = int(state0[1 : state0.index("E")])
    mating_vertex_index1 = int(state1[1 : state1.index("E")])
    if mating_vertex_index0 < mating_vertex_index1:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_vertex_index0 - 1)]
            + [
                current_object_vertex[mating_vertex_index0 - 1],
                current_object_vertex[mating_vertex_index1 - 1],
            ]
            + current_object_vertex[mating_vertex_index1::]
        )
        mating_index_new = mating_vertex_index0
    else:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_vertex_index1 - 1)]
            + [
                current_object_vertex[mating_vertex_index1 - 1],
                current_object_vertex[mating_vertex_index0 - 1],
            ]
            + current_object_vertex[mating_vertex_index0::]
        )
        mating_index_new = mating_vertex_index1
    return bounded_object_vertex, mating_index_new


def _bounded_vertex_edge_pair(
    current_object_vertex, environment, scope, state0, state1
):
    """Bounded hull of one vertex and one edge contact on one environment edge."""
    if state0[0] == "l" and state1[0] == "V":
        state0, state1 = state1, state0
    if (
        find_pose_for_contact_state(
            current_object_vertex,
            environment,
            ["l" + state0[1::], state1, "double_contact"],
            scope,
        )
        != False
    ):
        return None
    if (
        find_pose_for_contact_state(
            current_object_vertex,
            environment,
            [
                "l"
                + str(
                    (int(state0[1 : state0.index("E")]) - 2)
                    % len(current_object_vertex)
                    + 1
                )
                + state0[state0.index("E") : :],
                state1,
                "double_contact",
            ],
            scope,
        )
        != False
    ):
        return None
    mating_vertex_index0 = int(state0[1 : state0.index("E")])
    mating_edge_index1 = int(state1[1 : state1.index("E")])
    mating_vertex0 = current_object_vertex[mating_vertex_index0 - 1]
    mating_edge1 = [
        current_object_vertex[mating_edge_index1 - 1],
        current_object_vertex[mating_edge_index1 % len(current_object_vertex)],
    ]
    mating_vertex0_edge1_link = [mating_vertex0, mating_edge1[0]]
    if _edge_pair_link_deviant(mating_edge1, mating_vertex0_edge1_link):
        return None
    if mating_vertex_index0 < mating_edge_index1:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_vertex_index0 - 1)]
            + [
                current_object_vertex[mating_vertex_index0 - 1],
                current_object_vertex[mating_edge_index1],
            ]
            + current_object_vertex[(mating_edge_index1 + 1) : :]
        )
        mating_index_new = mating_vertex_index0
    else:
        bounded_object_vertex = (
            current_object_vertex[0 : max(0, mating_edge_index1 - 1)]
            + [
                current_object_vertex[mating_edge_index1 - 1],
                current_object_vertex[mating_vertex_index0 - 1],
            ]
            + current_object_vertex[(mating_vertex_index0)::]
        )
        mating_index_new = mating_edge_index1
    return bounded_object_vertex, mating_index_new


def _bounded_vertices_same_edge(
    current_object_vertex, environment, scope, state0, state1
):
    """Bounded hull for a same-environment-edge contact pair (None = rejected)."""
    if state0[0] == "l" and state1[0] == "l":
        return _bounded_two_edges(current_object_vertex, state0, state1)
    if state0[0] == "V" and state1[0] == "V":
        if _vertex_pair_covered_by_edge(
            current_object_vertex, environment, scope, state0, state1
        ):
            return None
        return _bounded_two_vertices(current_object_vertex, state0, state1)
    return _bounded_vertex_edge_pair(
        current_object_vertex, environment, scope, state0, state1
    )


def _slide_bounded_pair(
    current_object_vertex,
    bounded_object_vertex,
    mating_index_new,
    environment,
    target_contact_state,
    scope,
    state0,
    state1,
):
    """Mate the bounded hull, then slide it along the shared environment edge."""
    mating_environment_index = int(state1[state1.index("E") + 1 : :])
    mating_environment_edge = _environment_edge(environment, mating_environment_index)
    mating_environment_edge_length = LineString(mating_environment_edge).length
    mating_environment_edge_direction = [
        (mating_environment_edge[1][0] - mating_environment_edge[0][0])
        / mating_environment_edge_length,
        (mating_environment_edge[1][1] - mating_environment_edge[0][1])
        / mating_environment_edge_length,
    ]
    # state0/state1 share their environment-edge suffix inside this branch, so
    # either label yields the same single-contact search as the original.
    bounded_object_vertex_after_moving = find_pose_for_contact_state(
        bounded_object_vertex,
        environment,
        [
            "l" + str(mating_index_new) + "E" + state0[state0.index("E") + 1 : :],
            "single_contact",
        ],
        scope,
    )
    if bounded_object_vertex_after_moving == False:
        return False
    for translating_step in np.append(
        np.arange(
            0, -mating_environment_edge_length, -mating_environment_edge_length / 15.0
        ),
        np.arange(
            0, mating_environment_edge_length, mating_environment_edge_length / 15.0
        ),
    ):
        bounded_after_translation = [
            [
                vertex[0] + translating_step * mating_environment_edge_direction[0],
                vertex[1] + translating_step * mating_environment_edge_direction[1],
            ]
            for vertex in bounded_object_vertex_after_moving
        ]
        if LineString(
            [
                bounded_after_translation[mating_index_new - 1],
                bounded_after_translation[mating_index_new],
            ]
        ).within(LineString(mating_environment_edge).buffer(0.005)):
            delta_translate, _, A_rad = transform_params_move_a(
                bounded_object_vertex[0],
                bounded_object_vertex[1],
                bounded_after_translation[0],
                bounded_after_translation[1],
            )
            after_translation = [
                [vertex[0] + delta_translate[0], vertex[1] + delta_translate[1]]
                for vertex in current_object_vertex
            ]
            after_rotation = [
                point_position_after_rotation(
                    vertex, after_translation[0], A_rad * 180 / pi
                )
                for vertex in after_translation
            ]
            if sorted(obtain_contact_state(after_rotation, environment)) == sorted(
                target_contact_state
            ):
                return after_rotation
    return False


# ---------------------------------------------------------------------------
# Action-parameter search for a contact-state transition
# ---------------------------------------------------------------------------


def _left_current_state(new_contact_state, current_contact_state, searching_used):
    """Whether a searching scan drifted away from the current contact state."""
    return (
        searching_used == True
        and set(new_contact_state) != set(current_contact_state)
        and new_contact_state != ["Invalid"]
    )


def _pose_vertices_matched(target_object_pose, new_vertex_position):
    """Whether every target vertex coincides with the new pose within 0.01."""
    matched = 0
    for k in range(len(target_object_pose)):
        if Point(target_object_pose[k]).distance(Point(new_vertex_position[k])) < 0.01:
            matched += 1
    return matched == len(target_object_pose)


def _tip_rotated(
    old_vertex_position, old_vertex_position_buffer, contact, rotate_step, direction
):
    """Pose and buffer rotated by ``rotate_step`` around ``contact``."""
    sign = rotate_step if direction == "CCW" else -rotate_step
    new_vertex_position = [
        point_position_after_rotation(vertex, contact, sign)
        for vertex in old_vertex_position
    ]
    new_vertex_position_buffer = [
        point_position_after_rotation(vertex, contact, sign)
        for vertex in old_vertex_position_buffer
    ]
    return new_vertex_position, new_vertex_position_buffer


def _tip_bisect(
    old_vertex_position,
    old_vertex_position_buffer,
    contact,
    direction,
    rotate_step,
    profile_environment,
    environment_line,
    target_contact_state,
    current_contact_state,
    searching_used,
):
    """Binary-search the tip step that reaches ``target_contact_state``.

    Returns ``(found_pose_or_None, rotate_step)``; ``rotate_step`` is the last
    probed value, exactly what the original accumulated on a match.
    """
    min_bound = 0
    max_bound = rotate_step
    found = None
    while max_bound - min_bound > 0.0001:
        rotate_step = float(min_bound) + (float(max_bound) - float(min_bound)) / 2.0
        new_vertex_position, new_vertex_position_buffer = _tip_rotated(
            old_vertex_position,
            old_vertex_position_buffer,
            contact,
            rotate_step,
            direction,
        )
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment, new_vertex_position_buffer
        )
        if sorted(new_contact_state) == sorted(target_contact_state):
            found = new_vertex_position
            break
        if _left_current_state(
            new_contact_state, current_contact_state, searching_used
        ):
            break
        if Polygon(new_vertex_position_buffer).distance(environment_line) > 0:
            min_bound = rotate_step
            max_bound = max_bound
        else:
            min_bound = min_bound
            max_bound = rotate_step
    return found, rotate_step


def _tip_target_step(
    target_object_pose,
    new_vertex_position,
    environment_line,
    old_vertex_position,
    accumulate_angle,
    rotate_step,
):
    """One target-pose advance step of the tip scan.

    Returns ``(matched_pose_or_None, stop, old_vertex_position, accumulate_angle)``.
    """
    if Polygon(new_vertex_position).buffer(-0.01).intersects(environment_line) == True:
        return None, True, old_vertex_position, accumulate_angle
    accumulate_angle = accumulate_angle + rotate_step
    old_vertex_position = new_vertex_position
    if _pose_vertices_matched(target_object_pose, new_vertex_position):
        return new_vertex_position, False, old_vertex_position, accumulate_angle
    return None, False, old_vertex_position, accumulate_angle


def _tip_free_step(
    new_vertex_position,
    new_vertex_position_buffer,
    environment_line,
    profile_environment,
    target_contact_state,
    current_contact_state,
    searching_used,
    old_vertex_position,
    old_vertex_position_buffer,
    contact,
    direction,
    rotate_step,
    accumulate_angle,
):
    """One free-search step of the tip scan.

    Returns ``(result_or_None, stop, old_vertex_position, old_vertex_position_buffer,
    accumulate_angle)``; ``result`` is a full return tuple when found.
    """
    if Polygon(new_vertex_position_buffer).distance(environment_line) > 0:
        accumulate_angle = accumulate_angle + rotate_step
        old_vertex_position = new_vertex_position
        old_vertex_position_buffer = new_vertex_position_buffer
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment, new_vertex_position_buffer
        )
        if set(new_contact_state) == set(target_contact_state):
            return (
                (contact, direction, accumulate_angle, new_vertex_position),
                False,
                old_vertex_position,
                old_vertex_position_buffer,
                accumulate_angle,
            )
        stop = _left_current_state(
            new_contact_state, current_contact_state, searching_used
        )
        return (
            None,
            stop,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_angle,
        )
    found, rotate_step = _tip_bisect(
        old_vertex_position,
        old_vertex_position_buffer,
        contact,
        direction,
        rotate_step,
        profile_environment,
        environment_line,
        target_contact_state,
        current_contact_state,
        searching_used,
    )
    if found is not None:
        accumulate_angle = accumulate_angle + rotate_step
        return (
            (contact, direction, accumulate_angle, found),
            False,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_angle,
        )
    return None, True, old_vertex_position, old_vertex_position_buffer, accumulate_angle


def calculate_tip_params(
    current_vertex_position,
    target_contact_state,
    target_object_pose=None,
    profile_environment=[[0, 5], [0, 0], [5, 0]],
    scope=[[-0.1, -0.1], [3.1, -0.1], [3.1, 3.1], [-0.1, 3.1]],
    rotate_step=5,
    searching_used=False,
):
    """Search the tipping motion (pole, direction, angle) reaching a contact state."""
    current_contact_state = obtain_contact_state(
        current_vertex_position, profile_environment
    )
    contact_list = []
    if target_object_pose is not None:
        rotate_step = 1
    ini_rotate_step = rotate_step
    environment_line = LineString(profile_environment)
    buffered_boundary = (
        Polygon(current_vertex_position).buffer(-0.002).boundary.coords[:]
    )
    for vertex in current_vertex_position:
        if Point(vertex).distance(environment_line) < 0.004:
            contact_list.append(vertex)
    for contact in contact_list:
        for direction in ["CCW", "CW"]:
            old_vertex_position = current_vertex_position
            old_vertex_position_buffer = buffered_boundary
            accumulate_angle = 0
            rotate_step = ini_rotate_step
            while True:
                new_vertex_position, new_vertex_position_buffer = _tip_rotated(
                    old_vertex_position,
                    old_vertex_position_buffer,
                    contact,
                    rotate_step,
                    direction,
                )
                if target_object_pose is not None:
                    matched, stop, old_vertex_position, accumulate_angle = (
                        _tip_target_step(
                            target_object_pose,
                            new_vertex_position,
                            environment_line,
                            old_vertex_position,
                            accumulate_angle,
                            rotate_step,
                        )
                    )
                    if matched is not None:
                        return contact, direction, accumulate_angle, matched
                    if stop:
                        break
                else:
                    (
                        result,
                        stop,
                        old_vertex_position,
                        old_vertex_position_buffer,
                        accumulate_angle,
                    ) = _tip_free_step(
                        new_vertex_position,
                        new_vertex_position_buffer,
                        environment_line,
                        profile_environment,
                        target_contact_state,
                        current_contact_state,
                        searching_used,
                        old_vertex_position,
                        old_vertex_position_buffer,
                        contact,
                        direction,
                        rotate_step,
                        accumulate_angle,
                    )
                    if result is not None:
                        return result
                    if stop:
                        break
    return "No Solution"


def _contact_edge_directions(
    current_vertex_position, profile_environment, environment_line, accuracy
):
    """Contact vertices and their contacting environment edges."""
    contact_list = []
    contact_env_edge_list = dict()
    for vertex in current_vertex_position:
        if Point(vertex).distance(environment_line) < 0.004:
            contact_env_edge_list[tuple(vertex)] = []
            contact_list.append(vertex)
            for j in range(len(profile_environment)):
                if (
                    j != len(profile_environment) - 1
                    and Point(vertex).distance(
                        LineString([profile_environment[j], profile_environment[j + 1]])
                    )
                    < accuracy
                ):
                    contact_env_edge_list[tuple(vertex)].append(
                        [profile_environment[j], profile_environment[j + 1]]
                    )
    return contact_list, contact_env_edge_list


def _push_direction_candidates(contact_env_edge_list, contact):
    """Raw push directions along the contacting edges (both orientations)."""
    return [
        [x[1][0] - x[0][0], x[1][1] - x[0][1]]
        for x in contact_env_edge_list[tuple(contact)]
    ] + [
        [-x[1][0] + x[0][0], -x[1][1] + x[0][1]]
        for x in contact_env_edge_list[tuple(contact)]
    ]


def _push_target_step(
    target_object_pose,
    new_vertex_position,
    new_vertex_position_buffer,
    environment_line,
    old_vertex_position,
    old_vertex_position_buffer,
    direction,
    translate_step,
    accumulate_distance,
):
    """One target-pose advance step of the push scan.

    Returns ``(matched_or_None, stop, old_vertex_position,
    old_vertex_position_buffer, accumulate_distance)``.
    """
    if Polygon(new_vertex_position_buffer).distance(environment_line) <= 0:
        return (
            None,
            True,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_distance,
        )
    if Polygon(new_vertex_position).distance(environment_line) > 0.05:
        return (
            None,
            True,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_distance,
        )
    accumulate_distance = accumulate_distance + translate_step
    old_vertex_position = new_vertex_position
    old_vertex_position_buffer = new_vertex_position_buffer
    if _pose_vertices_matched(target_object_pose, new_vertex_position):
        return (
            (direction, accumulate_distance, new_vertex_position),
            False,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_distance,
        )
    return (
        None,
        False,
        old_vertex_position,
        old_vertex_position_buffer,
        accumulate_distance,
    )


def _push_bisect(
    old_vertex_position,
    old_vertex_position_buffer,
    direction,
    translate_step,
    profile_environment,
    environment_line,
    target_contact_state,
    current_contact_state,
    searching_used,
):
    """Binary-search the push step that reaches ``target_contact_state``."""
    min_bound = 0
    max_bound = translate_step
    found = None
    while max_bound - min_bound > 0.0001:
        translate_step = float(min_bound) + (float(max_bound) - float(min_bound)) / 2.0
        new_vertex_position = _translate_vertices(
            old_vertex_position, translate_step, direction
        )
        new_vertex_position_buffer = _translate_vertices(
            old_vertex_position_buffer, translate_step, direction
        )
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment, new_vertex_position_buffer
        )
        if sorted(new_contact_state) == sorted(target_contact_state):
            found = new_vertex_position
            break
        if _left_current_state(
            new_contact_state, current_contact_state, searching_used
        ):
            break
        if Polygon(new_vertex_position_buffer).distance(environment_line) > 0:
            min_bound = translate_step
            max_bound = max_bound
        else:
            min_bound = min_bound
            max_bound = translate_step
    return found, translate_step


def _push_free_step(
    new_vertex_position,
    new_vertex_position_buffer,
    environment_line,
    scope,
    profile_environment,
    target_contact_state,
    current_contact_state,
    searching_used,
    old_vertex_position,
    old_vertex_position_buffer,
    direction,
    translate_step,
    accumulate_distance,
):
    """One free-search step of the push scan.

    Returns ``(result_or_None, stop, old_vertex_position,
    old_vertex_position_buffer, accumulate_distance)``.
    """
    if Polygon(new_vertex_position_buffer).distance(environment_line) > 0:
        if Polygon(new_vertex_position).within(Polygon(scope)) == False:
            return (
                None,
                True,
                old_vertex_position,
                old_vertex_position_buffer,
                accumulate_distance,
            )
        accumulate_distance = accumulate_distance + translate_step
        old_vertex_position = new_vertex_position
        old_vertex_position_buffer = new_vertex_position_buffer
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment, new_vertex_position_buffer
        )
        if set(new_contact_state) == set(target_contact_state):
            return (
                (direction, accumulate_distance, new_vertex_position),
                False,
                old_vertex_position,
                old_vertex_position_buffer,
                accumulate_distance,
            )
        stop = _left_current_state(
            new_contact_state, current_contact_state, searching_used
        )
        return (
            None,
            stop,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_distance,
        )
    found, translate_step = _push_bisect(
        old_vertex_position,
        old_vertex_position_buffer,
        direction,
        translate_step,
        profile_environment,
        environment_line,
        target_contact_state,
        current_contact_state,
        searching_used,
    )
    if found is not None:
        accumulate_distance = accumulate_distance + translate_step
        return (
            (direction, accumulate_distance, found),
            False,
            old_vertex_position,
            old_vertex_position_buffer,
            accumulate_distance,
        )
    return (
        None,
        True,
        old_vertex_position,
        old_vertex_position_buffer,
        accumulate_distance,
    )


def _push_search_one_direction(
    direction,
    current_vertex_position,
    buffered_boundary,
    translate_step,
    target_object_pose,
    profile_environment,
    environment_line,
    scope,
    target_contact_state,
    current_contact_state,
    searching_used,
):
    """Advance along one push direction; returns (direction, distance, pose)."""
    old_vertex_position = current_vertex_position
    old_vertex_position_buffer = buffered_boundary
    accumulate_distance = 0
    iteration = 0
    while True:
        if searching_used == True:
            iteration += 1
            if iteration > 10:
                break
        new_vertex_position = _translate_vertices(
            old_vertex_position, translate_step, direction
        )
        new_vertex_position_buffer = _translate_vertices(
            old_vertex_position_buffer, translate_step, direction
        )
        if target_object_pose is not None:
            (
                result,
                stop,
                old_vertex_position,
                old_vertex_position_buffer,
                accumulate_distance,
            ) = _push_target_step(
                target_object_pose,
                new_vertex_position,
                new_vertex_position_buffer,
                environment_line,
                old_vertex_position,
                old_vertex_position_buffer,
                direction,
                translate_step,
                accumulate_distance,
            )
            if result is not None:
                return result
            if stop:
                break
        else:
            (
                result,
                stop,
                old_vertex_position,
                old_vertex_position_buffer,
                accumulate_distance,
            ) = _push_free_step(
                new_vertex_position,
                new_vertex_position_buffer,
                environment_line,
                scope,
                profile_environment,
                target_contact_state,
                current_contact_state,
                searching_used,
                old_vertex_position,
                old_vertex_position_buffer,
                direction,
                translate_step,
                accumulate_distance,
            )
            if result is not None:
                return result
            if stop:
                break
    return None


def calculate_push_params(
    current_vertex_position,
    target_contact_state,
    target_object_pose=None,
    profile_environment=[[0, 5], [0, 0], [5, 0]],
    scope=[[-0.1, -0.1], [3.1, -0.1], [3.1, 3.1], [-0.1, 3.1]],
    translate_step=0.2,
    searching_used=False,
    accuracy=0.004,
):
    """Search the pushing motion (direction, distance) reaching a contact state."""
    current_contact_state = obtain_contact_state(
        current_vertex_position, profile_environment
    )
    if target_object_pose is not None:
        translate_step = 0.01
    ini_translate_step = translate_step
    environment_line = LineString(profile_environment)
    buffered_boundary = (
        Polygon(current_vertex_position).buffer(-0.002).boundary.coords[:]
    )
    contact_list, contact_env_edge_list = _contact_edge_directions(
        current_vertex_position, profile_environment, environment_line, accuracy
    )
    direction_memory = []
    for contact in contact_list:
        for raw_direction in _push_direction_candidates(contact_env_edge_list, contact):
            if raw_direction in direction_memory:
                continue
            direction_memory.append(raw_direction)
            direction = [
                raw_direction[0] / sqrt(raw_direction[0] ** 2 + raw_direction[1] ** 2),
                raw_direction[1] / sqrt(raw_direction[0] ** 2 + raw_direction[1] ** 2),
            ]
            result = _push_search_one_direction(
                direction,
                current_vertex_position,
                buffered_boundary,
                ini_translate_step,
                target_object_pose,
                profile_environment,
                environment_line,
                scope,
                target_contact_state,
                current_contact_state,
                searching_used,
            )
            if result is not None:
                return result
    return "No Solution"


def _nearest_edge_point(
    current_vertex_position, contact_state_element, profile_environment
):
    """Object endpoint of an edge contact nearest the first environment vertex."""
    edge_vertex_index = int(contact_state_element[1 : contact_state_element.index("E")])
    contact_point = [
        current_vertex_position[edge_vertex_index - 1],
        current_vertex_position[edge_vertex_index % (len(current_vertex_position))],
    ]
    for point in contact_point:
        if Point(point).distance(Point(profile_environment[1])) < 0.01:
            contact_point.remove(point)
    nearest_contact_point = contact_point[0]
    for point in contact_point:
        if Point(point).distance(Point(profile_environment[1])) < Point(
            nearest_contact_point
        ).distance(Point(profile_environment[1])):
            nearest_contact_point = point
    return nearest_contact_point


def _register_contact_edge(
    contact_state_element, contact_point, E, contact_edge, contact_edge_point
):
    """Record the environment edge and contact point of one contact label."""
    for i in range(len(E)):
        if contact_state_element[contact_state_element.index("E") + 1 : :] == str(
            i + 1
        ):
            contact_edge["E" + str(i + 1)] = E[i + 1]
            contact_edge_point["E" + str(i + 1)] = contact_point


def _current_contact_edges(
    current_contact_state,
    current_vertex_position,
    E,
    contact_edge,
    contact_edge_point,
    profile_environment,
):
    """Register the environment edge and point of each current contact."""
    for contact_state_element in current_contact_state:
        if re.match("V", contact_state_element) != None:
            contact_point = current_vertex_position[
                int(contact_state_element[1 : contact_state_element.index("E")]) - 1
            ]
        else:
            contact_point = _nearest_edge_point(
                current_vertex_position, contact_state_element, profile_environment
            )
        _register_contact_edge(
            contact_state_element, contact_point, E, contact_edge, contact_edge_point
        )


def tilting_contact_edges(
    current_vertex_position, target_contact_state, profile_environment
):
    """Match the current double contacts to their environment edges.

    Note: follows the original semantics of temporarily removing (and
    re-appending) ``'double_contact'`` from ``target_contact_state``.
    """
    current_contact_state = obtain_contact_state(
        current_vertex_position, profile_environment
    )
    if "double_contact" not in current_contact_state:
        return "Invalid"
    E = dict()
    for i in range(len(profile_environment) - 1):
        E[i + 1] = [
            profile_environment[len(profile_environment) - i - 2],
            profile_environment[len(profile_environment) - i - 1],
        ]
    current_contact_state.remove("double_contact")
    if _vertex_labels_conflict(current_contact_state, len(current_vertex_position)):
        return "Invalid"
    contact_edge = dict()
    contact_edge_point = dict()
    _current_contact_edges(
        current_contact_state,
        current_vertex_position,
        E,
        contact_edge,
        contact_edge_point,
        profile_environment,
    )
    if "double_contact" in target_contact_state:
        target_contact_state.remove("double_contact")
    if (
        re.match("V", current_contact_state[0]) == None
        and re.match("V", current_contact_state[1]) == None
    ):
        if (
            re.match("V", target_contact_state[0]) == None
            and re.match("V", target_contact_state[1]) == None
        ):
            return "Invalid"
        if not _register_target_edges(
            target_contact_state,
            current_vertex_position,
            E,
            contact_edge,
            contact_edge_point,
        ):
            return "Invalid"
    if "double_contact" not in target_contact_state:
        target_contact_state.append("double_contact")
    return contact_edge_point


def _vertex_labels_conflict(current_contact_state, vertex_number):
    """Whether both current principles match the same vertex label prefix."""
    for i in range(vertex_number):
        if (
            re.match("V" + str(i + 1), current_contact_state[0]) != None
            and re.match("V" + str(i + 1), current_contact_state[1]) != None
        ):
            return True
    return False


def _register_target_edges(
    target_contact_state, current_vertex_position, E, contact_edge, contact_edge_point
):
    """Register the target vertex contacts; False when one misses its edge."""
    for contact_state_element in target_contact_state:
        if re.match("V", contact_state_element) != None:
            contact_point = current_vertex_position[
                int(contact_state_element[1 : contact_state_element.index("E")]) - 1
            ]
            for i in range(len(E)):
                if contact_state_element[
                    contact_state_element.index("E") + 1 : :
                ] == str(i + 1):
                    if Point(contact_point).distance(LineString(E[i + 1])) > 0.004:
                        return False
                    contact_edge["E" + str(i + 1)] = E[i + 1]
                    contact_edge_point["E" + str(i + 1)] = contact_point
    return True


def tilted_vertex_positions(
    contact_edge_point, total_angle, old_vertex_position, profile_environment
):
    """Move the object so that its two contacts tilt by ``total_angle`` degrees.

    Memoised on exact inputs: within one tilting-slide action every grasp
    evaluation replays the same pose sequence, so only the first grasp of
    each angle computes it.
    """
    if isinstance(contact_edge_point, dict):
        cache_key = (
            tuple(
                sorted(
                    (key, (float(point[0]), float(point[1])))
                    for key, point in contact_edge_point.items()
                )
            ),
            float(total_angle),
            pose_key(old_vertex_position),
            pose_key(profile_environment),
        )
        cached = _TILTING_NEXT_CACHE.get(cache_key)
        if cached is not None:
            return [list(vertex) for vertex in cached]
    new_vertex_position = _compute_tilted_vertices(
        contact_edge_point, total_angle, old_vertex_position, profile_environment
    )
    if isinstance(contact_edge_point, dict):
        _TILTING_NEXT_CACHE[cache_key] = [
            list(vertex) for vertex in new_vertex_position
        ]
    return new_vertex_position


def _compute_tilted_vertices(
    contact_edge_point, total_angle, old_vertex_position, profile_environment
):
    """Actual computation behind :func:`tilted_vertex_positions`."""
    E, _E_direction = _tilting_environment_edges(profile_environment)
    E_key_set = sorted([i for i in contact_edge_point])
    Ea_key = int(E_key_set[0][-1])
    Eb_key = int(E_key_set[1][-1])
    Ea_edge_length = Point(E[Ea_key][0]).distance(Point(E[Ea_key][1]))
    Eb_edge_length = Point(E[Eb_key][0]).distance(Point(E[Eb_key][1]))
    # ``Ea_direction`` runs along the edge, ``Eb_direction`` against it
    # (sign convention preserved from the original implementation).
    Ea_direction = [
        (E[Ea_key][1][0] - E[Ea_key][0][0]) / Ea_edge_length,
        (E[Ea_key][1][1] - E[Ea_key][0][1]) / Ea_edge_length,
    ]
    Eb_direction = [
        (E[Eb_key][0][0] - E[Eb_key][1][0]) / Eb_edge_length,
        (E[Eb_key][0][1] - E[Eb_key][1][1]) / Eb_edge_length,
    ]
    intersect_angle_Ea = abs(
        angle_between_segments(
            contact_edge_point[E_key_set[1]],
            contact_edge_point[E_key_set[0]],
            E[int(E_key_set[0][-1])][0],
            E[int(E_key_set[0][-1])][1],
        )
    )
    intersect_angle_Eb = abs(
        angle_between_segments(
            contact_edge_point[E_key_set[0]],
            contact_edge_point[E_key_set[1]],
            E[int(E_key_set[1][-1])][1],
            E[int(E_key_set[1][-1])][0],
        )
    )
    intersect_angleEaEb = abs(
        angle_between_segments(
            E[int(E_key_set[1][-1])][0],
            E[int(E_key_set[1][-1])][1],
            E[int(E_key_set[0][-1])][0],
            E[int(E_key_set[0][-1])][1],
        )
    )
    EaEbcontact_distance = Point(contact_edge_point[E_key_set[1]]).distance(
        Point(contact_edge_point[E_key_set[0]])
    )
    target_intersect_angle_Ea = intersect_angle_Ea - total_angle
    target_intersect_angle_Eb = intersect_angle_Eb + total_angle
    Ebdistance = (
        sin(target_intersect_angle_Ea * pi / 180)
        * EaEbcontact_distance
        / sin(intersect_angleEaEb * pi / 180)
    )
    Eadistance = (
        sin(target_intersect_angle_Eb * pi / 180)
        * EaEbcontact_distance
        / sin(intersect_angleEaEb * pi / 180)
    )
    new_Ea_contact_point = [
        E[int(E_key_set[0][-1])][0][0] + Eadistance * Ea_direction[0],
        E[int(E_key_set[0][-1])][0][1] + Eadistance * Ea_direction[1],
    ]
    new_Eb_contact_point = [
        E[int(E_key_set[0][-1])][0][0] + Ebdistance * Eb_direction[0],
        E[int(E_key_set[0][-1])][0][1] + Ebdistance * Eb_direction[1],
    ]
    delta_translate, D_r, A_r = transform_params_move_a(
        contact_edge_point[E_key_set[0]],
        contact_edge_point[E_key_set[1]],
        new_Ea_contact_point,
        new_Eb_contact_point,
    )
    A_r = A_r * 180 / pi
    new_vertex_position = [
        [
            point_position_after_rotation(
                vertex, contact_edge_point[E_key_set[0]], A_r
            )[0]
            + delta_translate[0],
            point_position_after_rotation(
                vertex, contact_edge_point[E_key_set[0]], A_r
            )[1]
            + delta_translate[1],
        ]
        for vertex in old_vertex_position
    ]
    return new_vertex_position


def _tilting_environment_edges(profile_environment):
    """Cached environment-edge geometry for the tilting-slide motion."""
    key = pose_key(profile_environment)
    cached = _TILTING_ENV_CACHE.get(key)
    if cached is not None:
        return cached
    E = dict()
    E_direction = dict()
    for i in range(len(profile_environment) - 1):
        E[i + 1] = [
            profile_environment[len(profile_environment) - i - 2],
            profile_environment[len(profile_environment) - i - 1],
        ]
        edge_length = Point(E[i + 1][0]).distance(Point(E[i + 1][1]))
        E_direction[i + 1] = [
            (E[i + 1][1][0] - E[i + 1][0][0]) / edge_length,
            (E[i + 1][1][1] - E[i + 1][0][1]) / edge_length,
        ]
    cached = (E, E_direction)
    _TILTING_ENV_CACHE[key] = cached
    return cached


def _tilt_bisect(
    contact_edge_point,
    current_vertex_position,
    rotate_angle_base,
    rotate_step0,
    direction,
    profile_environment,
    environment_line,
    target_contact_state,
    current_contact_state,
    searching_used,
):
    """Binary-search the tilt step that reaches ``target_contact_state``.

    Returns ``(rotate_angle, pose)`` on success, ``'No Solution'`` when the
    motion degenerates, or ``None`` when the scan must stop.
    """
    min_bound = 0
    max_bound = rotate_step0
    while max_bound - min_bound > 0.0001:
        rotate_step0 = float(min_bound) + (float(max_bound) - float(min_bound)) / 2.0
        if direction == "+":
            rotate_angle = rotate_angle_base + rotate_step0
        else:
            rotate_angle = rotate_angle_base - rotate_step0
        try:
            new_vertex_position = tilted_vertex_positions(
                contact_edge_point,
                rotate_angle,
                current_vertex_position,
                profile_environment,
            )
        except Exception:
            return "No Solution"
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment
        )
        if sorted(new_contact_state) == sorted(target_contact_state):
            return rotate_angle, new_vertex_position
        if _left_current_state(
            new_contact_state, current_contact_state, searching_used
        ):
            temp_new_contact_state = new_contact_state[:]
            if "double_contact" not in temp_new_contact_state:
                return "No Solution"
            temp_new_contact_state.remove("double_contact")
            if (
                temp_new_contact_state[0][0] == "V"
                and temp_new_contact_state[1][0] == "V"
            ):
                break
        if (
            Polygon(new_vertex_position).buffer(-0.002).crosses(environment_line)
            == False
        ):
            min_bound = rotate_step0
            max_bound = max_bound
        else:
            min_bound = min_bound
            max_bound = rotate_step0
    return None


def _tilt_target_step(target_object_pose, new_vertex_position, environment_line):
    """One target-pose step of the tilting scan; returns (matched, stop)."""
    if Polygon(new_vertex_position).buffer(-0.002).crosses(environment_line) == True:
        return False, True
    return _pose_vertices_matched(target_object_pose, new_vertex_position), False


def _tilt_free_step(
    new_vertex_position,
    profile_environment,
    target_contact_state,
    current_contact_state,
    searching_used,
    environment_line,
    contact_edge_point,
    current_vertex_position,
    A_r,
    rotate_step_real,
    rotate_step0,
    direction,
):
    """One free-search step of the tilting scan.

    Returns ``(result_or_None, stop)``; ``result`` may be ``'No Solution'``.
    """
    if Polygon(new_vertex_position).buffer(-0.002).crosses(environment_line) == False:
        new_contact_state = obtain_contact_state(
            new_vertex_position, profile_environment
        )
        if set(new_contact_state) == set(target_contact_state):
            return (A_r, new_vertex_position), False
        stop = _left_current_state(
            new_contact_state, current_contact_state, searching_used
        )
        return None, stop
    result = _tilt_bisect(
        contact_edge_point,
        current_vertex_position,
        A_r - rotate_step_real,
        rotate_step0,
        direction,
        profile_environment,
        environment_line,
        target_contact_state,
        current_contact_state,
        searching_used,
    )
    if result == "No Solution" or result is not None:
        return result, False
    return None, True


def calculate_tilting_params(
    current_vertex_position,
    target_contact_state,
    target_object_pose=None,
    profile_environment=[[0, 5], [0, 0], [5, 0]],
    scope=[[-0.1, -0.1], [3.1, -0.1], [3.1, 3.1], [-0.1, 3.1]],
    rotate_step=30,
    searching_used=False,
):
    """Search the tilting-slide rotation reaching a contact state."""
    current_contact_state = obtain_contact_state(
        current_vertex_position, profile_environment
    )
    print(current_contact_state)
    if target_object_pose is not None:
        rotate_step = 1
    environment_line = LineString(profile_environment)
    contact_edge_point = tilting_contact_edges(
        current_vertex_position, target_contact_state, profile_environment
    )
    for direction in ["+", "-"]:
        A_r = 0
        rotate_step0 = rotate_step
        while True:
            rotate_step_real = (
                abs(rotate_step) if direction == "+" else -abs(rotate_step)
            )
            A_r = A_r + rotate_step_real
            try:
                new_vertex_position = tilted_vertex_positions(
                    contact_edge_point,
                    A_r,
                    current_vertex_position,
                    profile_environment,
                )
            except Exception:
                return "No Solution"
            if target_object_pose is not None:
                matched, stop = _tilt_target_step(
                    target_object_pose, new_vertex_position, environment_line
                )
                if matched:
                    return A_r, new_vertex_position
                if stop:
                    break
            else:
                result, stop = _tilt_free_step(
                    new_vertex_position,
                    profile_environment,
                    target_contact_state,
                    current_contact_state,
                    searching_used,
                    environment_line,
                    contact_edge_point,
                    current_vertex_position,
                    A_r,
                    rotate_step_real,
                    rotate_step0,
                    direction,
                )
                if result == "No Solution":
                    return "No Solution"
                if result is not None:
                    return result
                if stop:
                    break
    return "No Solution"


def _air_move_direction(moving_direction):
    """Unit translation vector for the named free-space direction."""
    return {"up": [0, 1], "down": [0, -1], "left": [-1, 0], "right": [1, 0]}[
        moving_direction
    ]


def _air_move_bisect(
    old_vertex_position,
    direction,
    translate_step,
    profile_environment,
    environment_line,
    target_contact_state,
):
    """Binary-search the free-space step that reaches ``target_contact_state``."""
    min_bound = 0
    max_bound = translate_step
    while max_bound - min_bound > 0.0001:
        translate_step = float(min_bound) + (float(max_bound) - float(min_bound)) / 2.0
        new_vertex_position = _translate_vertices(
            old_vertex_position, translate_step, direction
        )
        if set(obtain_contact_state(new_vertex_position, profile_environment)) == set(
            target_contact_state
        ):
            return translate_step, new_vertex_position
        if (
            Polygon(new_vertex_position).buffer(-0.002).crosses(environment_line)
            == False
        ):
            min_bound = translate_step
            max_bound = max_bound
        else:
            min_bound = min_bound
            max_bound = translate_step
    return None, None


def calculate_air_move_params(
    current_vertex_position,
    target_contact_state,
    target_object_pose=None,
    moving_direction="up",
    profile_environment=[[0, 5], [0, 0], [5, 0]],
    translate_step=0.2,
):
    """Search the free-space translation reaching a contact state."""
    if target_object_pose is not None:
        translate_step = 0.01
    direction = _air_move_direction(moving_direction)
    environment_line = LineString(profile_environment)
    old_vertex_position = current_vertex_position
    accumulate_distance = 0
    while True:
        new_vertex_position = _translate_vertices(
            old_vertex_position, translate_step, direction
        )
        if target_object_pose is not None:
            if (
                Polygon(new_vertex_position).buffer(-0.002).intersects(environment_line)
                == True
            ):
                break
            accumulate_distance = accumulate_distance + translate_step
            old_vertex_position = new_vertex_position
            if _pose_vertices_matched(target_object_pose, new_vertex_position):
                return direction, accumulate_distance, new_vertex_position
        else:
            if (
                Polygon(new_vertex_position).buffer(-0.002).crosses(environment_line)
                == False
            ):
                accumulate_distance = accumulate_distance + translate_step
                old_vertex_position = new_vertex_position
                if set(
                    obtain_contact_state(new_vertex_position, profile_environment)
                ) == set(target_contact_state):
                    return direction, accumulate_distance, new_vertex_position
                found, new_vertex_position = _air_move_bisect(
                    old_vertex_position,
                    direction,
                    translate_step,
                    profile_environment,
                    environment_line,
                    target_contact_state,
                )
                if found is not None:
                    return direction, accumulate_distance + found, new_vertex_position
                break
    return "No Solution"


# ---------------------------------------------------------------------------
# Primitive action application
# ---------------------------------------------------------------------------


def tip_next_vertices(
    current_object_vertex_position, action_parameter, profile_environment
):
    """Object vertices after a tipping action."""
    [rotation_pole, rotation_direction, rotation_angle] = action_parameter
    if rotation_direction == "CCW":
        new_vertex_position = [
            point_position_after_rotation(vertex, rotation_pole, rotation_angle)
            for vertex in current_object_vertex_position
        ]
    else:
        new_vertex_position = [
            point_position_after_rotation(vertex, rotation_pole, -rotation_angle)
            for vertex in current_object_vertex_position
        ]
    return new_vertex_position


def push_next_vertices(
    current_object_vertex_position, action_parameter, profile_environment
):
    """Object vertices after a pushing action."""
    [push_direction, push_distance] = action_parameter
    new_vertex_position = [
        [
            vertex[0] + push_distance * push_direction[0],
            vertex[1] + push_distance * push_direction[1],
        ]
        for vertex in current_object_vertex_position
    ]
    return new_vertex_position


def move_in_air_next_vertices(
    current_object_vertex_position, action_parameter, profile_environment
):
    """Object vertices after a free-space translation."""
    [move_direction, move_distance] = action_parameter
    new_vertex_position = [
        [
            vertex[0] + move_distance * move_direction[0],
            vertex[1] + move_distance * move_direction[1],
        ]
        for vertex in current_object_vertex_position
    ]
    return new_vertex_position


def tilting_next_vertices(
    current_object_vertex_position, action_parameter, profile_environment
):
    """Object vertices after a tilting-slide action."""
    [target_contact_state, A_r] = action_parameter
    contact_edge_point = tilting_contact_edges(
        current_object_vertex_position, target_contact_state, profile_environment
    )
    new_vertex_position = tilted_vertex_positions(
        contact_edge_point, A_r, current_object_vertex_position, profile_environment
    )
    return new_vertex_position


def _rebuild_state_plan(ini_tuple, final_node, parent, previous_action):
    """Backtrack the Dijkstra parent chain into actions and visited states."""
    previous_action_total = []
    contact_state_trajectory = []
    while final_node != ini_tuple:
        previous_action_total.append(previous_action[final_node])
        contact_state_trajectory.append(final_node)
        final_node = parent[final_node]
    return previous_action_total[::-1], xlist(contact_state_trajectory[::-1])


def _try_state(
    initial_vertex_position,
    environment,
    scope,
    search_label,
    potential_contact_state_set,
    seen_states,
):
    """Record one feasible state (dedup on the sorted form, search unsorted)."""
    sorted_candidate = sorted(search_label)
    if tuple(sorted_candidate) in seen_states:
        return
    if (
        find_pose_for_contact_state(
            initial_vertex_position, environment, search_label, scope
        )
        != False
    ):
        seen_states.add(tuple(sorted_candidate))
        potential_contact_state_set.append(sorted_candidate)


def _enumerate_potential_states(environment, initial_vertex_position, scope):
    """Feasible contact states, doubles first (mirrors the original order).

    The pose search receives the *unsorted* label exactly as the original did
    (the principle order changes the double-contact pose search); the sorted
    form is only used for recording and de-duplication.
    """
    object_edge_number = len(initial_vertex_position)
    environment_edge_number = len(environment) - 1
    potential_contact_state_set = []
    seen_states = set()
    for edge_index in range(1, object_edge_number + 1):
        for env_index in range(1, environment_edge_number + 1):
            for kind in ("l", "V"):
                _try_state(
                    initial_vertex_position,
                    environment,
                    scope,
                    [kind + str(edge_index) + "E" + str(env_index), "single_contact"],
                    potential_contact_state_set,
                    seen_states,
                )
            for edge_index2 in range(1, object_edge_number + 1):
                for env_index2 in range(1, environment_edge_number + 1):
                    for kind1, kind2 in (("l", "l"), ("l", "V"), ("V", "V")):
                        _try_state(
                            initial_vertex_position,
                            environment,
                            scope,
                            [
                                kind1 + str(edge_index) + "E" + str(env_index),
                                kind2 + str(edge_index2) + "E" + str(env_index2),
                                "double_contact",
                            ],
                            potential_contact_state_set,
                            seen_states,
                        )
    doubles_first = [s for s in potential_contact_state_set if "double_contact" in s]
    singles_last = [s for s in potential_contact_state_set if "double_contact" not in s]
    return doubles_first + singles_last


def _mixed_transition_ops(state_i, state_j, ops):
    """Push (when sharing a principle) and one-way Tip for a mixed pair."""
    intersection = list(set(state_i).intersection(set(state_j)))
    if intersection != []:
        ops.append(("both", "Push"))
    double_side = None
    if "double_contact" in state_i:
        double_side = _principles_only(state_i)
    if "double_contact" in state_j:
        double_side = _principles_only(state_j)
    if (
        (
            intersection == []
            or (
                "V" in intersection[0]
                and double_side[0][0 : double_side[0].index("E")]
                != double_side[1][0 : double_side[1].index("E")]
            )
        )
        and "double_contact" in state_i
        and "single_contact" in state_j
    ):
        ops.append(("one_way", "Tip"))


def _pair_transition_ops(state_i, state_j):
    """Transition operations for a state pair, applied short-circuit in order.

    Each entry is ``('both'|'one_way', action)``; the caller stops applying
    operations once one reports "already present", mirroring the original
    ``continue`` semantics.
    """
    ops = []
    if "double_contact" in state_i and "double_contact" in state_j:
        principles_i = _principles_only(state_i)
        principles_j = _principles_only(state_j)
        if (
            principles_i[0][0 : principles_i[0].index("E")]
            == principles_i[1][0 : principles_i[1].index("E")]
            or principles_j[0][0 : principles_j[0].index("E")]
            == principles_j[1][0 : principles_j[1].index("E")]
        ):
            ops.append(("both", "Tip"))
        else:
            ops.append(("both", "Tilting-slide"))
    elif "single_contact" in state_i and "single_contact" in state_j:
        ops.append(("both", "Tip"))
    else:
        _mixed_transition_ops(state_i, state_j, ops)
    return ops


def _connect_states_pair(
    next_contact_state,
    action_to_next_contact_state,
    action_cost,
    first_tuple,
    second_tuple,
    action,
):
    """Add symmetric transitions; False when the transition already exists."""
    if (
        _connect_state_one_way(
            next_contact_state,
            action_to_next_contact_state,
            action_cost,
            first_tuple,
            second_tuple,
            action,
        )
        == False
    ):
        return False
    if second_tuple in next_contact_state:
        next_contact_state[second_tuple].append(first_tuple)
        action_to_next_contact_state[second_tuple].append(action)
        action_cost[second_tuple].append(1)
    else:
        next_contact_state[second_tuple] = [first_tuple]
        action_to_next_contact_state[second_tuple] = [action]
        action_cost[second_tuple] = [1]
    return True


def _connect_state_one_way(
    next_contact_state,
    action_to_next_contact_state,
    action_cost,
    first_tuple,
    second_tuple,
    action,
):
    """Add a single directed transition; False when it already exists."""
    if first_tuple in next_contact_state:
        for k0 in range(len(next_contact_state[first_tuple])):
            if (
                next_contact_state[first_tuple][k0] == second_tuple
                and action_to_next_contact_state[first_tuple][k0] == action
            ):
                return False
        next_contact_state[first_tuple].append(second_tuple)
        action_to_next_contact_state[first_tuple].append(action)
        action_cost[first_tuple].append(1)
    else:
        next_contact_state[first_tuple] = [second_tuple]
        action_to_next_contact_state[first_tuple] = [action]
        action_cost[first_tuple] = [1]
    return True


# ---------------------------------------------------------------------------
# Top layer: contact-state graph and Dijkstra plan
# ---------------------------------------------------------------------------


class ContactState:
    """Contact-state graph of an object/environment pair.

    ``next_contact_state`` / ``action_to_next_contact_state`` / ``action_cost``
    map each potential contact state to its neighbours, the action realising
    the transition (Tip / Push / Tilting-slide) and its cost.
    """

    def __init__(self, environment, initial_vertex_position):
        (
            self.contact_state_list,
            self.next_contact_state,
            self.action_to_next_contact_state,
            self.action_cost,
        ) = self.contact_state_map(environment, initial_vertex_position)
        # Dictionaries keyed by the sorted contact-state tuple, mirroring the
        # "first matching key" semantics of the original linear scans.
        self._action_map_by_sorted_state = {}
        self._next_state_map_by_sorted_state = {}
        self._cost_map_by_sorted_state = {}
        for key, action_list in self.action_to_next_contact_state.items():
            sorted_key = tuple(sorted(key))
            if sorted_key not in self._action_map_by_sorted_state:
                self._action_map_by_sorted_state[sorted_key] = action_list
                self._next_state_map_by_sorted_state[sorted_key] = (
                    self.next_contact_state[key]
                )
                self._cost_map_by_sorted_state[sorted_key] = self.action_cost[key]

    def contact_state_map(
        self,
        environment,
        initial_vertex_position,
        scope=[[-0.1, -0.1], [3.1, -0.1], [3.1, 3.1], [-0.1, 3.1]],
    ):
        """Enumerate feasible contact states and their action transitions."""
        potential_contact_state_set = _enumerate_potential_states(
            environment, initial_vertex_position, scope
        )
        next_contact_state = dict()
        action_to_next_contact_state = dict()
        action_cost = dict()
        maps = (next_contact_state, action_to_next_contact_state, action_cost)
        for i in range(len(potential_contact_state_set)):
            for j in range(len(potential_contact_state_set)):
                if i == j:
                    continue
                state_i = potential_contact_state_set[i]
                state_j = potential_contact_state_set[j]
                if (
                    is_less_constrained(state_i, state_j, len(initial_vertex_position))
                    == False
                    and is_less_constrained(
                        state_j, state_i, len(initial_vertex_position)
                    )
                    == False
                ):
                    continue
                ops = _pair_transition_ops(state_i, state_j)
                for op_kind, op_action in ops:
                    if op_kind == "both":
                        added = _connect_states_pair(
                            *maps, tuple(state_i), tuple(state_j), op_action
                        )
                    else:
                        added = _connect_state_one_way(
                            *maps, tuple(state_i), tuple(state_j), op_action
                        )
                    if added == False:
                        break
        return (
            potential_contact_state_set,
            next_contact_state,
            action_to_next_contact_state,
            action_cost,
        )

    def plan_state_sequence(self, ini_contact_state, final_contact_state):
        """Dijkstra search for the cheapest contact-state transition sequence."""
        contact_state_list = [tuple(sorted(state)) for state in self.contact_state_list]
        OPEN_set = {tuple(sorted(ini_contact_state))}
        CLOSED = set()
        past_cost = dict.fromkeys(contact_state_list, float("inf"))
        ini_tuple = tuple(sorted(ini_contact_state))
        past_cost[ini_tuple] = 0
        parent = dict()
        previous_action = dict()
        final_node = None
        while OPEN_set != set():
            open_nodes = list(OPEN_set)
            min_past_cost = past_cost[open_nodes[0]]
            first_node = open_nodes[0]
            for node in open_nodes:
                if past_cost[node] < min_past_cost:
                    min_past_cost = past_cost[node]
                    first_node = node
            OPEN_set.remove(first_node)
            CLOSED.add(first_node)
            if set(first_node) == set(final_contact_state):
                final_node = first_node
                break
            self._relax_neighbours(
                first_node, CLOSED, past_cost, parent, previous_action, OPEN_set
            )
        if final_node is None:
            # mirror the original NameError when the goal is never reached
            raise NameError("final_node")
        return _rebuild_state_plan(ini_tuple, final_node, parent, previous_action)

    def _relax_neighbours(
        self, first_node, CLOSED, past_cost, parent, previous_action, OPEN_set
    ):
        """Relax the outgoing transitions of ``first_node``.

        The original implementation scanned the dictionaries and left the
        previous node's values in place when a node had no outgoing entries;
        the sorted-key lookup below preserves that behaviour (all keys are
        stored sorted, so the first match is unique).
        """
        if first_node not in self._action_map_by_sorted_state:
            return
        first_node_action_set = self._action_map_by_sorted_state[first_node]
        first_node_next_contact_list = self._next_state_map_by_sorted_state[first_node]
        first_node_action_cost = self._cost_map_by_sorted_state[first_node][:]
        for i in range(len(first_node_action_set)):
            if tuple(sorted(first_node_next_contact_list[i])) in CLOSED:
                continue
            tentative_past_cost = past_cost[first_node] + first_node_action_cost[i]
            neighbour = tuple(sorted(first_node_next_contact_list[i]))
            if tentative_past_cost < past_cost[neighbour]:
                past_cost[neighbour] = tentative_past_cost
                parent[neighbour] = first_node
                previous_action[neighbour] = first_node_action_set[i]
                OPEN_set.add(neighbour)


# ---------------------------------------------------------------------------
# Middle layer: contact-state transitions to object poses
# ---------------------------------------------------------------------------


def _plan_tip_action(
    begin_object_vertex_position,
    contact_label,
    profile_environment,
    i,
    is_last,
    final_object_vertex_position,
    repeating_time,
    adjust_action_index,
):
    """Tip parameters for one action step (raises on failure like the original)."""
    if not is_last:
        rotation_pole, rotation_direction, rotation_angle, new_vertex_position = (
            calculate_tip_params(
                begin_object_vertex_position, contact_label, None, profile_environment
            )
        )
        if repeating_time != 0 and i == adjust_action_index:
            rotation_angle = rotation_angle + 10 * random.randint(1, 4)
            if rotation_direction == "CCW":
                # ``bgin_object_vertex_position`` typo preserved from the
                # original code: this legacy branch raises NameError and is
                # reported as infeasible exactly as before.
                new_vertex_position = [
                    point_position_after_rotation(vertex, rotation_pole, rotation_angle)
                    for vertex in bgin_object_vertex_position
                ]
            else:
                new_vertex_position = [
                    point_position_after_rotation(
                        vertex, rotation_pole, -rotation_angle
                    )
                    for vertex in begin_object_vertex_position
                ]
            if (
                obtain_contact_state(new_vertex_position, profile_environment)
                != contact_label
            ):
                raise ValueError("infeasible tip adjustment")
    elif final_object_vertex_position is not None:
        rotation_pole, rotation_direction, rotation_angle, new_vertex_position = (
            calculate_tip_params(
                begin_object_vertex_position,
                contact_label,
                final_object_vertex_position,
                profile_environment,
            )
        )
    else:
        rotation_pole, rotation_direction, rotation_angle, new_vertex_position = (
            calculate_tip_params(
                begin_object_vertex_position, contact_label, None, profile_environment
            )
        )
    return [rotation_pole, rotation_direction, rotation_angle], new_vertex_position


def _plan_push_action(
    begin_object_vertex_position,
    contact_label,
    profile_environment,
    i,
    is_last,
    final_object_vertex_position,
    repeating_time,
    adjust_action_index,
):
    """Push parameters for one action step (raises on failure like the original)."""
    if not is_last:
        push_direction, push_distance, new_vertex_position = calculate_push_params(
            begin_object_vertex_position, contact_label, None, profile_environment
        )
        if repeating_time != 0 and i == adjust_action_index:
            push_distance = push_distance + 0.2 * random.randint(1, 4)
            new_vertex_position = [
                [
                    vertex[0] + push_distance * push_direction[0],
                    vertex[1] + push_distance * push_direction[1],
                ]
                for vertex in begin_object_vertex_position
            ]
            if (
                obtain_contact_state(new_vertex_position, profile_environment)
                != contact_label
            ):
                raise ValueError("infeasible push adjustment")
    elif final_object_vertex_position is not None:
        push_direction, push_distance, new_vertex_position = calculate_push_params(
            begin_object_vertex_position,
            contact_label,
            final_object_vertex_position,
            profile_environment,
        )
    else:
        push_direction, push_distance, new_vertex_position = calculate_push_params(
            begin_object_vertex_position, contact_label, None, profile_environment
        )
    return [push_direction, push_distance], new_vertex_position


def _plan_tilting_slide_action(
    begin_object_vertex_position,
    contact_label,
    profile_environment,
    i,
    is_last,
    final_object_vertex_position,
    repeating_time,
    adjust_action_index,
):
    """Tilting-slide parameters for one action step (raises on failure)."""
    if not is_last:
        delta_angle, new_vertex_position = calculate_tilting_params(
            begin_object_vertex_position, contact_label, None, profile_environment
        )
        if repeating_time != 0 and i == adjust_action_index:
            random.seed(5)
            if delta_angle > 0:
                delta_angle = delta_angle + 10 * random.randint(1, 4)
            else:
                delta_angle = delta_angle - 10 * random.randint(1, 4)
            contact_edge_point = tilting_contact_edges(
                begin_object_vertex_position, contact_label, profile_environment
            )
            new_vertex_position = tilted_vertex_positions(
                contact_edge_point,
                delta_angle,
                begin_object_vertex_position,
                profile_environment,
            )
            if (
                obtain_contact_state(new_vertex_position, profile_environment)
                != contact_label
            ):
                raise ValueError("infeasible tilting adjustment")
    elif final_object_vertex_position is not None:
        delta_angle, new_vertex_position = calculate_tilting_params(
            begin_object_vertex_position,
            contact_label,
            final_object_vertex_position,
            profile_environment,
        )
    else:
        delta_angle, new_vertex_position = calculate_tilting_params(
            begin_object_vertex_position, contact_label, None, profile_environment
        )
    return [contact_label, delta_angle], new_vertex_position


def object_pose_plan(
    initial_object_vertex_position,
    final_object_vertex_position,
    action_list,
    contact_state_trajectory,
    profile_environment,
    repeating_time=0,
):
    """Realise an action sequence as concrete object poses and parameters."""
    begin_object_vertex_position = initial_object_vertex_position
    action_parameter = []
    object_pose_trajectory = []
    if repeating_time != 0 and len(action_list) <= 1:
        return "Infeasible"
    adjust_action_index = None
    if repeating_time != 0 and len(action_list) > 1:
        random.seed(5)
        adjust_action_index = random.randint(0, len(action_list) - 1)
    planners = {
        "Tip": _plan_tip_action,
        "Push": _plan_push_action,
        "Tilting-slide": _plan_tilting_slide_action,
    }
    for i in range(len(action_list)):
        if action_list[i] not in planners:
            continue
        contact_label = list(contact_state_trajectory[i])
        try:
            parameter, new_vertex_position = planners[action_list[i]](
                begin_object_vertex_position,
                contact_label,
                profile_environment,
                i,
                i == len(action_list) - 1,
                final_object_vertex_position,
                repeating_time,
                adjust_action_index,
            )
            action_parameter.append(parameter)
            object_pose_trajectory.append(new_vertex_position)
            begin_object_vertex_position = new_vertex_position
        except Exception:
            return "Infeasible"
    return action_parameter, object_pose_trajectory


def _contact_pole(vertices, profile_environment):
    """First vertex lying on the buffered environment line (None if none)."""
    for vertex in vertices:
        if (
            Point(vertex).intersects(LineString(profile_environment).buffer(0.01))
            == True
        ):
            return vertex
    return None


def _slide_direction_towards(
    initial_object_vertex_position,
    pole,
    final_pole,
    profile_environment,
    accuracy,
    delta_distance,
):
    """Slide direction along the contacted environment edge towards ``final_pole``."""
    moving_direction_temp = [
        (final_pole[0] - pole[0]) / delta_distance,
        (final_pole[1] - pole[1]) / delta_distance,
    ]
    for j in range(len(profile_environment) - 1):
        if (
            Polygon(initial_object_vertex_position)
            .buffer(accuracy)
            .intersects(
                LineString([profile_environment[j], profile_environment[j + 1]])
            )
            == True
        ):
            break
    contact_env_edge_direction = [
        profile_environment[j + 1][0] - profile_environment[j][0],
        profile_environment[j + 1][1] - profile_environment[j][1],
    ]
    contact_env_edge_length = LineString(
        [profile_environment[j], profile_environment[j + 1]]
    ).length
    contact_env_edge_direction = [
        contact_env_edge_direction[0] / contact_env_edge_length,
        contact_env_edge_direction[1] / contact_env_edge_length,
    ]
    if np.dot(contact_env_edge_direction, moving_direction_temp) > 0:
        return contact_env_edge_direction
    return [-contact_env_edge_direction[0], -contact_env_edge_direction[1]]


def _single_contact_route(
    initial_object_vertex_position,
    final_object_vertex_position,
    initial_contact_state,
    profile_environment,
    pole,
    final_pole,
    accuracy,
):
    """Tip-and-push route between two poses of one single contact state."""
    previous_action_total = []
    contact_state_trajectory = []
    action_parameter_trajectory = []
    object_pose_trajectory = []
    if pole is None or final_pole is None:
        raise NameError("pole")
    delta_angle = angle_between_segments(
        initial_object_vertex_position[0],
        initial_object_vertex_position[1],
        final_object_vertex_position[0],
        final_object_vertex_position[1],
    )
    rotate_direction = "CW" if delta_angle < 0 else "CCW"
    delta_distance = Point(pole).distance(Point(final_pole))
    moving_direction = None
    if delta_distance > 0.001:
        moving_direction = _slide_direction_towards(
            initial_object_vertex_position,
            pole,
            final_pole,
            profile_environment,
            accuracy,
            delta_distance,
        )
    if abs(delta_angle) > 1:
        previous_action_total.append("Tip")
        contact_state_trajectory.append(initial_contact_state)
        action_parameter_trajectory.append([pole, rotate_direction, abs(delta_angle)])
        object_pose_trajectory.append(
            tip_next_vertices(
                initial_object_vertex_position,
                [pole, rotate_direction, abs(delta_angle)],
                profile_environment,
            )
        )
    if delta_distance > 0.001:
        previous_action_total.append("Push")
        contact_state_trajectory.append(initial_contact_state)
        action_parameter_trajectory.append([moving_direction, delta_distance])
        object_pose_trajectory.append(final_object_vertex_position)
    return (
        previous_action_total,
        contact_state_trajectory,
        action_parameter_trajectory,
        object_pose_trajectory,
    )


def plan_within_contact_state(
    initial_object_vertex_position,
    final_object_vertex_position,
    profile_environment,
    accuracy=0.004,
):
    """Plan a straight move between two poses of the same contact state."""
    initial_contact_state = obtain_contact_state(
        initial_object_vertex_position, profile_environment
    )
    final_contact_state = obtain_contact_state(
        final_object_vertex_position, profile_environment
    )
    if initial_contact_state != final_contact_state:
        return False
    final_pole = _contact_pole(final_object_vertex_position, profile_environment)
    pole = _contact_pole(initial_object_vertex_position, profile_environment)
    if "single_contact" in initial_contact_state:
        return _single_contact_route(
            initial_object_vertex_position,
            final_object_vertex_position,
            initial_contact_state,
            profile_environment,
            pole,
            final_pole,
            accuracy,
        )
    delta_angle = angle_between_segments(
        initial_object_vertex_position[0],
        initial_object_vertex_position[1],
        final_object_vertex_position[0],
        final_object_vertex_position[1],
    )
    return (
        ["Tilting-slide"],
        [initial_contact_state],
        [[initial_contact_state, delta_angle]],
        [final_object_vertex_position],
    )
