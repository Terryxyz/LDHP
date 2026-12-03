#!/usr/bin/env python
"""Framework entry point tying the three planning layers together.

``framework()`` plans a manipulation from an initial object pose to a target
pose:

1. the *top layer* (:class:`ContactState`) enumerates and penalises
   contact-state transitions,
2. the *middle layer* (:func:`object_pose_plan`) turns transitions into
   primitive object actions,
3. the *bottom layer* (``bottom_layer_gripper1`` / ``bottom_layer_gripper2``)
   searches finger gaits and gripper poses that execute the action sequence.

The function returns ``(object_pose_trajectory, gripper_pose_trajectory)`` or
``False`` when no feasible plan is found within the retry budget.
"""

import importlib
import time

import gol
import numpy as np
from top_and_middle_layer import (
    ContactState,
    move_in_air_next_vertices,
    object_pose_plan,
    obtain_contact_state,
    plan_within_contact_state,
    push_next_vertices,
    tilting_next_vertices,
    tip_next_vertices,
)

PUSH_DIRECTIONS = [[0, -1], [-1, 0], [0, 1], [1, 0]]


def _load_bottom_layer(gripper_type):
    """Import the bottom-layer module matching the gripper type."""
    if gripper_type == "Type 1":
        return importlib.import_module("bottom_layer_gripper1")
    return importlib.import_module("bottom_layer_gripper2")


def _first_contact_move(object_vertex_position, profile_environment):
    """Shortest free-space move that establishes contact.

    Returns ``(contact_state, action_parameter, moved_pose)`` exactly like the
    original inline searches, or ``(None, None, None)`` when no contact is
    reached within the 5-unit scan.
    """
    for direction in PUSH_DIRECTIONS:
        for step in np.arange(0, 5, 0.01):
            moved_pose = move_in_air_next_vertices(
                object_vertex_position, [direction, step], profile_environment
            )
            new_state = obtain_contact_state(moved_pose, profile_environment)
            if new_state != ["no_contact"]:
                return new_state, [direction, step], moved_pose
    return None, None, None


def _require_first_contact_move(object_vertex_position, environment, variable_name):
    """Wrap :func:`_first_contact_move`, preserving the original behaviour of
    referencing an unbound variable when no contact is ever reached."""
    contact_state, action_parameter, moved_pose = _first_contact_move(
        object_vertex_position, environment
    )
    if contact_state is None:
        raise NameError(variable_name)
    return contact_state, action_parameter, moved_pose


def _append_final_move(
    action_sequence,
    contact_state_trajectory,
    action_parameter_sequence,
    object_pose_trajectory,
    final_move,
):
    """Extend the four route lists with the within-contact-state closing move."""
    last_actions, last_states, last_parameters, last_poses = final_move
    action_sequence += last_actions
    contact_state_trajectory += last_states
    action_parameter_sequence += last_parameters
    object_pose_trajectory += last_poses
    return (
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
    )


def _air_move_endpoints(
    initial_object_vertex_position,
    target_object_vertex_position,
    environment,
    initial_contact_state,
    target_contact_state,
):
    """Free-space approach/retreat endpoints.

    Returns ``(after_ini, before_end)``; each is ``(contact_state,
    action_parameter, moved_pose)`` or ``None``. The retreat direction is
    negated as in the original."""
    after_ini = None
    before_end = None
    if initial_contact_state == ["no_contact"]:
        after_ini = _require_first_contact_move(
            initial_object_vertex_position, environment, "object_pose_after_ini"
        )
    if target_contact_state == ["no_contact"]:
        retreat_state, retreat_parameter, retreat_pose = _require_first_contact_move(
            target_object_vertex_position, environment, "object_pose_before_end"
        )
        before_end = (
            retreat_state,
            [
                [-retreat_parameter[0][0], -retreat_parameter[0][1]],
                retreat_parameter[1],
            ],
            retreat_pose,
        )
    return after_ini, before_end


def plan_with_air_moves(
    initial_object_vertex_position,
    target_object_vertex_position,
    action_sequence,
    contact_state_trajectory,
    environment,
    repeating_time,
):
    """Extend an in-contact action plan with the free-space moves needed to
    reach contact from the initial pose and to leave contact at the end."""
    initial_contact_state = obtain_contact_state(
        initial_object_vertex_position, environment
    )
    target_contact_state = obtain_contact_state(
        target_object_vertex_position, environment
    )
    after_ini, before_end = _air_move_endpoints(
        initial_object_vertex_position,
        target_object_vertex_position,
        environment,
        initial_contact_state,
        target_contact_state,
    )
    if initial_contact_state != ["no_contact"] and target_contact_state != [
        "no_contact"
    ]:
        base_pose = initial_object_vertex_position
        final_pose = target_object_vertex_position
    elif initial_contact_state == ["no_contact"] and target_contact_state == [
        "no_contact"
    ]:
        base_pose = after_ini[2]
        final_pose = before_end[2]
    elif initial_contact_state == ["no_contact"]:
        base_pose = after_ini[2]
        final_pose = target_object_vertex_position
    else:
        base_pose = initial_object_vertex_position
        final_pose = before_end[2]
    action_parameter_sequence, object_pose_trajectory = object_pose_plan(
        base_pose,
        None,
        action_sequence,
        contact_state_trajectory,
        environment,
        repeating_time,
    )
    (
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
    ) = _append_final_move(
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
        plan_within_contact_state(object_pose_trajectory[-1], final_pose, environment),
    )
    if initial_contact_state == ["no_contact"]:
        action_sequence = ["Move-in-air"] + action_sequence
        contact_state_trajectory = [after_ini[0]] + contact_state_trajectory
        object_pose_trajectory = [after_ini[2]] + object_pose_trajectory
        action_parameter_sequence = [after_ini[1]] + action_parameter_sequence
    if target_contact_state == ["no_contact"]:
        action_sequence = action_sequence + ["Move-in-air"]
        contact_state_trajectory = contact_state_trajectory + [["no_contact"]]
        object_pose_trajectory = object_pose_trajectory + [
            target_object_vertex_position
        ]
        action_parameter_sequence = action_parameter_sequence + [before_end[1]]
    return (
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
    )


def _penalise_transition_costs(
    contact_state0, initial_contact_state, contact_state_trajectory
):
    """Raise the cost of the transitions the previous plan actually used."""
    trajectory = [initial_contact_state] + contact_state_trajectory
    for i in range(len(trajectory) - 1):
        for contact_state_key, contact_state_cost in contact_state0.action_cost.items():
            if tuple(sorted(trajectory[i])) != tuple(sorted(contact_state_key)):
                continue
            for j in range(len(contact_state_cost)):
                if tuple(
                    sorted(contact_state0.next_contact_state[contact_state_key][j])
                ) == tuple(sorted(trajectory[i + 1])):
                    contact_state0.action_cost[contact_state_key][j] += 0.1


def _select_contact_plan(
    contact_state0,
    initial_contact_state,
    target_contact_state,
    contact_state_after_ini,
    contact_state_before_end,
):
    """Dijkstra plan between the states relevant to the current scenario."""
    if initial_contact_state != ["no_contact"] and target_contact_state != [
        "no_contact"
    ]:
        return contact_state0.plan_state_sequence(
            initial_contact_state, target_contact_state
        )
    if initial_contact_state == ["no_contact"] and target_contact_state == [
        "no_contact"
    ]:
        return contact_state0.plan_state_sequence(
            contact_state_after_ini, contact_state_before_end
        )
    if initial_contact_state == ["no_contact"]:
        return contact_state0.plan_state_sequence(
            contact_state_after_ini, target_contact_state
        )
    return contact_state0.plan_state_sequence(
        initial_contact_state, contact_state_before_end
    )


def _split_action_at_index(
    action_sequence,
    contact_state_trajectory,
    action_parameter_sequence,
    object_pose_trajectory,
    unsuitable_action_index,
    environment,
):
    """Duplicate the unsuitable action with halved parameters (retry kind B).

    Mirrors the original block including its reliance on the caller-supplied
    ``unsuitable_action_index`` (NameError when unbound) and the fact that the
    parameter/pose lists are only updated for Tip / Push / Tilting-slide.
    """
    index = unsuitable_action_index
    action_sequence = (
        action_sequence[0:index]
        + [action_sequence[index]]
        + [action_sequence[index]]
        + action_sequence[(index + 1) : :]
    )
    contact_state_trajectory = (
        contact_state_trajectory[0:index]
        + [contact_state_trajectory[index]]
        + [contact_state_trajectory[index]]
        + contact_state_trajectory[(index + 1) : :]
    )
    old_parameters = action_parameter_sequence[:]
    old_poses = object_pose_trajectory[:]
    action = action_sequence[index]
    parameter = old_parameters[index]
    previous_pose = old_poses[index - 1]
    if action == "Tip":
        action_parameter_sequence = (
            old_parameters[0:index]
            + [[parameter[0], parameter[1], parameter[2] / 2.0]]
            + [[parameter[0], parameter[1], parameter[2] / 2.0]]
            + old_parameters[(index + 1) : :]
        )
        object_pose_trajectory = (
            old_poses[0:index]
            + [
                tip_next_vertices(
                    previous_pose, action_parameter_sequence[index], environment
                )
            ]
            + old_poses[index::]
        )
    elif action == "Push":
        action_parameter_sequence = (
            old_parameters[0:index]
            + [[parameter[0], parameter[1] / 2.0]]
            + [[parameter[0], parameter[1] / 2.0]]
            + old_parameters[(index + 1) : :]
        )
        object_pose_trajectory = (
            old_poses[0:index]
            + [
                push_next_vertices(
                    previous_pose, action_parameter_sequence[index], environment
                )
            ]
            + old_poses[index::]
        )
    elif action == "Tilting-slide":
        action_parameter_sequence = (
            old_parameters[0:index]
            + [[parameter[0], parameter[1] / 2.0]]
            + [[parameter[0], parameter[1] / 2.0]]
            + old_parameters[(index + 1) : :]
        )
        object_pose_trajectory = (
            old_poses[0:index]
            + [
                tilting_next_vertices(
                    previous_pose, action_parameter_sequence[index], environment
                )
            ]
            + old_poses[index::]
        )
    return (
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
    )


def _realise_action_sequence(
    initial_object_vertex_position,
    target_object_vertex_position,
    environment,
    repeating_time_kind_A,
    repeating_time_kind_B,
    action_sequence,
    contact_state_trajectory,
    action_parameter_sequence,
    object_pose_trajectory,
    last_big_circ_action_sequence,
    last_big_circ_contact_state_trajectory,
    unsuitable_action_index,
):
    """Produce the action/pose sequences for this retry iteration.

    Raises whatever the underlying planning raises (including the original
    NameError paths), which the caller converts into a retry.
    """
    if repeating_time_kind_A > 0:
        action_sequence = last_big_circ_action_sequence[:]
        contact_state_trajectory = last_big_circ_contact_state_trajectory[:]
    if repeating_time_kind_B == 0:
        return plan_with_air_moves(
            initial_object_vertex_position,
            target_object_vertex_position,
            action_sequence,
            contact_state_trajectory,
            environment,
            repeating_time_kind_A,
        )
    return _split_action_at_index(
        action_sequence,
        contact_state_trajectory,
        action_parameter_sequence,
        object_pose_trajectory,
        unsuitable_action_index,
        environment,
    )


def _first_unsuitable_action(action_sequence, suitable_fcp_list_sequence):
    """Return ``'kind_a'``, the action index to split, or ``None`` if all fit."""
    unsuitable_action_index_set = []
    for i in range(len(action_sequence)):
        if suitable_fcp_list_sequence[i] == []:
            unsuitable_action_index_set.append(i)
        elif len(suitable_fcp_list_sequence[i]) < 20:
            unsuitable_action_index_set.append(i)
    for j in unsuitable_action_index_set:
        if action_sequence[j] == "Move-in-air" or action_sequence[j] == "Push":
            return "kind_a"
    if unsuitable_action_index_set != []:
        return min(unsuitable_action_index_set)
    return None


def _assess_action_feasibility(
    bottom_layer,
    action_sequence,
    action_parameter_sequence,
    object_pose_trajectory_plus_ini,
    feasible_fcp_set,
    initial_object_vertex_position,
    initial_CoM_position,
    environment,
    ini_gripper_pose,
    fcp_set_index_memory,
    gripper_pose_set_index_memory,
    time0,
):
    """Run the bottom-layer grasp assessment for the realised action sequence.

    Returns ``(decision, feasible_fcp_set_list, feasible_gripper_pose_set_list,
    fcp_set_index_memory, gripper_pose_set_index_memory)`` where ``decision``
    is ``'kind_a'``, an action index to split, or ``None``.
    """
    (
        feasible_fcp_set_list,
        fcp_set_index_memory,
        feasible_gripper_pose_set_list,
        gripper_pose_set_index_memory,
    ) = bottom_layer.feasible_pairs_per_pose(
        feasible_fcp_set,
        object_pose_trajectory_plus_ini,
        object_pose_trajectory_plus_ini[0],
        environment,
        fcp_set_index_memory,
        gripper_pose_set_index_memory,
    )
    suitable_fcp_list_sequence, _suitable_fcp_cost_list_sequence = (
        bottom_layer.suitable_pairs_per_action(
            action_sequence,
            action_parameter_sequence,
            object_pose_trajectory_plus_ini,
            feasible_fcp_set_list,
            initial_object_vertex_position,
            initial_CoM_position,
            environment,
        )
    )
    print(time.time() - time0)
    decision = _first_unsuitable_action(action_sequence, suitable_fcp_list_sequence)
    return (
        decision,
        feasible_fcp_set_list,
        feasible_gripper_pose_set_list,
        suitable_fcp_list_sequence,
        fcp_set_index_memory,
        gripper_pose_set_index_memory,
    )


def _execute_gripper_plan(
    bottom_layer,
    action_and_parameter_sequence,
    initial_object_vertex_position,
    ini_gripper_pose,
    environment,
):
    """Expand the bottom-layer node plan into object/gripper trajectories."""
    object_pose_trajectory = [initial_object_vertex_position]
    gripper_pose_trajectory = [ini_gripper_pose]
    for i in range(len(action_and_parameter_sequence)):
        if action_and_parameter_sequence[i][0] == "MoveObject":
            old_object_pose = object_pose_trajectory[-1]
            object_pose_trajectory += bottom_layer.object_trajectory_moveobject(
                old_object_pose,
                action_and_parameter_sequence[i][1],
                action_and_parameter_sequence[i][2],
                environment,
            )
            gripper_pose_trajectory += bottom_layer.gripper_trajectory_moveobject(
                old_object_pose,
                gripper_pose_trajectory[-1],
                action_and_parameter_sequence[i][1],
                action_and_parameter_sequence[i][2],
                environment,
            )
        elif action_and_parameter_sequence[i][1][0] == "MoveGripper":
            object_pose_trajectory.append(object_pose_trajectory[-1])
            gripper_pose_trajectory.append(action_and_parameter_sequence[i][1][1])
        else:
            new_gripper_trajectory = bottom_layer.action_trajectory(
                gripper_pose_trajectory[-1], action_and_parameter_sequence[i][1]
            )
            object_pose_trajectory += [object_pose_trajectory[-1]] * len(
                new_gripper_trajectory
            )
            gripper_pose_trajectory += new_gripper_trajectory
        print(object_pose_trajectory[-1], gripper_pose_trajectory[-1])
    print(len(object_pose_trajectory), len(gripper_pose_trajectory))
    return object_pose_trajectory, gripper_pose_trajectory


def _build_and_search(
    bottom_layer,
    action_sequence,
    action_parameter_sequence,
    object_pose_trajectory_plus_ini,
    feasible_fcp_set_list,
    feasible_gripper_pose_set_list,
    suitable_fcp_list_sequence,
    initial_CoM_position,
    environment,
    ini_gripper_pose,
):
    """Build the gripper-pose maps and search the cheapest action path."""
    gripper_pose_map_moveobject_link_set = bottom_layer.gripper_pose_map_moveobject(
        action_sequence,
        action_parameter_sequence,
        object_pose_trajectory_plus_ini,
        suitable_fcp_list_sequence,
        environment,
    )
    gripper_pose_map_adjustgrasp_link_set = bottom_layer.gripper_pose_map_adjustgrasp(
        object_pose_trajectory_plus_ini,
        feasible_fcp_set_list,
        feasible_gripper_pose_set_list,
        gripper_pose_map_moveobject_link_set,
        ini_gripper_pose,
        environment,
        object_pose_trajectory_plus_ini[0],
        initial_CoM_position,
    )
    return bottom_layer.search_action_path(
        ini_gripper_pose,
        gripper_pose_map_moveobject_link_set,
        gripper_pose_map_adjustgrasp_link_set,
        object_pose_trajectory_plus_ini,
        feasible_fcp_set_list,
        initial_CoM_position,
        environment,
    )


def _retry_step(repeating_time_kind_A, repeating_time_kind_B):
    """Advance to the next retry round (kind B resets, kind A increments)."""
    return repeating_time_kind_A + 1, 0


def _realise_or_retry(
    initial_object_vertex_position,
    target_object_vertex_position,
    environment,
    repeating_time_kind_A,
    repeating_time_kind_B,
    action_sequence,
    contact_state_trajectory,
    action_parameter_sequence,
    object_pose_trajectory,
    last_big_circ_action_sequence,
    last_big_circ_contact_state_trajectory,
    unsuitable_action_index,
):
    """Realise the action sequence for this retry round.

    Returns the four realised sequences, or ``None`` when the attempt raised
    (the caller then advances to the next retry round).
    """
    if repeating_time_kind_B >= 3:
        # The original loop escalated to the next kind_A round once kind_B
        # exhausted its three split attempts (kind_B in {1, 2} split).
        return None
    try:
        return _realise_action_sequence(
            initial_object_vertex_position,
            target_object_vertex_position,
            environment,
            repeating_time_kind_A,
            repeating_time_kind_B,
            action_sequence,
            contact_state_trajectory,
            action_parameter_sequence,
            object_pose_trajectory,
            last_big_circ_action_sequence,
            last_big_circ_contact_state_trajectory,
            unsuitable_action_index,
        )
    except Exception:
        return None


def _apply_retry_decision(
    outcome, repeating_time_kind_A, repeating_time_kind_B, unsuitable_action_index
):
    """Apply a retry outcome ('kind_a' or split index) to the retry counters."""
    if outcome == "kind_a":
        return repeating_time_kind_A + 1, 0, unsuitable_action_index
    return repeating_time_kind_A, repeating_time_kind_B + 1, outcome


def _print_retry_round(repeating_time_kind_A, repeating_time_kind_B):
    """Print the retry-round counters (kept from the original output)."""
    print("repeating_time_kind_A", repeating_time_kind_A)
    print("repeating_time_kind_B", repeating_time_kind_B)


def _plan_with_retries(
    bottom_layer,
    initial_object_vertex_position,
    initial_CoM_position,
    ini_gripper_pose,
    target_object_vertex_position,
    environment,
    feasible_fcp_set,
    action_sequence,
    contact_state_trajectory,
    last_big_circ_action_sequence,
    last_big_circ_contact_state_trajectory,
    fcp_set_index_memory,
    gripper_pose_set_index_memory,
):
    """Execute the planned actions with halved-parameter retries.

    Returns the trajectory pair (or ``None`` trajectories on total failure)
    plus both memory dictionaries."""

    repeating_time_kind_A = 0
    repeating_time_kind_B = 0
    unsuitable_action_index = None
    # Bound only after the first successful realise (kind B >= 1 reads them).
    action_parameter_sequence = None
    object_pose_trajectory = None
    while repeating_time_kind_A < 2:
        _print_retry_round(repeating_time_kind_A, repeating_time_kind_B)
        time0 = time.time()
        realised = _realise_or_retry(
            initial_object_vertex_position,
            target_object_vertex_position,
            environment,
            repeating_time_kind_A,
            repeating_time_kind_B,
            action_sequence,
            contact_state_trajectory,
            action_parameter_sequence,
            object_pose_trajectory,
            last_big_circ_action_sequence,
            last_big_circ_contact_state_trajectory,
            unsuitable_action_index,
        )
        if realised is None:
            repeating_time_kind_A, repeating_time_kind_B = _retry_step(
                repeating_time_kind_A, repeating_time_kind_B
            )
            continue
        (
            action_sequence,
            contact_state_trajectory,
            action_parameter_sequence,
            object_pose_trajectory,
        ) = realised
        print(
            action_sequence,
            contact_state_trajectory,
            action_parameter_sequence,
            object_pose_trajectory,
        )
        outcome, fcp_set_index_memory, gripper_pose_set_index_memory = _retry_or_report(
            bottom_layer,
            action_sequence,
            action_parameter_sequence,
            object_pose_trajectory,
            initial_object_vertex_position,
            initial_CoM_position,
            environment,
            ini_gripper_pose,
            feasible_fcp_set,
            fcp_set_index_memory,
            gripper_pose_set_index_memory,
            time0,
        )
        if outcome[0] == "kind_a" or isinstance(outcome[0], int):
            repeating_time_kind_A, repeating_time_kind_B, unsuitable_action_index = (
                _apply_retry_decision(
                    outcome[0],
                    repeating_time_kind_A,
                    repeating_time_kind_B,
                    unsuitable_action_index,
                )
            )
            continue
        print(outcome[0][0], outcome[0][1])
        trajectories = _execute_gripper_plan(
            bottom_layer,
            outcome[0][1],
            initial_object_vertex_position,
            ini_gripper_pose,
            environment,
        )
        return (
            trajectories[0],
            trajectories[1],
            fcp_set_index_memory,
            gripper_pose_set_index_memory,
        )
    return None, None, fcp_set_index_memory, gripper_pose_set_index_memory


def _retry_or_report(
    bottom_layer,
    action_sequence,
    action_parameter_sequence,
    object_pose_trajectory,
    initial_object_vertex_position,
    initial_CoM_position,
    environment,
    ini_gripper_pose,
    feasible_fcp_set,
    fcp_set_index_memory,
    gripper_pose_set_index_memory,
    time0,
):
    """Assess a realised plan and search the action path when it is sound.

    Returns ``(outcome, fcp_set_index_memory, gripper_pose_set_index_memory)``
    where ``outcome`` is ``'kind_a'``, the action index to split, or the A*
    result tuple.
    """
    (
        decision,
        feasible_fcp_set_list,
        feasible_gripper_pose_set_list,
        suitable_fcp_list,
        fcp_set_index_memory,
        gripper_pose_set_index_memory,
    ) = _assess_action_feasibility(
        bottom_layer,
        action_sequence,
        action_parameter_sequence,
        [initial_object_vertex_position] + object_pose_trajectory,
        feasible_fcp_set,
        initial_object_vertex_position,
        initial_CoM_position,
        environment,
        ini_gripper_pose,
        fcp_set_index_memory,
        gripper_pose_set_index_memory,
        time0,
    )
    if decision == "kind_a":
        return ("kind_a",), fcp_set_index_memory, gripper_pose_set_index_memory
    if decision is not None:
        return (decision,), fcp_set_index_memory, gripper_pose_set_index_memory
    result = _build_and_search(
        bottom_layer,
        action_sequence,
        action_parameter_sequence,
        [initial_object_vertex_position] + object_pose_trajectory,
        feasible_fcp_set_list,
        feasible_gripper_pose_set_list,
        suitable_fcp_list,
        initial_CoM_position,
        environment,
        ini_gripper_pose,
    )
    if result == False:
        # A* found no path: the original escalated to the next kind_A round.
        return ("kind_a",), fcp_set_index_memory, gripper_pose_set_index_memory
    return (result,), fcp_set_index_memory, gripper_pose_set_index_memory


def _prepare_framework(
    initial_object_vertex_position,
    target_object_vertex_position,
    environment,
    gripper_type,
    mu_gripper,
    mu_environment,
):
    """Common setup; returns bottom layer, finger pairs and both contact states."""
    bottom_layer = _load_bottom_layer(gripper_type)
    gol.set_value("mu_environment", mu_environment)
    gol.set_value("mu_gripper", mu_gripper)
    feasible_fcp_set = bottom_layer.feasible_finger_pairs(
        initial_object_vertex_position
    )
    initial_contact_state = obtain_contact_state(
        initial_object_vertex_position, environment
    )
    target_contact_state = obtain_contact_state(
        target_object_vertex_position, environment
    )
    return bottom_layer, feasible_fcp_set, initial_contact_state, target_contact_state


def _initial_air_moves(
    initial_contact_state,
    target_contact_state,
    environment,
    initial_object_vertex_position,
    target_object_vertex_position,
):
    """Locate the free-space approach/retreat contact states.

    Returns ``(contact_state_after_ini, contact_state_before_end)``; raises
    NameError (matching the original unbound-variable behaviour) when no
    contact is ever reached."""
    contact_state_after_ini = None
    contact_state_before_end = None
    if initial_contact_state == ["no_contact"]:
        contact_state_after_ini, _parameter, _pose = _first_contact_move(
            initial_object_vertex_position, environment
        )
        if contact_state_after_ini is None:
            raise NameError("contact_state_after_ini")
    if target_contact_state == ["no_contact"]:
        contact_state_before_end, _parameter, _pose = _first_contact_move(
            target_object_vertex_position, environment
        )
        if contact_state_before_end is None:
            raise NameError("contact_state_before_end")
    return contact_state_after_ini, contact_state_before_end


def framework(
    initial_object_vertex_position,
    initial_CoM_position,
    ini_gripper_pose,
    target_object_vertex_position,
    target_finger_position,
    environment,
    gripper_type,
    mu_gripper,
    mu_environment,
):
    """Plan object and gripper trajectories from start to target pose."""
    bottom_layer, feasible_fcp_set, initial_contact_state, target_contact_state = (
        _prepare_framework(
            initial_object_vertex_position,
            target_object_vertex_position,
            environment,
            gripper_type,
            mu_gripper,
            mu_environment,
        )
    )
    action_sequence_memory = []
    contact_state_trajectory_memory = []
    fcp_set_index_memory = dict()
    gripper_pose_set_index_memory = dict()
    contact_state_after_ini, contact_state_before_end = _initial_air_moves(
        initial_contact_state,
        target_contact_state,
        environment,
        initial_object_vertex_position,
        target_object_vertex_position,
    )

    top_layer_iteration = 0
    time_x = time.time()
    contact_state0 = ContactState(environment, initial_object_vertex_position)
    print(time.time() - time_x)
    while top_layer_iteration < 30:
        if top_layer_iteration != 0:
            _penalise_transition_costs(
                contact_state0, initial_contact_state, contact_state_trajectory
            )
        action_sequence, contact_state_trajectory = _select_contact_plan(
            contact_state0,
            initial_contact_state,
            target_contact_state,
            contact_state_after_ini,
            contact_state_before_end,
        )
        if (
            action_sequence in action_sequence_memory
            and contact_state_trajectory in contact_state_trajectory_memory
        ):
            continue

        last_big_circ_action_sequence = action_sequence[:]
        action_sequence_memory.append(action_sequence[:])
        last_big_circ_contact_state_trajectory = contact_state_trajectory[:]
        contact_state_trajectory_memory.append(contact_state_trajectory[:])

        print(action_sequence)
        print(contact_state_trajectory)

        (
            object_pose_trajectory,
            gripper_pose_trajectory,
            fcp_set_index_memory,
            gripper_pose_set_index_memory,
        ) = _plan_with_retries(
            bottom_layer,
            initial_object_vertex_position,
            initial_CoM_position,
            ini_gripper_pose,
            target_object_vertex_position,
            environment,
            feasible_fcp_set,
            action_sequence,
            contact_state_trajectory,
            last_big_circ_action_sequence,
            last_big_circ_contact_state_trajectory,
            fcp_set_index_memory,
            gripper_pose_set_index_memory,
        )
        if object_pose_trajectory is not None:
            return object_pose_trajectory, gripper_pose_trajectory
        top_layer_iteration += 1
    return False
