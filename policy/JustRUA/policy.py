"""Absolute Cartesian control with observation-based replanning every 20 steps."""
from dataclasses import dataclass, replace
import inspect
import json
from math import inf
import os
import time

import numpy as np

from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import CapabilityFailure
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy

from .actor.runtime import EFFORT, routine_effort

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CONTROL_CAP = 20
_QUEUED_POS_ABORT_M = 0.06
_QUEUED_ORI_ABORT_DEG = 25.0


def _env_flag(name, default=False):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name, default, *, minimum=1, maximum=None):
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    value = int(raw.strip())
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        value = maximum
    return value


@dataclass
class PendingMotion:
    planned_steps: int
    actions: tuple
    prior_gripper_goals: dict


class JustRUAPolicy(EefAgentPolicy):
    """One persistent coding conversation per native RoboDojo episode."""

    def __init__(self, *, action_spec, planner, observer, client):
        self.observer = observer
        self._sensor_text = ""
        self._control_cap = _env_int("JUSTRUA_CONTROL_CAP", CONTROL_CAP, minimum=1)
        self._multi_waypoint = _env_flag("JUSTRUA_MULTI_WAYPOINT", False)
        self._max_waypoints = _env_int("JUSTRUA_MAX_WAYPOINTS", 4, minimum=1, maximum=4)
        self._compact_obs = _env_flag("JUSTRUA_COMPACT_OBS", False)
        self._routine_effort = routine_effort()
        self._client_accepts_effort = self._probe_effort_support(client)
        self.last_turn_metrics = {}
        super().__init__(
            planner=planner,
            action_spec=action_spec,
            client=client,
            env={"L4_INSPECT_KEEP_ALL_IMAGES": "1", "L4_INSPECT_USE_RECIPE": "1"},
        )

    @staticmethod
    def _probe_effort_support(client):
        complete_fn = getattr(client, "complete", None)
        if complete_fn is None:
            return False
        try:
            sig = inspect.signature(complete_fn)
        except (TypeError, ValueError):
            return False
        return "effort" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )

    def reset(self):
        # Direct EEF's act() compares an integer counter against this bound.
        self._max_llm_calls = inf
        self._pending = None
        self._execution_feedback = None
        self._obs_count = 0
        self._last_cal_block = None
        self._last_head_pose_lines = None
        self._queued_calls = []
        self._last_obs_depth_s = 0.0
        self._last_curobo_plan_s = 0.0
        self._last_planned_steps = 0
        self._needs_full_effort = True
        self.last_turn_metrics = {}
        super().reset()

    def _system_message(self):
        if self._multi_waypoint:
            action_rule = (
                f"End each decision with 1 to {self._max_waypoints} ordered move_eef calls "
                "in tool_calls (or a single give_up call). Multiple move_eef calls execute "
                "sequentially with live collision-checked planning before each waypoint "
                "(e.g., pre-grasp -> descend -> close gripper -> lift) without intermediate "
                "visual turns; if any waypoint hits the control cap, misses badly, or is "
                "unreachable, remaining waypoints are skipped and you replan from fresh "
                "observations. Pause after grasping or lifting to verify visually. Naming "
                "dimensions of both arms in one move_eef call still moves both arms simultaneously. "
            )
        else:
            action_rule = "End each decision with exactly one robot tool call. "
        return (
            "You control a dual-arm ARX X5 robot. Each observation supplies three "
            "RGB views, predicted depth for those views, robot readings and camera "
            "calibration. The grasp-point state of both arms uses the same 14 "
            "dimensions as move_eef. Specify only absolute world-frame target "
            "dimensions you want to change. Arm joint angles provide read-only "
            "context. You can use native coding tools to inspect the supplied "
            "observations, calculate and keep files for this episode. "
            + action_rule
            + "Only the robot action "
            "advances the environment. There is no decision-turn limit. Each "
            f"move_eef executes at most {self._control_cap} controls from its plan. Any suffix is "
            "discarded. Check the next measured state and arrival error before "
            "planning another move. A longer motion spends more physical steps. "
            "The environment's own remaining step budget "
            "is reported with each observation.\n\n"
            + self.observer.guide
            + "\n\nEmbodiment notes:\n"
            + self.action_spec.docs.strip()
        )

    def _compact_sensor_text(self, text):
        """Deduplicate unchanged static camera calibration & fixed head pose on Turns 2+ (cache-safe)."""
        lines = text.splitlines()
        cal_indices = set()
        cal_lines = []
        head_indices = set()
        head_lines = []
        in_cal = False
        for idx, line in enumerate(lines):
            if line == "Camera calibration for current RGB:":
                in_cal = True
                cal_indices.add(idx)
                cal_lines.append(line)
                continue
            if in_cal:
                if line.startswith("cam_"):
                    cal_indices.add(idx)
                    cal_lines.append(line)
                    continue
                in_cal = False
            if line.startswith(("cam_head_position_env_m=", "cam_head_right_down_forward_env=")):
                head_indices.add(idx)
                head_lines.append(line)
        cal_block = "\n".join(cal_lines) if cal_lines else None
        head_block = "\n".join(head_lines) if head_lines else None
        if self._obs_count == 0:
            self._last_cal_block = cal_block
            self._last_head_pose_lines = head_block
            return text
        drop = set()
        if cal_block is not None and cal_block == self._last_cal_block:
            drop.update(cal_indices)
        elif cal_block is not None:
            self._last_cal_block = cal_block
        if head_block is not None and head_block == self._last_head_pose_lines:
            drop.update(head_indices)
        elif head_block is not None:
            self._last_head_pose_lines = head_block
        if not drop:
            return text
        kept = [line for idx, line in enumerate(lines) if idx not in drop]
        # Collapse any leading blank lines left by stripping the calibration block.
        while kept and not kept[0].strip():
            kept.pop(0)
        return "\n".join(kept)

    def _state_block(self, observation):
        base = super()._state_block(observation)
        if not self._compact_obs or self._obs_count == 0:
            if self._compact_obs:
                self._compact_sensor_text(self._sensor_text)
            return base + "\n\n" + self._sensor_text
        base_lines = base.splitlines()
        compact_lines = []
        for line in base_lines:
            if line.startswith("Instruction:"):
                continue
            if line.startswith("World-frame grasp-point state,"):
                compact_lines.append("EEF state (m, deg):")
            elif line.startswith("Arm joint angles, radians,"):
                compact_lines.append("Arm joints (rad):")
            else:
                compact_lines.append(line)
        sensor = self._compact_sensor_text(self._sensor_text)
        return "\n".join(compact_lines) + ("\n\n" + sensor if sensor else "")

    def _observation_message(self, observation):
        if set(observation.images) != set(CAMERAS):
            raise ValueError("JustRUA requires the head and both wrist RGB cameras.")
        t0 = time.monotonic()
        self._sensor_text, depth_parts = self.observer.enrich(observation)
        wall_enrich_s = time.monotonic() - t0
        obs_timings = getattr(self.observer, "last_timings", None)
        if isinstance(obs_timings, dict) and isinstance(obs_timings.get("depth_total_s"), (int, float)):
            self._last_obs_depth_s = float(obs_timings["depth_total_s"])
        else:
            self._last_obs_depth_s = wall_enrich_s
        # Isaac can return RGBA. The upstream policy's JPEG encoder takes RGB.
        observation = replace(observation, images={k: observation.images[k][..., :3] for k in CAMERAS})
        message = super()._observation_message(observation)
        self._obs_count += 1
        message["content"].extend(depth_parts)
        if self._execution_feedback is not None:
            message["content"][0]["text"] += "\n" + self._execution_feedback
            self._execution_feedback = None
        return message

    def _handle_motion(self, name, arguments, observation):
        if self._pending is not None:
            raise RuntimeError("Confirm the executed motion before requesting a new one.")
        previous_goals = self._gripper_goals.copy()
        previous_targets = dict(self._last_targets)
        t0 = time.monotonic()
        outcome = super()._handle_motion(name, arguments, observation)
        self._last_curobo_plan_s = time.monotonic() - t0
        if outcome.chunk is None:
            self._last_planned_steps = 0
            return outcome
        # Preserve previous arm arrival targets during gripper-only moves inside a queued batch.
        if not self._last_targets and previous_targets and self._multi_waypoint:
            self._last_targets = previous_targets
        planned = len(outcome.chunk.actions)
        self._last_planned_steps = planned
        cap = self._control_cap
        if planned <= cap:
            return outcome
        prefix = tuple(outcome.chunk.actions[:cap])
        self._pending = PendingMotion(planned, prefix, previous_goals)
        trace = {**outcome.chunk.meta.get("trace", {}), "executed_prefix_limit": cap}
        limited = replace(outcome.chunk, actions=prefix, meta={**outcome.chunk.meta, "trace": trace})
        return replace(
            outcome, chunk=limited,
            tool_result=f"Accepted: execute the first {cap} of {planned} controls. "
                        "The rest will not execute, including any gripper change in that suffix.",
        )

    def _queued_arrival_failure(self, observation):
        """Non-destructively inspect previous waypoint arrival error before running next queued call."""
        for arm, target in sorted(self._last_targets.items()):
            measured = self._measured_pose(observation, arm)
            if measured is None:
                continue
            reached = pose.pose_to_values(measured)
            wanted = pose.pose_to_values(target)
            offset_m = float(np.linalg.norm([reached[axis] - wanted[axis] for axis in pose.POSITION_AXES]))
            angle_deg = pose.orientation_error_deg(measured[3:7], target[3:7])
            if offset_m > _QUEUED_POS_ABORT_M or angle_deg > _QUEUED_ORI_ABORT_DEG:
                return f"{arm} missed by {offset_m * 1000:.0f} mm / {angle_deg:.1f} deg"
        return None

    def _flush_queued_calls(self, reason):
        for pending_call in self._queued_calls:
            self._messages.append(self._tool_result(pending_call["id"], f"Skipped: {reason}"))
        self._queued_calls = []

    def _call_client(self, *, repair_attempts):
        use_routine = (
            self._routine_effort is not None
            and self._client_accepts_effort
            and self._obs_count > 1
            and repair_attempts == 0
            and not self._needs_full_effort
        )
        if use_routine:
            return self._client.complete(self._messages, self._tools, effort=self._routine_effort)
        if self._routine_effort is not None and self._client_accepts_effort:
            return self._client.complete(self._messages, self._tools, effort=EFFORT)
        return self._client.complete(self._messages, self._tools)

    def _set_turn_metrics(
        self,
        *,
        obs_depth_s,
        llm_api_s,
        curobo_plan_s,
        planned_steps,
        usage=None,
        client_timing=None,
        queued_waypoint=False,
    ):
        usage = usage or {}
        client_timing = client_timing or {}
        prompt_tokens = usage.get("prompt_tokens")
        if prompt_tokens is None:
            prompt_tokens = client_timing.get("prompt_tokens")
        cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        if cached_tokens is None:
            cached_tokens = client_timing.get("cached_tokens")
        reasoning_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if reasoning_tokens is None:
            reasoning_tokens = client_timing.get("reasoning_tokens")
        self.last_turn_metrics = {
            "obs_depth_s": round(float(obs_depth_s), 4),
            "llm_api_s": round(float(llm_api_s), 4),
            "curobo_plan_s": round(float(curobo_plan_s), 4),
            "open_s": round(float(client_timing.get("open_s") or 0.0), 4),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": reasoning_tokens,
            "native_tool_calls": int(client_timing.get("native_tool_calls") or 0),
            "planned_steps": int(planned_steps),
            "executed_steps": None,
            "queued_waypoint": bool(queued_waypoint),
        }

    def _try_queued_waypoint(self, observation):
        if not self._multi_waypoint or not self._queued_calls:
            return None
        if self._execution_feedback is not None:
            self._flush_queued_calls("previous waypoint truncated at control cap; replan from fresh observation.")
            self._needs_full_effort = True
            return None
        miss = self._queued_arrival_failure(observation)
        if miss is not None:
            self._flush_queued_calls(f"previous waypoint arrival check failed ({miss}); replan from fresh observation.")
            self._needs_full_effort = True
            return None
        call = self._queued_calls.pop(0)
        arguments = json.loads(call["function"]["arguments"])
        outcome = self._handle_motion(call["function"]["name"], arguments, observation)
        self._messages.append(self._tool_result(call["id"], outcome.tool_result))
        if outcome.chunk is not None:
            trace = {
                **outcome.chunk.meta.get("trace", {}),
                "queued_waypoint": True,
                "queued_remaining": len(self._queued_calls),
            }
            chunk = replace(outcome.chunk, meta={**outcome.chunk.meta, "trace": trace})
            self._set_turn_metrics(
                obs_depth_s=0.0,
                llm_api_s=0.0,
                curobo_plan_s=self._last_curobo_plan_s,
                planned_steps=self._last_planned_steps,
                queued_waypoint=True,
            )
            return chunk
        self._flush_queued_calls(f"earlier waypoint in sequence was not accepted ({outcome.tool_result}).")
        self._needs_full_effort = True
        return None

    def act(self, observation):
        if self._calls >= self._max_llm_calls:
            return self._give_up_chunk("LLM call budget exhausted", observation)
        queued_chunk = self._try_queued_waypoint(observation)
        if queued_chunk is not None:
            return queued_chunk
        # If arrival error was large before a normal turn, keep full effort on this recovery turn.
        if self._queued_arrival_failure(observation) is not None:
            self._needs_full_effort = True
        self.prepare(observation)
        self._messages.append(self._observation_message(observation))
        obs_depth_s = self._last_obs_depth_s
        total_llm_api_s = 0.0
        total_curobo_plan_s = 0.0
        repair_attempts = 0
        while True:
            if self._calls >= self._max_llm_calls:
                return self._give_up_chunk("LLM call budget exhausted", observation)
            started = time.monotonic()
            response = self._call_client(repair_attempts=repair_attempts)
            latency_s = time.monotonic() - started
            total_llm_api_s += latency_s
            self._calls += 1
            turn_record = self._record_turn(
                response,
                policy_step=observation.step,
                repair_attempt=repair_attempts,
                latency_s=latency_s,
            )
            client_timing = getattr(self._client, "last_turn_timing", None)
            usage = response.get("usage") or {}
            message = response["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []
            content = message.get("content")
            if not tool_calls:
                turn_record["validation_error"] = (
                    "model returned text without a tool call"
                    if content
                    else "model returned an empty response"
                )
                if content:
                    self._messages.append({"role": "assistant", "content": content})
                    self._messages.append(
                        {"role": "user", "content": "Reply with at least one valid robot tool call."
                         if self._multi_waypoint else "Reply with exactly one tool call from the provided tools."}
                    )
                    repair_attempts += 1
                    if repair_attempts >= 3:
                        raise CapabilityFailure("Model kept failing: no tool call")
                    continue
                self._messages.append(
                    {"role": "user", "content": "The model returned an empty response. "
                     + ("Reply with at least one valid robot tool call."
                        if self._multi_waypoint else "Reply with exactly one tool call from the provided tools.")}
                )
                repair_attempts += 1
                if repair_attempts >= 3:
                    raise CapabilityFailure("Model kept failing: empty response")
                continue

            if not self._multi_waypoint:
                tool_calls = self._normalize_tool_calls(tool_calls)
                if len(tool_calls) != 1:
                    turn_record["validation_error"] = (
                        f"model returned {len(tool_calls)} tool calls; expected exactly one"
                    )
                    raise CapabilityFailure("Model must return exactly one tool call")

            if len(tool_calls) == 1:
                call = tool_calls[0]
                name = call["function"]["name"]
                turn_record["tool"] = name
                try:
                    arguments = json.loads(call["function"]["arguments"])
                except json.JSONDecodeError as error:
                    repair = f"invalid JSON arguments: {error}"
                    turn_record["validation_error"] = repair
                    turn_record["tool_result"] = repair
                    self._append_tool_repair(call, content, repair)
                    repair_attempts += 1
                    if repair_attempts >= 3:
                        raise CapabilityFailure("Model kept failing to produce a valid tool call")
                    continue
                turn_record["arguments"] = arguments
                self._messages.append(
                    {"role": "assistant", "content": content, "tool_calls": tool_calls}
                )
                if self._is_motion_tool(name):
                    outcome = self._handle_motion(name, arguments, observation)
                    total_curobo_plan_s += self._last_curobo_plan_s
                    turn_record["tool_result"] = outcome.tool_result
                    self._messages.append(self._tool_result(call["id"], outcome.tool_result))
                    if outcome.chunk is not None:
                        turn_record["accepted"] = True
                        self._needs_full_effort = False
                        self._set_turn_metrics(
                            obs_depth_s=obs_depth_s,
                            llm_api_s=total_llm_api_s,
                            curobo_plan_s=total_curobo_plan_s,
                            planned_steps=self._last_planned_steps,
                            usage=usage,
                            client_timing=client_timing,
                        )
                        return outcome.chunk
                    self._needs_full_effort = True
                    if outcome.repairable:
                        turn_record["validation_error"] = outcome.tool_result
                        repair_attempts += 1
                        if repair_attempts >= 3:
                            raise CapabilityFailure("Model kept failing to produce a valid tool call")
                    else:
                        turn_record["accepted"] = True
                    continue
                if name == "give_up":
                    turn_record["accepted"] = True
                    turn_record["tool_result"] = f"Acknowledged {name}."
                    self._messages.append(self._tool_result(call["id"], turn_record["tool_result"]))
                    stop_chunk = self._stop_chunk(name, arguments, observation)
                    self._set_turn_metrics(
                        obs_depth_s=obs_depth_s,
                        llm_api_s=total_llm_api_s,
                        curobo_plan_s=total_curobo_plan_s,
                        planned_steps=len(stop_chunk.actions),
                        usage=usage,
                        client_timing=client_timing,
                    )
                    return stop_chunk
                repair = f"unknown tool {name!r}"
                turn_record["validation_error"] = repair
                turn_record["tool_result"] = repair
                self._messages.append(self._tool_result(call["id"], repair))
                repair_attempts += 1
                if repair_attempts >= 3:
                    raise CapabilityFailure("Model kept failing to produce a valid tool call")
                continue

            # Multi-waypoint sequence (2..N ordered move_eef calls)
            self._messages.append(
                {"role": "assistant", "content": content, "tool_calls": tool_calls}
            )
            names = [c["function"]["name"] for c in tool_calls]
            if any(not self._is_motion_tool(n) for n in names):
                repair = "Multi-call sequences may only contain move_eef calls; issue give_up alone."
                turn_record["validation_error"] = repair
                turn_record["tool_result"] = repair
                for c in tool_calls:
                    self._messages.append(self._tool_result(c["id"], repair))
                repair_attempts += 1
                if repair_attempts >= 3:
                    raise CapabilityFailure("Model kept failing to produce a valid tool call")
                continue
            parsed_args = []
            parse_error = None
            for idx, c in enumerate(tool_calls):
                try:
                    parsed_args.append(json.loads(c["function"]["arguments"]))
                except json.JSONDecodeError as error:
                    parse_error = f"invalid JSON arguments in waypoint {idx + 1}: {error}"
                    break
            if parse_error is not None:
                turn_record["validation_error"] = parse_error
                turn_record["tool_result"] = parse_error
                for c in tool_calls:
                    self._messages.append(self._tool_result(c["id"], parse_error))
                repair_attempts += 1
                if repair_attempts >= 3:
                    raise CapabilityFailure("Model kept failing to produce a valid tool call")
                continue
            first_call = tool_calls[0]
            turn_record["tool"] = first_call["function"]["name"]
            turn_record["arguments"] = parsed_args[0]
            outcome = self._handle_motion(first_call["function"]["name"], parsed_args[0], observation)
            total_curobo_plan_s += self._last_curobo_plan_s
            turn_record["tool_result"] = outcome.tool_result
            self._messages.append(self._tool_result(first_call["id"], outcome.tool_result))
            if outcome.chunk is not None:
                turn_record["accepted"] = True
                self._needs_full_effort = False
                queued = tool_calls[1 : self._max_waypoints]
                overflow = tool_calls[self._max_waypoints :]
                self._queued_calls = list(queued)
                for extra in overflow:
                    self._messages.append(
                        self._tool_result(
                            extra["id"],
                            f"Skipped: exceeded max {self._max_waypoints} waypoints per decision.",
                        )
                    )
                trace = {
                    **outcome.chunk.meta.get("trace", {}),
                    "multi_waypoint_batch": len(queued) + 1,
                    "queued_remaining": len(self._queued_calls),
                }
                chunk = replace(outcome.chunk, meta={**outcome.chunk.meta, "trace": trace})
                self._set_turn_metrics(
                    obs_depth_s=obs_depth_s,
                    llm_api_s=total_llm_api_s,
                    curobo_plan_s=total_curobo_plan_s,
                    planned_steps=self._last_planned_steps,
                    usage=usage,
                    client_timing=client_timing,
                )
                return chunk
            for skipped in tool_calls[1:]:
                self._messages.append(
                    self._tool_result(skipped["id"], "Skipped: first waypoint in sequence was not accepted.")
                )
            self._needs_full_effort = True
            if outcome.repairable:
                turn_record["validation_error"] = outcome.tool_result
                repair_attempts += 1
                if repair_attempts >= 3:
                    raise CapabilityFailure("Model kept failing to produce a valid tool call")
            else:
                turn_record["accepted"] = True

    def confirm_executed(self, played):
        pending = self._pending
        if pending is not None and (type(played) is not int or not 0 <= played <= len(pending.actions)):
            raise ValueError("Executed control count is outside the offered prefix.")
        if self.last_turn_metrics:
            self.last_turn_metrics["executed_steps"] = int(played)
        super().confirm_executed(played)
        if pending is None:
            return
        # Planning eagerly latches the requested jaw goal. A discarded gripper
        # phase must not quietly close/open the hand on the following decision.
        self._gripper_goals = pending.prior_gripper_goals
        if played:
            last = pending.actions[played - 1].data
            for arm in ("left", "right"):
                value = float(np.asarray(last[f"{arm}_ee_joint_state"]).item())
                if not np.isfinite(value):
                    raise ValueError("Executed gripper command must be finite.")
                self._gripper_goals[arm] = value
        self._execution_feedback = (
            f"Previous move_eef executed {played} of {pending.planned_steps} controls. "
            "The remaining controls were discarded. Arrival error uses the original target."
        )
        self._pending = None

    def audit_config(self):
        return {
            "policy": "JustRUA", "model": "gpt-6-astra", "effort": "medium",
            "scene": {"init_seed": self._layout_id}, "task": self._task_name,
            "actions": "absolute world-frame move_eef", "max_decisions": None,
            "max_controls_per_motion": self._control_cap, "full_history": True,
            "observations": "three RGB, measured robot and camera state and RGB-predicted depth",
            "coding": "native",
            "multi_waypoint": self._multi_waypoint,
            "compact_obs": self._compact_obs,
            "routine_effort": self._routine_effort,
        }
