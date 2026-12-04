from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, TypedDict, Union
from lexsi_sdk.common.xai_uris import GUARDRAILS_RUN_AGENT
from lexsi_sdk.core.project import Project
from opentelemetry import trace
import warnings

from agents import (
    Agent,
    RunContextWrapper,
    TResponseInputItem,
    input_guardrail,
    output_guardrail,
)
from dataclasses import dataclass

from ._common import (
    latest_user_text,
    output_text as _output_text,
    report_check_failure,
    validate_on_error,
)


@dataclass
class GuardrailFunctionOutput:
    """Output of a single guardrail execution."""

    output_info: Any
    tripwire_triggered: bool


#: What a guardrail does when a check fails: "block" trips the Agents SDK tripwire (the run stops),
#: "warn" lets the run continue; both log the result and record it in the trace.
ACTIONS = ("block", "warn")


def _validate_action(action: str) -> str:
    if action == "retry":
        raise ValueError(
            "action='retry' was removed from the OpenAI Agents guardrails: agents.Runner cannot "
            "replace the checked text. Use 'block' or 'warn'."
        )
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}, got {action!r}")
    return action


class OpenAIAgentsGuardrail:
    """Lexsi guardrail groups as OpenAI Agents input and output guardrails.

    Use the guardrails with ``agents.Runner`` (any openai-agents version)::

        guard = OpenAIAgentsGuardrail(project)
        agent = Agent(..., input_guardrails=[guard.create_input_guardrail(group_id)])

    Each check sends the group's ID to the guardrail service, which runs the group's stored
    entries; the SDK never handles the group's API keys.
    """

    def __init__(
        self,
        project: Optional[Project],
        model: Optional[Any] = None,
        max_retries: Optional[int] = None,
        on_error: str = "allow",
    ) -> None:
        """
        :param on_error: what to do when the checks cannot run (the guardrail service fails or
            rejects the request): "allow" (default) continues without them, "block" trips the
            guardrail. Either way a warning is logged and the guardrail span is marked as an error.
        :param model: no longer used (it rewrote text for the removed action='retry').
        :param max_retries: no longer used (see ``model``).
        """
        if model is not None or max_retries is not None:
            warnings.warn(
                "OpenAIAgentsGuardrail: 'model' and 'max_retries' are no longer used, because "
                "action='retry' was removed; they will be removed in a later release.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.on_error = validate_on_error(on_error)
        if project is not None:
            self.client = project.api_client
            self.project_name = project.project_name
            self.organization_id = getattr(project, "organization_id", None)

        self.logs: List[Dict[str, Any]] = []
        self.tracer = trace.get_tracer(__name__)

    def create_input_guardrail(
        self,
        guardrail_group_id: str,
        action: str = "block",
        name: str = "input_guardrail",
    ) -> Callable:
        """Create an input guardrail backed by the guardrail group ``guardrail_group_id``.

        The latest user message is checked against the group (as an input check).

        :param guardrail_group_id: ID of the guardrail group.
        :param action: 'block' (stop the run when a check fails) | 'warn' (log and continue).
        :param name: Name for the guardrail function.
        :return: Callable suitable for OpenAI Agents guardrail hook.
        """
        action = _validate_action(action)

        async def guardrail_function(
            ctx: RunContextWrapper[None],
            agent: Agent,
            input: str | list[TResponseInputItem],
        ) -> GuardrailFunctionOutput:
            tripwire_triggered, output_info = await self._apply_guardrail_group(
                content=latest_user_text(input),
                guardrail_group_id=guardrail_group_id,
                guardrail_type="input",
                action=action,
                agent_name=agent.name,
            )
            return GuardrailFunctionOutput(output_info=output_info, tripwire_triggered=tripwire_triggered)

        # The name must be given to the Agents SDK when the guardrail is created; setting
        # __name__ afterwards leaves it reporting "guardrail_function".
        return input_guardrail(name=name)(guardrail_function)

    def create_output_guardrail(
        self,
        guardrail_group_id: str,
        action: str = "block",
        name: str = "output_guardrail",
    ) -> Callable:
        """Create an output guardrail backed by the guardrail group ``guardrail_group_id``.

        The agent's final output is checked against the group (as an output check).

        :param guardrail_group_id: ID of the guardrail group.
        :param action: 'block' (stop the run when a check fails) | 'warn' (log and continue).
        :param name: Name for the guardrail function.
        :return: Callable suitable for OpenAI Agents guardrail hook.
        """
        action = _validate_action(action)

        async def guardrail_function(
            ctx: RunContextWrapper, agent: Agent, output: Any
        ) -> GuardrailFunctionOutput:
            tripwire_triggered, output_info = await self._apply_guardrail_group(
                content=_output_text(output),
                guardrail_group_id=guardrail_group_id,
                guardrail_type="output",
                action=action,
                agent_name=agent.name,
            )
            return GuardrailFunctionOutput(output_info=output_info, tripwire_triggered=tripwire_triggered)

        return output_guardrail(name=name)(guardrail_function)

    def _checks_failed(
        self, span: Any, reason: str, output_info: Dict[str, Any], agent_name: str, guardrail_type: str
    ) -> bool:
        """Report that the checks could not run; True when the guardrail must trip."""
        output_info["execution_error"] = reason
        span.set_attribute("output.value", f"Guardrail checks did not run: {reason}")
        return report_check_failure(span, reason, self.on_error, f"{guardrail_type} of agent '{agent_name}'")

    def _run_payload(self, content: Any, guardrail_group_id: str, guardrail_type: str) -> Dict[str, Any]:
        """Request for run-parallel-agent: the group is resolved (with its keys) on the server."""
        payload: Dict[str, Any] = {
            "project_name": self.project_name,
            "group_id": guardrail_group_id,
            "input_data": content,
            "apply_on": guardrail_type,
        }
        if getattr(self, "organization_id", None):
            payload["organization_id"] = self.organization_id
        return payload

    async def _apply_guardrail_group(
        self,
        content: Any,
        guardrail_group_id: str,
        guardrail_type: str,
        action: str,
        agent_name: str,
    ) -> tuple[bool, Dict[str, Any]]:
        """Run the group's checks on ``content``; return (tripwire_triggered, output_info)."""
        tripwire_triggered = False
        output_info: Dict[str, Any] = {}

        try:
            parent_span = trace.get_current_span()
            ctx = trace.set_span_in_context(parent_span) if parent_span is not None else None
            with self.tracer.start_as_current_span(f"guardrails:{guardrail_type}", context=ctx) as parent_gr_span:
                parent_gr_span.set_attribute("component", str(agent_name))
                parent_gr_span.set_attribute("content_type", guardrail_type)

                if not guardrail_group_id:
                    tripwire_triggered = self._checks_failed(
                        parent_gr_span, "No guardrail ID provided", output_info, agent_name, guardrail_type
                    )
                    return tripwire_triggered, output_info

                start_time = datetime.now()
                response = self.client.post(
                    GUARDRAILS_RUN_AGENT, payload=self._run_payload(content, guardrail_group_id, guardrail_type)
                )
                end_time = datetime.now()
                duration = (end_time - start_time).total_seconds()

                if not response.get("success", False):
                    error_detail = response.get("details") or response.get("message") or "API error"
                    tripwire_triggered = self._checks_failed(
                        parent_gr_span, str(error_detail), output_info, agent_name, guardrail_type
                    )
                    return tripwire_triggered, output_info

                flow_summaries = (response.get("data") or {}).get("flow_summaries", [])
                if not flow_summaries:
                    tripwire_triggered = self._checks_failed(
                        parent_gr_span,
                        f"Guardrail group '{guardrail_group_id}' ran no checks",
                        output_info, agent_name, guardrail_type,
                    )
                    return tripwire_triggered, output_info

                parent_gr_span.set_attribute("start_time", start_time.isoformat())
                parent_gr_span.set_attribute("end_time", end_time.isoformat())
                parent_gr_span.set_attribute("duration", duration)
                parent_gr_span.set_attribute("input.value", self._safe_str(content))
                parent_gr_span.set_attribute(
                    "llm.token_count.total", sum(f.get("total_tokens", 0) for f in flow_summaries)
                )

                failed_flows: List[str] = []
                for flow_summary in flow_summaries:
                    flow_name = flow_summary.get("flow_name", "unknown")
                    is_issue = not flow_summary.get("passed", False)
                    self._record_flow(
                        parent_gr_span, flow_summary, content, start_time, agent_name, guardrail_type, action
                    )
                    if is_issue:
                        failed_flows.append(flow_name)
                        output_info[f"flow_{flow_name}"] = flow_summary

                if failed_flows and action == "block":
                    tripwire_triggered = True
                    parent_gr_span.set_attribute("output.value", f"Blocked by flow '{failed_flows[0]}'")
                elif failed_flows:
                    parent_gr_span.set_attribute(
                        "output.value", f"Failed (action=warn, not blocked): {', '.join(failed_flows)}"
                    )
                else:
                    parent_gr_span.set_attribute("output.value", "All guardrails passed")
                return tripwire_triggered, output_info

        except Exception as e:
            reason = f"Guardrail group execution failed: {e}"
            output_info["error"] = reason
            tripwire_triggered = report_check_failure(
                trace.get_current_span(), reason, self.on_error, f"{guardrail_type} of agent '{agent_name}'"
            ) or tripwire_triggered
            return tripwire_triggered, output_info

    def _record_flow(
        self,
        parent_span: Any,
        flow_summary: Dict[str, Any],
        content: Any,
        start_time: datetime,
        agent_name: str,
        guardrail_type: str,
        action: str,
    ) -> None:
        """One child span and one log entry per check."""
        flow_name = flow_summary.get("flow_name", "unknown")
        flow_duration = flow_summary.get("duration", 0.0) or 0.0
        individual = flow_summary.get("individual_results", [])
        prompt_tokens = sum(r.get("prompt_tokens", 0) or 0 for r in individual)
        completion_tokens = sum(r.get("completion_tokens", 0) or 0 for r in individual)
        total_tokens = flow_summary.get("total_tokens", prompt_tokens + completion_tokens)

        with self.tracer.start_as_current_span(
            f"guardrail: {flow_name}", context=trace.set_span_in_context(parent_span)
        ) as flow_span:
            flow_span.set_attribute("component", str(agent_name))
            flow_span.set_attribute("guard", flow_name)
            flow_span.set_attribute("content_type", guardrail_type)
            flow_span.set_attribute("detected", not flow_summary.get("passed", False))
            flow_span.set_attribute("action", action)
            flow_span.set_attribute("input.value", self._safe_str(content))
            flow_span.set_attribute("output.value", json.dumps({
                "passed": flow_summary.get("passed"),
                "status": flow_summary.get("status"),
                "reason": flow_summary.get("reason"),
                "individual_results": individual,
            }, default=str))
            flow_span.set_attribute("start_time", start_time.isoformat())
            flow_span.set_attribute("end_time", (start_time + timedelta(seconds=flow_duration)).isoformat())
            flow_span.set_attribute("duration", flow_duration)
            flow_span.set_attribute("llm.token_count.prompt", prompt_tokens)
            flow_span.set_attribute("llm.token_count.completion", completion_tokens)
            flow_span.set_attribute("llm.token_count.total", total_tokens)

        self._log_flow_result(
            flow_name=flow_name,
            flow_summary=flow_summary,
            action=action,
            agent_name=agent_name,
            guardrail_type=guardrail_type,
        )

    # --------- Logging / helpers ---------

    def _log_flow_result(
        self,
        flow_name: str,
        flow_summary: Dict[str, Any],
        action: str,
        agent_name: str,
        guardrail_type: str,
    ) -> None:
        self.logs.append({
            "flow_name": flow_name,
            "guardrail_type": guardrail_type,
            "agent_name": agent_name,
            "action": action,
            "detected_issue": not flow_summary.get("passed", False),
            "status": flow_summary.get("status", ""),
            "duration": float(flow_summary.get("duration", 0.0)),
        })

    @staticmethod
    def _safe_str(value: Any) -> str:
        try:
            if isinstance(value, (str, int, float, bool)) or value is None:
                return str(value)
            if hasattr(value, "content"):
                return str(getattr(value, "content", ""))
            if isinstance(value, (list, tuple)):
                return ", ".join(OpenAIAgentsGuardrail._safe_str(item) for item in value)
            if isinstance(value, dict):
                safe_dict: Dict[str, Any] = {}
                for k, v in value.items():
                    key = str(k)
                    if isinstance(v, (str, int, float, bool)) or v is None:
                        safe_dict[key] = v
                    elif hasattr(v, "content"):
                        safe_dict[key] = str(getattr(v, "content", ""))
                    else:
                        safe_dict[key] = str(v)
                return json.dumps(safe_dict, ensure_ascii=False)
            return str(value)
        except Exception:
            return "<unserializable>"


def create_guardrail(
    project: Project, model: Optional[Any] = None, on_error: str = "allow"
) -> OpenAIAgentsGuardrail:
    """Quick factory function to create a guardrail instance with a project.

    ``model`` is no longer used (see ``OpenAIAgentsGuardrail``).
    """
    return OpenAIAgentsGuardrail(project=project, model=model, on_error=on_error)
