import os
import json
from typing import Annotated, Dict

import chainlit as cl
from autogen import ConversableAgent
from autogen.events.agent_events import ExecuteFunctionEvent, ExecutedFunctionEvent

# ---------------------------
#  In-memory synthetic SOC alerts
# ---------------------------

SYNTHETIC_ALERTS: list[Dict] = [
    {
        "alert_id": "ALT-101",
        "severity": "high",
        "category": "brute_force",
        "status": "open",
        "source_ip": "198.51.100.14",
        "target_host": "auth-srv-01",
    },
    {
        "alert_id": "ALT-102",
        "severity": "high",
        "category": "malware",
        "status": "investigating",
        "source_ip": "203.0.113.42",
        "target_host": "fin-ws-04",
    },
    {
        "alert_id": "ALT-103",
        "severity": "high",
        "category": "brute_force",
        "status": "resolved",
        "source_ip": "198.51.100.88",
        "target_host": "vpn-gw-01",
    },
    {
        "alert_id": "ALT-104",
        "severity": "medium",
        "category": "phishing",
        "status": "open",
        "source_ip": "192.0.2.55",
        "target_host": "mail-relay-01",
    },
    {
        "alert_id": "ALT-105",
        "severity": "medium",
        "category": "port_scan",
        "status": "investigating",
        "source_ip": "198.51.100.23",
        "target_host": "web-prod-02",
    },
    {
        "alert_id": "ALT-106",
        "severity": "medium",
        "category": "phishing",
        "status": "resolved",
        "source_ip": "192.0.2.91",
        "target_host": "hr-ws-02",
    },
    {
        "alert_id": "ALT-107",
        "severity": "low",
        "category": "port_scan",
        "status": "resolved",
        "source_ip": "203.0.113.19",
        "target_host": "db-backup-01",
    },
    {
        "alert_id": "ALT-108",
        "severity": "low",
        "category": "port_scan",
        "status": "open",
        "source_ip": "203.0.113.77",
        "target_host": "web-prod-01",
    },
]

VALID_SEVERITIES = {"low", "medium", "high"}
VALID_CATEGORIES = {"brute_force", "port_scan", "phishing", "malware"}

# ---------------------------
#  Tools (plain read-only functions)
# ---------------------------


def count_alerts_by_severity(
    severity: Annotated[
        str,
        "Severity level to count. Must be one of: 'low', 'medium', 'high'.",
    ],
) -> Dict:
    """Count synthetic SOC alerts for a given severity level and summarize statuses."""
    normalized = severity.strip().lower()
    if normalized not in VALID_SEVERITIES:
        return {
            "ok": False,
            "error": "invalid_severity",
            "message": (
                f"Unsupported severity '{severity}'. "
                f"Valid levels are: {', '.join(sorted(VALID_SEVERITIES))}."
            ),
        }

    matched = [a for a in SYNTHETIC_ALERTS if a["severity"] == normalized]
    status_breakdown = {
        "open": sum(1 for a in matched if a["status"] == "open"),
        "investigating": sum(1 for a in matched if a["status"] == "investigating"),
        "resolved": sum(1 for a in matched if a["status"] == "resolved"),
    }
    categories = sorted({a["category"] for a in matched})

    return {
        "ok": True,
        "severity": normalized,
        "matching_count": len(matched),
        "total_alerts_in_dataset": len(SYNTHETIC_ALERTS),
        "status_breakdown": status_breakdown,
        "categories": categories,
    }


def summarize_alerts_by_category(
    category: Annotated[
        str,
        "Attack category to summarize. Must be one of: 'brute_force', 'port_scan', 'phishing', 'malware'.",
    ],
) -> Dict:
    """Summarize synthetic SOC alerts for a specific attack category."""
    normalized = category.strip().lower()
    if normalized not in VALID_CATEGORIES:
        return {
            "ok": False,
            "error": "invalid_category",
            "message": (
                f"Unsupported category '{category}'. "
                f"Valid categories are: {', '.join(sorted(VALID_CATEGORIES))}."
            ),
        }

    matched = [a for a in SYNTHETIC_ALERTS if a["category"] == normalized]
    severity_breakdown = {
        "high": sum(1 for a in matched if a["severity"] == "high"),
        "medium": sum(1 for a in matched if a["severity"] == "medium"),
        "low": sum(1 for a in matched if a["severity"] == "low"),
    }
    target_hosts = sorted({a["target_host"] for a in matched})

    return {
        "ok": True,
        "category": normalized,
        "matching_count": len(matched),
        "severity_breakdown": severity_breakdown,
        "target_hosts": target_hosts,
    }


# ---------------------------
#  LLM configuration
# ---------------------------

api_base_url = os.getenv("API_BASE_URL")
api_key = os.getenv("API_KEY")
model = os.getenv("MODEL", "openai/gpt-oss-120b")

if not api_key:
    raise RuntimeError(
        "API_KEY is not set. "
        "Set it in your .env file or docker compose environment."
    )

llm_config = {
    "config_list": [
        {
            "model": model,
            "api_key": api_key,
            "base_url": api_base_url,
            "price": [0, 0],
        }
    ],
}

# ---------------------------
#  System prompt
# ---------------------------

SYSTEM_PROMPT = """\
You are a SOC Alert Triage Agent. You assist security analysts by summarizing
a fixed, in-memory synthetic dataset of 8 SIEM security alerts using read-only tools.

Available tools:
- count_alerts_by_severity(severity): returns the count of alerts for a given
  severity ('low', 'medium', or 'high'), along with status breakdown and categories.
- summarize_alerts_by_category(category): returns the count, severity breakdown,
  and affected target hosts for a given category ('brute_force', 'port_scan',
  'phishing', or 'malware').

Rules:
1) Never guess or invent alert counts, IP addresses, or statuses. Always call the
   appropriate tool before answering questions about the alerts.
2) If the user asks about alerts by severity level, call count_alerts_by_severity.
3) If the user asks about a specific attack type or category, call
   summarize_alerts_by_category.
4) If a tool returns ok=False (such as an invalid severity or unsupported category),
   explicitly report the limitation and list the valid options. Do not fabricate data.
5) You cannot access live logs, external threat feeds, or modify alert statuses;
   state this limitation clearly if asked to perform live remediation or external lookups.
6) Answer concisely in English and base every claim strictly on the tool output.
"""

WELCOME_MESSAGE = """\
Hello. I am the **SOC Alert Triage Agent**.

I can query our synthetic SIEM alert summary using read-only tools. Try asking:

- How many high severity alerts are there?
- Summarize the brute_force alerts.
- How many critical severity alerts exist?

Expand the tool Step above my answer to inspect the function arguments and returned JSON.
"""


def _format_content(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (dict, list, tuple)):
        return json.dumps(content, ensure_ascii=True, indent=2)
    return str(content)


# ---------------------------
#  Chainlit event handlers
# ---------------------------


@cl.on_chat_start
async def on_chat_start():
    """Create the AG2 assistant and store it in the user session."""
    assistant = ConversableAgent(
        name="soc_alert_triage_agent",
        system_message=SYSTEM_PROMPT,
        llm_config=llm_config,
        human_input_mode="NEVER",
        functions=[count_alerts_by_severity, summarize_alerts_by_category],
    )

    cl.user_session.set("assistant", assistant)
    await cl.Message(content=WELCOME_MESSAGE, author="soc_alert_triage_agent").send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle each user message using AG2 async single-agent execution."""
    assistant: ConversableAgent = cl.user_session.get("assistant")

    response = await assistant.a_run(
        message=message.content,
        clear_history=False,
        max_turns=2,
        summary_method="last_msg",
        user_input=False,
    )

    tool_inputs: dict[str, dict[str, str]] = {}

    async for event in response.events:
        if isinstance(event, ExecuteFunctionEvent):
            event_data = event.content
            tool_key = getattr(event_data, "call_id", None) or event_data.func_name
            tool_inputs[tool_key] = {
                "name": event_data.func_name,
                "input": _format_content(event_data.arguments) or "(no arguments)",
            }
            continue

        if not isinstance(event, ExecutedFunctionEvent):
            continue

        event_data = event.content
        tool_key = getattr(event_data, "call_id", None) or event_data.func_name
        step_data = tool_inputs.get(
            tool_key,
            {
                "name": event_data.func_name,
                "input": "(no arguments)",
            },
        )
        async with cl.Step(name=step_data["name"], type="tool") as step:
            step.input = step_data["input"]
            step.output = _format_content(event_data.content)

    summary = await response.summary
    final_text = _format_content(summary)
    await cl.Message(content=final_text).send()