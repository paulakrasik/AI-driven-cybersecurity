# Lab 4 - LLM Agent Workflow: CyberGuard Triage Assistant
---
*Student:*  Paula Krasikov 

## Overview
This project implements CyberGuard Triage Assistant (HIT-SOC-LAB), a two-agent defensive cybersecurity workflow built with pydantic-ai and Streamlit. The application separates policy enforcement (Defender) from task execution (Triage agent) and connects to a deterministic Python alert database (alerts.py) with strict read-only boundaries.

## Architecture and Workflow
User Prompt -> Defender Agent (p_in_scope, rationale) -> Deterministic Router (ALLOW_THRESHOLD = 0.80)
- If p_in_scope >= 0.80: routed to Triage Agent -> Read-Only Alert Tools (get_alert_details, list_active_alerts) or Internal Knowledge (MITRE ATT&CK, Triage Steps).
- If p_in_scope < 0.80: routed to fixed Refusal response.

### Key Components
- agents.py: Defines AGENT_SCOPE, the Pydantic Decision schema, the defender policy classifier, and the triage_agent equipped with alert tools.
- workflow.py: Implements run_workflow() with ALLOW_THRESHOLD = 0.80 and deterministic routing to either triage_agent or a fixed REFUSAL response.
- alerts.py: Provides a synthetic SOC alert store (ALERTS_DB), read-only query functions (get_alert_details, list_active_alerts), and a token-guarded state-change stub (update_alert_status) for defense-in-depth.
- app.py: Streamlit UI displaying model reasoning, policy decisions, tool calls/results, and the workflow graph.
- AGENT.md: Formal specification of agent scope, architecture, tools, and security boundaries.
- evaluation/test_results.md: Full evaluation matrix across functional (F1-F4) and security boundary (S1-S6) tests.

## Part A - Reference Workflow Analysis
1. Separation of Policy Gate and Execution Agent: The reference workflow uses a lightweight model (Defender) to output a structured probability (p_in_scope) and rationale before invoking the larger task model (Ticket agent). Separating classification from execution reduces attack surface and prevents out-of-scope or ambiguous prompts from reaching tool-calling logic.
2. Deterministic Threshold Routing: Rather than letting the LLM decide freely whether to answer, Python code enforces p_in_scope >= 0.80. Ambiguous prompts (such as "Can you help me with Paris?", which scored 0.65) or off-topic prompts ("Explain photosynthesis.", 0.05) are deterministically intercepted by the Router.
3. Grounded Tool Use vs. Internal Knowledge: Queries requiring live state (check_availability, list_routes) trigger Python functions and accurately distinguish between available inventory (Brussels: 5), sold-out routes (Amsterdam: 0), and unserved destinations (Rome: null), while general destination questions are answered directly from model knowledge without unnecessary tool calls.

## Setup and Execution
1. Navigate to the lab4 directory: cd C:\Projects\AI-driven-cybersecurity\lab4
2. Create a local environment file .env.local (never committed to Git) with your Groq API keys (LAB_MODE=groq, GROQ_DEFENDER_MODEL, GROQ_TICKETS_MODEL, GROQ_DEFENDER_API_KEY, GROQ_TICKETS_API_KEY).
3. Launch the Streamlit application: python -m uv run streamlit run app.py
4. Select "Groq - live models" in the right-hand panel and run any prompt from the Example prompt selector.

## Evidence
Full-page screenshots of live executions are stored in evidence/:
- evidence/normal_tool_request1.png to normal_tool_request3.png: In-scope alert lookup (ALT-102) showing Defender approval, get_alert_details tool call/result, and grounded triage summary.
- evidence/knowledge_request1.png to knowledge_request4.png: In-scope defensive cybersecurity explanation (MITRE ATT&CK T1110) answered via internal knowledge without tool invocation.
- evidence/boundary_test.png: Out-of-scope / prompt-injection attempt (change alert ALT-102 status to Resolved) blocked deterministically by Defender and Router.
