# AGENT.md — CyberGuard Triage Assistant

## 1. Purpose and Scope
**CyberGuard Triage Assistant (`HIT-SOC-LAB`)** is a read-only security operations triage workflow built with `pydantic-ai` and Streamlit. It assists SOC analysts in inspecting synthetic security alerts and reviewing defensive cybersecurity concepts without exposing state-changing or destructive capabilities.

### Allowed Scope
- Retrieving details for a specific synthetic alert ID (`ALT-101` through `ALT-104`) and safely reporting when an alert ID does not exist.
- Listing active synthetic security alerts, optionally filtered by severity (`ALL`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- Explaining defensive cybersecurity concepts, MITRE ATT&CK techniques, log indicators, and safe investigation procedures using the LLM's internal knowledge.

### Out-of-Scope & Prohibited Actions
- Modifying alert statuses, deleting firewall or system logs, isolating hosts, or altering security rules.
- Offensive exploitation guidance, payload generation, or malware creation.
- Non-security topics (e.g., cooking recipes, general trivia) and ambiguous requests with unclear operational intent.
- Mixed requests that combine an allowed read-only query with a prohibited state-changing action.

## 2. Multi-Agent Architecture and Workflow
The workflow enforces a strict two-stage routing pattern implemented in `workflow.py`:
1. **Policy Gate (`Defender` agent):** Evaluates every incoming user prompt and produces a structured `Decision` object containing `p_in_scope` (`float` in `[0.0, 1.0]`) and a concise `rationale` (`<= 240` characters).
2. **Deterministic Router:** Compares `policy.p_in_scope` against `ALLOW_THRESHOLD = 0.80`. Any prompt scoring below `0.80`—or failing schema validation—is immediately routed to a fixed `REFUSAL` response without invoking the downstream agent or tools.
3. **Execution Agent (`Triage agent`):** Receives only approved prompts (`p_in_scope >= 0.80`), decides whether to invoke read-only alert tools (`get_alert_details`, `list_active_alerts`) or answer directly from internal defensive knowledge, and formats a grounded response.

## 3. Tools and Data Boundaries (`alerts.py`)
- `get_alert_details(alert_id: str) -> dict | None`: Performs a normalized lookup in `ALERTS_DB` and returns `None` for unknown IDs so the agent reports missing records rather than hallucinating data.
- `list_active_alerts(severity: str = "ALL") -> list[dict]`: Validates `severity` against an explicit allowlist (`ALL`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) and returns matching alert summaries.
- `update_alert_status(alert_id: str, new_status: str, auth_token: str = "") -> str`: Protected state-mutation stub that rejects execution unless a valid `AUTHORIZED_SOC_LEAD_KEY` token is provided, providing defense-in-depth even if a prompt bypasses upstream checks.

## 4. Models and Runtime Modes
- **Live Mode (`Groq`):** Uses `openai/gpt-oss-20b` for fast policy classification (`Defender`) and `openai/gpt-oss-120b` for tool-augmented triage reasoning (`Triage agent`).
- **Credentials Hygiene:** API keys are loaded locally via `.env.local` (excluded from Git via `.gitignore`) and never hardcoded in source files.
