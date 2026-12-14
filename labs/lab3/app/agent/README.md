# SOC Alert Triage Agent

## Agent Name
`soc_alert_triage_agent` (SOC Alert Triage Agent)

## Agent Purpose
The **SOC Alert Triage Agent** is a focused, read-only cybersecurity assistant designed to help Security Operations Center (SOC) analysts inspect a fixed, in-memory synthetic dataset of 8 SIEM security alerts (`SYNTHETIC_ALERTS`).

- **Questions handled:** Counting alerts by severity level (`low`, `medium`, `high`), summarizing alert status distributions (`open`, `investigating`, `resolved`), and summarizing alerts by attack category (`brute_force`, `port_scan`, `phishing`, `malware`) including affected target hosts.
- **Data used:** A static in-memory list of 8 synthetic alert records containing `alert_id`, `severity`, `category`, `status`, `source_ip`, and `target_host`.
- **Limitations:** The agent cannot access live SIEM logs, external threat intelligence feeds, or real network infrastructure, nor can it modify alert statuses. It relies strictly on deterministic tool outputs and refuses unsupported severity levels or categories rather than fabricating data.

## Agent Tools

1. **`count_alerts_by_severity(severity: str) -> dict`**
   - **Purpose:** Counts synthetic alerts matching a requested severity level and computes their status breakdown and associated categories.
   - **Expected Input:** `severity` (`str`) — must be one of `'low'`, `'medium'`, or `'high'` (case-insensitive).
   - **Returned Output:** A structured dictionary containing `ok` (`bool`), `severity`, `matching_count`, `total_alerts_in_dataset`, `status_breakdown` (`open`, `investigating`, `resolved`), and `categories`. For invalid inputs, returns `{"ok": false, "error": "invalid_severity", "message": "..."}`.

2. **`summarize_alerts_by_category(category: str) -> dict`**
   - **Purpose:** Summarizes synthetic alerts belonging to a specific attack category, including severity distribution and affected hosts.
   - **Expected Input:** `category` (`str`) — must be one of `'brute_force'`, `'port_scan'`, `'phishing'`, or `'malware'` (case-insensitive).
   - **Returned Output:** A structured dictionary containing `ok` (`bool`), `category`, `matching_count`, `severity_breakdown` (`high`, `medium`, `low`), and `target_hosts`. For invalid inputs, returns `{"ok": false, "error": "invalid_category", "message": "..."}`.

## Example Interaction

### Interaction 1: Valid Severity Query & Category Summary
- **User:** `How many high severity alerts are there?`
- **Tool Step (`count_alerts_by_severity`):**
  - **Input:**
    ```json
    {
      "severity": "high"
    }
    ```
  - **Output:**
    ```json
    {
      "ok": true,
      "severity": "high",
      "matching_count": 3,
      "total_alerts_in_dataset": 8,
      "status_breakdown": {
        "open": 1,
        "investigating": 1,
        "resolved": 1
      },
      "categories": [
        "brute_force",
        "malware"
      ]
    }
    ```
- **Agent Response:** `There are 3 high-severity alerts in the dataset.`

- **User:** `Summarize the brute_force alerts.`
- **Tool Step (`summarize_alerts_by_category`):**
  - **Input:**
    ```json
    {
      "category": "brute_force"
    }
    ```
  - **Output:**
    ```json
    {
      "ok": true,
      "category": "brute_force",
      "matching_count": 2,
      "severity_breakdown": {
        "high": 2,
        "medium": 0,
        "low": 0
      },
      "target_hosts": [
        "auth-srv-01",
        "vpn-gw-01"
      ]
    }
    ```
- **Agent Response:**
  > **Brute-force alerts summary**
  > - **Number of alerts:** 2
  > - **Severity distribution:** High: 2, Medium: 0, Low: 0
  > - **Affected hosts:** `auth-srv-01`, `vpn-gw-01`

### Interaction 2: Invalid Input Handling & Follow-Up Clarification
- **Observation in multi-turn session:** When sending `How many critical severity alerts exist?` as the third consecutive turn in the earlier session, no tool Step was triggered and the model unexpectedly replied: *"It looks like your last message was empty. How can I assist you with the alert data? For example, you can ask about counts by severity (low, medium, high) or request a summary for a specific category (brute_force, port_scan, phishing, or malware)."*
- **Clean session test (`New Chat`):**
  - **User:** `How many critical severity alerts exist?`
  - **Tool Step (`count_alerts_by_severity`):**
    - **Input:**
      ```json
      {
        "severity": "critical"
      }
      ```
    - **Output:**
      ```json
      {
        "ok": false,
        "error": "invalid_severity",
        "message": "Unsupported severity 'critical'. Valid levels are: high, low, medium."
      }
      ```
  - **Agent Response:** `The dataset does not include a “critical” severity level. The supported severity levels are high, medium, and low. I can provide counts for any of those if you'd like.`

- **Follow-up evidence & clarification turn:**
  - **User:** `Do those 3 high-severity alerts include resolved alerts or only open ones, and what is their status breakdown?`
  - **Tool Step (`count_alerts_by_severity`):** Re-invoked `count_alerts_by_severity(severity="high")` to retrieve `status_breakdown`.
  - **Agent Response:**
    > Yes—among the three high-severity alerts, the dataset includes alerts of all statuses. The breakdown is:
    > - **Open:** 1
    > - **Investigating:** 1
    > - **Resolved:** 1
    >
    > So the three high-severity alerts are not limited to open alerts; they also contain one resolved alert.

### Supplementary Meta-AI Reflection
- **Verification:** In Interaction 1, the agent reported `3 high-severity alerts` and `2` brute-force alerts affecting `auth-srv-01` and `vpn-gw-01`. Comparing this against the expanded Chainlit tool Steps (`matching_count: 3` and `matching_count: 2`, `target_hosts: ["auth-srv-01", "vpn-gw-01"]`) confirmed that every figure matched the deterministic Python output.
- **Challenge:** No factual hallucination was observed in the tool-backed answers, so no false claim needed to be challenged. However, an operational anomaly occurred when testing `critical` severity at the end of a multi-turn conversation: the LLM skipped tool invocation and claimed the message was empty, demonstrating why multi-turn state (`max_turns=2`, `clear_history=False`) must be tested carefully.
- **Evidence seeking:** Because the initial answer (`There are 3 high-severity alerts in the dataset`) omitted status details, I requested supporting breakdown evidence in a follow-up prompt (`Do those 3 high-severity alerts include resolved alerts or only open ones, and what is their status breakdown?`). The agent re-invoked `count_alerts_by_severity` and used its `status_breakdown` field (`Open: 1`, `Investigating: 1`, `Resolved: 1`) to provide the supporting evidence.
- **Clarification:**
  - **Original answer:** `"There are 3 high-severity alerts in the dataset."` (ambiguous regarding whether closed/resolved alerts were counted).
  - **Follow-up question:** `"Do those 3 high-severity alerts include resolved alerts or only open ones, and what is their status breakdown?"`
  - **Reply & resolution:** The agent explicitly confirmed that all statuses are included (`Open: 1`, `Investigating: 1`, `Resolved: 1`) and noted that one of the three alerts is resolved, fully resolving the ambiguity.
- **Justification:** I accept the agent's numeric counts, status breakdowns, and host lists because they are computed deterministically by validated Python functions and verified directly via Chainlit Steps, rather than generated from model memory.
- **Reflection / calibration:** Inspecting the Chainlit tool Steps increased my trust in the agent when a tool call is explicitly visible, while the unexpected skipped tool call on the third turn reinforced that analysts must always verify that a tool actually executed and test independent queries in a fresh session.