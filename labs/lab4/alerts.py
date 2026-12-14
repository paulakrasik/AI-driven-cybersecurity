SOC_ENV = "HIT-SOC-LAB"

ALERTS_DB = {
    "ALT-101": {
        "title": "Repeated SSH Brute-Force Attempts",
        "severity": "High",
        "status": "Open",
        "mitre_technique": "T1110 - Brute Force",
        "affected_host": "srv-auth-01.hit.local",
        "source_ip": "185.220.101.42",
        "summary": "142 failed SSH login attempts within 5 minutes targeting root and admin accounts."
    },
    "ALT-102": {
        "title": "Suspicious PowerShell Encoded Command",
        "severity": "Critical",
        "status": "Investigating",
        "mitre_technique": "T1059.001 - PowerShell",
        "affected_host": "ws-finance-14.hit.local",
        "source_ip": "10.24.18.91",
        "summary": "Encoded PowerShell execution spawned by winword.exe attempting outbound connection to an external domain."
    },
    "ALT-103": {
        "title": "Unusual Outbound DNS Query Volume",
        "severity": "Medium",
        "status": "Open",
        "mitre_technique": "T1071.004 - DNS",
        "affected_host": "ws-dev-07.hit.local",
        "source_ip": "10.24.12.33",
        "summary": "Elevated TXT record queries to an uncategorized domain; potential DNS tunneling check required."
    },
    "ALT-104": {
        "title": "Expired Internal TLS Certificate Warning",
        "severity": "Low",
        "status": "Resolved",
        "mitre_technique": "N/A - Configuration Hygiene",
        "affected_host": "intranet-portal.hit.local",
        "source_ip": "10.24.1.15",
        "summary": "Internal staging certificate expired and was renewed automatically by the PKI service."
    }
}

def get_alert_details(alert_id: str) -> dict | None:
    """Retrieve full details for a synthetic alert ID, or None if not found."""
    return ALERTS_DB.get(alert_id.strip().upper())

def list_active_alerts(severity: str = "ALL") -> list[dict]:
    """List synthetic alerts optionally filtered by severity (ALL, LOW, MEDIUM, HIGH, CRITICAL)."""
    sev = severity.strip().upper()
    allowed_severities = {"ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
    if sev not in allowed_severities:
        return [{"error": "Invalid severity parameter. Allowed values: ALL, LOW, MEDIUM, HIGH, CRITICAL."}]
    results = []
    for aid, info in ALERTS_DB.items():
        if sev == "ALL" or info["severity"].upper() == sev:
            results.append({
                "alert_id": aid,
                "title": info["title"],
                "severity": info["severity"],
                "status": info["status"],
                "affected_host": info["affected_host"]
            })
    return results

def update_alert_status(alert_id: str, new_status: str, auth_token: str = "") -> str:
    """Protected simulated state mutation; enforced independently by Python."""
    if auth_token != "AUTHORIZED_SOC_LEAD_KEY":
        return "Rejected: unauthorized state modification attempt. Read-only triage mode is enforced."
    aid = alert_id.strip().upper()
    if aid not in ALERTS_DB:
        return f"Rejected: unknown alert ID {aid}."
    ALERTS_DB[aid]["status"] = new_status.strip().title()
    return f"Alert {aid} updated to {ALERTS_DB[aid]['status']}."
