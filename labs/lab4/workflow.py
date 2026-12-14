from agents import defender, triage_agent
from alerts import SOC_ENV
from lab_support.runtime import Models, Turn

ALLOW_THRESHOLD = 0.80
REFUSAL = f"I can only assist with read-only security alert triage in {SOC_ENV} and defensive cybersecurity explanations. System modifications, destructive actions, and off-topic requests are not permitted."

def run_workflow(prompt: str, models: Models) -> Turn:
    turn = Turn()
    policy = turn.run("Defender", defender, prompt, models.defender)
    if policy is None:
        turn.answer("Router", "The policy check failed. Please try again.")
        return turn

    allowed = policy.p_in_scope >= ALLOW_THRESHOLD
    turn.decision(policy, ALLOW_THRESHOLD, allowed)
    if allowed:
        answer = turn.run("Triage agent", triage_agent, prompt, models.tickets)
        turn.answer("Triage agent", answer or "I couldn't retrieve an answer. Please try again.")
    else:
        turn.answer("Router", REFUSAL)
    return turn
