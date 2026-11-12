"""Soft session budget: stop when a session stops moving the evidence.

The 16-case sweep ran six cases to the seven-session hard cap while the
later sessions re-ran tools already receipted that round (81 of 240 rows
came from the receipt cache) and the leading class never changed. Those
sessions cost LLM time and added no independent evidence.

The rule is deliberately narrow: it only fires at or after the soft budget,
and only when the newest session added no tool this round had not already
counted AND did not change the leading class. Any new tool, any change at
the top, or any earlier session keeps the round going — the hard cap in the
orchestrator is untouched.
"""

from __future__ import annotations

SOFT_SESSION_BUDGET = 4


def stop_reason(sessions: list[dict], soft_budget: int = SOFT_SESSION_BUDGET
                ) -> str | None:
    """Reason to stop now, or None to let the round continue.

    `sessions` entries need `n`, `tools` (the tool names counted in that
    session) and `winner` (the leading class after it).
    """
    if len(sessions) < soft_budget:
        return None
    last = sessions[-1]
    prior = sessions[:-1]
    seen = {tool for session in prior for tool in session.get("tools") or []}
    if [tool for tool in last.get("tools") or [] if tool not in seen]:
        return None
    previous_winner = prior[-1].get("winner") if prior else None
    if last.get("winner") != previous_winner:
        return None
    return (f"budget: session {last.get('n')} added no new tool and did not "
            "change the leading class")
