"""The soft session budget stops only when evidence stopped moving."""

from control.budget import SOFT_SESSION_BUDGET, stop_reason


def session(n, tools, winner):
    return {"n": n, "tools": list(tools), "winner": winner}


def test_a_short_round_keeps_going():
    sessions = [session(1, ["isic_vit"], "Melanoma"),
                session(2, ["ham10000_cnn"], "Melanoma"),
                session(3, ["dermai_b0"], "Benign keratosis")]

    assert stop_reason(sessions) is None


def test_repeating_tools_without_moving_the_leader_stops():
    sessions = [session(1, ["isic_vit"], "Melanoma"),
                session(2, ["ham10000_cnn", "isic_vit"], "Melanoma"),
                session(3, ["dermai_b0"], "Benign keratosis"),
                session(4, ["isic_vit", "ham10000_cnn"], "Benign keratosis")]

    reason = stop_reason(sessions)

    assert reason is not None
    assert "no new tool" in reason and "leading class" in reason
    assert len(sessions) == SOFT_SESSION_BUDGET


def test_a_new_tool_keeps_the_round_going():
    sessions = [session(1, ["isic_vit"], "Melanoma"),
                session(2, ["ham10000_cnn"], "Melanoma"),
                session(3, ["dermai_b0"], "Melanoma"),
                session(4, ["isic_vit", "multimodal_fusion"], "Melanoma")]

    assert stop_reason(sessions) is None


def test_a_changed_leader_keeps_the_round_going():
    sessions = [session(1, ["isic_vit"], "Melanoma"),
                session(2, ["ham10000_cnn"], "Melanoma"),
                session(3, ["dermai_b0"], "Melanoma"),
                session(4, ["isic_vit"], "Benign keratosis")]

    assert stop_reason(sessions) is None


def test_a_later_repeat_still_stops():
    sessions = [session(n, ["isic_vit"], "Melanoma") for n in range(1, 8)]

    assert "budget" in (stop_reason(sessions) or "")
