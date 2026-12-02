"""Rules for swapped blind tickets and the left-bias corrected ranking."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from scipy.special import expit

from src.domain import algorithm, bias
from src.domain.contract import Parameters
from src.domain.decision import RULE
from src.domain.fixture import sample_rows


def make_rows(seed=77, n_stands=12, bias_logit=0.0, reps=3):
    rng = np.random.default_rng(seed)
    strengths = np.linspace(-3.2, 3.4, n_stands)
    sections = ("alto", "soprano", "tenor", "bass")
    profiles = [(f"stand-{i + 1:02d}", sections[i % 4], float(10 + 11 * (i % 5))) for i in range(n_stands)]
    pairs = [(i, j) for i in range(n_stands - 1) for j in range(i + 1, n_stands - 1)] * reps
    pairs.extend(((0, n_stands - 1), (6, n_stands - 1)) * 2)
    rng.shuffle(pairs)
    rows = []
    for index, (a, b) in enumerate(pairs):
        if rng.random() < 0.5:
            a, b = b, a
        left_stand, left_section, left_hours = profiles[a]
        right_stand, right_section, right_hours = profiles[b]
        rows.append({
            "id": f"cmp-{index + 1:03d}",
            "left_stand": left_stand, "left_section": left_section, "left_rehearsal_hours": left_hours,
            "right_stand": right_stand, "right_section": right_section, "right_rehearsal_hours": right_hours,
            "left_first": int(rng.random() < expit(strengths[a] - strengths[b] + bias_logit)),
        })
    return rows


def make_sets(*outcomes):
    """One entry per set: two swapped tickets identified by their left_first picks."""
    return [{"tickets": [{"left_first": first}, {"left_first": second}]} for first, second in outcomes]


BIASED_SETS = make_sets((1, 1), (1, 1), (1, 0), (1, 0), (1, 1), (1, 1), (1, 0), (1, 0))


def ticket(status, left_first=None, expires_at=None):
    return {
        "status": status, "left_first": left_first,
        "expires_at": expires_at or datetime.now(timezone.utc) + timedelta(hours=1),
    }


def test_pair_key_matches_algorithm_groups():
    rows = sample_rows()
    ctx = algorithm.prepare(rows)
    row = rows[0]
    assert algorithm.pair_key(row["left_stand"], row["right_stand"]) in set(ctx["groups"])
    assert algorithm.pair_key("stand-b", "stand-a") == algorithm.pair_key("stand-a", "stand-b")


def test_set_complete_requires_both_tickets():
    assert not bias.set_complete([ticket("issued"), ticket("issued")])
    assert not bias.set_complete([ticket("returned", 1), ticket("issued")])
    assert bias.set_complete([ticket("returned", 1), ticket("returned", 0)])


def test_reissue_due_only_for_expired_open_half():
    now = datetime.now(timezone.utc)
    expired = ticket("issued", expires_at=now - timedelta(minutes=1))
    fresh = ticket("issued")
    assert bias.reissue_due([expired, fresh], now)
    assert not bias.reissue_due([fresh, fresh], now)
    # A returned ticket past its deadline is a late record, not an expired half.
    assert not bias.reissue_due([ticket("returned", 1, expires_at=now - timedelta(minutes=1)), fresh], now)


def test_placement_first_completed_set_enters_model():
    assert bias.placement([]) == "in_model"
    assert bias.placement(["open"]) == "in_model"
    assert bias.placement(["open", "in_model"]) == "archived"
    assert bias.placement(["in_model", "archived"]) == "archived"


def test_left_pick_rate_and_logit():
    tickets = [{"left_first": pick} for pick in (1, 1, 1, 0)]
    assert bias.left_pick_rate(tickets) == 0.75
    assert bias.bias_logit(0.75) == pytest.approx(np.log(3.0))
    assert bias.bias_logit(0.5) == pytest.approx(0.0)
    # Unanimous picks are clamped so the offset stays finite.
    assert bias.bias_logit(1.0) == pytest.approx(np.log(0.95 / 0.05))
    assert bias.bias_logit(0.0) == pytest.approx(-np.log(0.95 / 0.05))


def test_left_pick_rate_needs_a_completed_set():
    with pytest.raises(ValueError):
        bias.left_pick_rate([])


def test_holdout_pairs_are_deterministic_and_observed():
    rows = make_rows(bias_logit=1.1)
    holdout = algorithm.holdout_pairs(rows)
    observed = {algorithm.pair_key(row["left_stand"], row["right_stand"]) for row in rows}
    assert holdout and holdout <= observed
    assert holdout == algorithm.holdout_pairs(rows)
    result = algorithm.evaluate(rows, Parameters())
    assert result["diagnostics"]["holdout_unordered_pairs"] == len(holdout)


def test_evaluate_with_zero_offset_matches_legacy_behavior():
    rows = sample_rows()
    assert algorithm.evaluate(rows, Parameters()) == algorithm.evaluate(rows, Parameters(), offset=0.0)


def test_draft_recovers_bias_and_earns_sign_off():
    rows = make_rows(bias_logit=1.1)
    result = bias.draft(rows, Parameters(), BIASED_SETS)
    assert result["bias"]["left_pick_rate"] == 0.75
    assert result["bias"]["logit"] == pytest.approx(np.log(3.0))
    errors = result["errors"]
    assert errors["error_decreased"]
    assert errors["corrected_holdout_pair_log_loss"] < errors["original_holdout_pair_log_loss"]
    assert errors["corrected_holdout_pair_log_loss"] <= RULE["threshold"]
    assert result["eligible"]


def test_draft_without_real_bias_is_not_eligible():
    rows = make_rows(bias_logit=0.0)
    result = bias.draft(rows, Parameters(), BIASED_SETS)
    assert not result["errors"]["error_decreased"]
    assert not result["eligible"]


def test_draft_with_balanced_tickets_keeps_original_error():
    rows = make_rows(bias_logit=0.0)
    result = bias.draft(rows, Parameters(), make_sets((1, 0), (0, 1), (1, 0), (0, 1)))
    assert result["bias"]["logit"] == 0.0
    assert result["errors"]["corrected_holdout_pair_log_loss"] == pytest.approx(
        result["errors"]["original_holdout_pair_log_loss"]
    )
    assert not result["eligible"]


def test_unsigned_ranking_recomputes_when_a_new_set_posts():
    rows = make_rows(bias_logit=1.1)
    before = bias.draft(rows, Parameters(), BIASED_SETS)
    after = bias.draft(rows, Parameters(), BIASED_SETS + make_sets((0, 0)))
    assert after["bias"]["sets_in_model"] == before["bias"]["sets_in_model"] + 1
    assert after["bias"]["logit"] != before["bias"]["logit"]
    assert after["errors"] != before["errors"]


def test_app_registers_left_bias_routes():
    pytest.importorskip("psycopg_pool")
    from src.app import app
    paths = {route.path for route in app.routes}
    assert "/api/blind-sets" in paths
    assert "/api/blind-sets/{set_id}/reissue" in paths
    assert "/api/blind-tickets/{ticket_id}/return" in paths
    assert "/api/bias-rankings" in paths
    assert "/api/bias-rankings/current" in paths
    assert "/api/bias-rankings/{ranking_id}" in paths
