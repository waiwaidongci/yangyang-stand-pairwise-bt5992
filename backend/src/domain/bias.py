"""Swapped blind tickets: set rules, left-bias estimation, and the sign-off gate.

A blind set pairs two tickets for the same unordered stand pair and the same
volunteer, with the left/right orientation swapped between them. Only a set
with both tickets returned can feed the left-bias estimate (齐两张才估左偏).
"""
import math

from src.domain import algorithm
from src.domain.decision import RULE
from src.domain.numeric import number

# Keeps the bias logit finite when every returned ticket picked the same side.
MIN_PICK_RATE = 0.05


def set_complete(tickets):
    return all(ticket["status"] == "returned" for ticket in tickets)


def reissue_due(tickets, now):
    """半套过期: at least one issued ticket is past its deadline and still open."""
    return any(ticket["status"] == "issued" and ticket["expires_at"] <= now for ticket in tickets)


def placement(pair_states):
    """两套并发交齐: the first completed set enters the model, later ones are archived."""
    return "archived" if "in_model" in pair_states else "in_model"


def left_pick_rate(tickets):
    picks = [ticket["left_first"] for ticket in tickets]
    if not picks:
        raise ValueError("Left bias needs at least one completed swapped set.")
    return sum(picks) / len(picks)


def bias_logit(rate):
    clamped = min(max(rate, MIN_PICK_RATE), 1 - MIN_PICK_RATE)
    return math.log(clamped / (1 - clamped))


def draft(rows, parameters, model_sets):
    """Recompute the unsigned corrected ranking from the in-model ticket ledger.

    The same deterministic holdout split validates the model before and after
    the bias offset is applied. The corrected ranking is only eligible for
    sign-off when it still passes the original threshold and its holdout error
    drops below the uncorrected error (过原门槛且误差下降).
    """
    tickets = [ticket for group in model_sets for ticket in group["tickets"]]
    rate = left_pick_rate(tickets)
    offset = bias_logit(rate)
    original = algorithm.evaluate(rows, parameters)
    corrected = algorithm.evaluate(rows, parameters, offset=offset)
    original_error = original["metrics"]["holdout_pair_log_loss"]
    corrected_error = corrected["metrics"]["holdout_pair_log_loss"]
    decreased = corrected_error < original_error
    eligible = corrected_error <= RULE["threshold"] and decreased
    return {
        "bias": {
            "left_pick_rate": number(rate),
            "logit": number(offset),
            "sets_in_model": len(model_sets),
            "tickets_count": len(tickets),
        },
        "errors": {
            "original_holdout_pair_log_loss": original_error,
            "corrected_holdout_pair_log_loss": corrected_error,
            "threshold": RULE["threshold"],
            "error_decreased": decreased,
        },
        "eligible": eligible,
        "records": corrected["records"],
        "diagnostics": corrected["diagnostics"],
    }
