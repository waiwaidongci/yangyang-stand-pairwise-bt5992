from datetime import datetime, timedelta, timezone

from src.database import pool
from src.domain import algorithm, bias
from src.domain.contract import Parameters
from src.errors import Problem
from src.models import audit, blind, datasets


def ticket_view(ticket):
    return {
        "id": str(ticket["id"]),
        "set_id": str(ticket["set_id"]),
        "left_stand": ticket["left_stand"],
        "right_stand": ticket["right_stand"],
        "status": ticket["status"],
        "left_first": ticket["left_first"],
        "issued_at": ticket["issued_at"].isoformat(),
        "expires_at": ticket["expires_at"].isoformat(),
        "returned_at": ticket["returned_at"].isoformat() if ticket["returned_at"] else None,
        "late": ticket["late"],
    }


def set_view(group, tickets=None):
    return {
        "id": str(group["id"]),
        "dataset_id": str(group["dataset_id"]),
        "pair_key": group["pair_key"],
        "volunteer": group["volunteer"],
        "state": group["state"],
        "supersedes": str(group["supersedes"]) if group["supersedes"] else None,
        "created_at": group["created_at"].isoformat(),
        "completed_at": group["completed_at"].isoformat() if group["completed_at"] else None,
        "tickets": [ticket_view(ticket) for ticket in (tickets if tickets is not None else group["tickets"])],
    }


def observed_context(dataset):
    try:
        return algorithm.prepare(dataset["rows"])
    except ValueError as error:
        raise Problem(422, "invalid_observations", str(error)) from None


def issue_set(data, actor_id):
    with pool.connection() as conn:
        dataset = datasets.retrieve(conn, data.dataset_id)
        if dataset is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        ctx = observed_context(dataset)
        key = algorithm.pair_key(data.left_stand, data.right_stand)
        if data.left_stand not in ctx["profiles"] or data.right_stand not in ctx["profiles"]:
            raise Problem(422, "stand_not_observed", "Both stands must appear in the observation batch.")
        if key not in set(ctx["groups"]):
            raise Problem(422, "pair_not_observed", "Blind sets require an observed comparison pair.")
        if key in {ctx["groups"][pos] for pos in ctx["holdout"]}:
            raise Problem(422, "holdout_pair_exempt", "The original holdout pair does not get blind tickets.")
        existing = blind.pair_sets(conn, data.dataset_id, key)
        if any(item["state"] == "in_model" for item in existing):
            raise Problem(409, "pair_already_modeled", "A completed set already feeds the model for this pair.")
        if any(item["state"] == "open" for item in existing):
            raise Problem(409, "set_already_open", "An open set already covers this pair; reissue it after half of it expires.")
        expires_at = datetime.now(timezone.utc) + timedelta(minutes=data.expires_in_minutes)
        group = blind.insert_set(conn, data.dataset_id, key, data.volunteer, actor_id)
        tickets = [
            blind.insert_ticket(conn, group["id"], data.left_stand, data.right_stand, expires_at),
            blind.insert_ticket(conn, group["id"], data.right_stand, data.left_stand, expires_at),
        ]
        audit.record(conn, actor_id, "blind_set.issued", group["id"], {
            "dataset_id": str(data.dataset_id), "pair_key": key, "volunteer": data.volunteer,
        })
    return set_view(group, tickets)


def reissue(set_id, data, actor_id):
    with pool.connection() as conn:
        group = blind.retrieve_set(conn, set_id, lock=True)
        if group is None:
            raise Problem(404, "set_missing", "Blind set was not found.")
        if group["state"] != "open":
            raise Problem(409, "set_not_open", "Only an open set can be reissued.")
        tickets = blind.set_tickets(conn, set_id)
        now = datetime.now(timezone.utc)
        if not bias.reissue_due(tickets, now):
            raise Problem(409, "set_not_expired", "Reissue needs at least half of the set past its deadline.")
        if data.volunteer == group["volunteer"]:
            raise Problem(422, "replacement_volunteer_must_differ", "Reissue must name a different volunteer.")
        if any(item["state"] == "in_model" for item in blind.pair_sets(conn, group["dataset_id"], group["pair_key"])):
            raise Problem(409, "pair_already_modeled", "A completed set already feeds the model for this pair.")
        expires_at = now + timedelta(minutes=data.expires_in_minutes)
        fresh = blind.insert_set(conn, group["dataset_id"], group["pair_key"], data.volunteer, actor_id, supersedes=set_id)
        fresh_tickets = [
            blind.insert_ticket(conn, fresh["id"], ticket["left_stand"], ticket["right_stand"], expires_at)
            for ticket in tickets
        ]
        audit.record(conn, actor_id, "blind_set.reissued", fresh["id"], {
            "dataset_id": str(group["dataset_id"]), "pair_key": group["pair_key"],
            "volunteer": data.volunteer, "supersedes": str(set_id),
        })
    return set_view(fresh, fresh_tickets)


def return_ticket(ticket_id, data, actor_id):
    with pool.connection() as conn:
        ticket = blind.retrieve_ticket(conn, ticket_id, lock=True)
        if ticket is None:
            raise Problem(404, "ticket_missing", "Blind ticket was not found.")
        if ticket["status"] == "returned":
            if ticket["left_first"] != data.left_first:
                raise Problem(409, "ticket_finalized", "This ticket already records a different decision.")
            group = blind.retrieve_set(conn, ticket["set_id"])
            return set_view(group, blind.set_tickets(conn, ticket["set_id"]))
        group = blind.retrieve_set(conn, ticket["set_id"], lock=True)
        # Late original tickets are still recorded and can complete their set.
        late = datetime.now(timezone.utc) > ticket["expires_at"]
        blind.mark_returned(conn, ticket_id, data.left_first, late)
        tickets = blind.set_tickets(conn, ticket["set_id"])
        if bias.set_complete(tickets):
            blind.lock_dataset(conn, group["dataset_id"])
            states = [item["state"] for item in blind.pair_sets(conn, group["dataset_id"], group["pair_key"])]
            state = bias.placement(states)
            group = blind.complete_set(conn, group["id"], state) or blind.retrieve_set(conn, group["id"])
            audit.record(conn, actor_id, "blind_set.completed", group["id"], {
                "dataset_id": str(group["dataset_id"]), "pair_key": group["pair_key"], "state": group["state"],
            })
        audit.record(conn, actor_id, "blind_ticket.returned", ticket_id, {
            "set_id": str(ticket["set_id"]), "late": late, "left_first": data.left_first,
        })
        tickets = blind.set_tickets(conn, ticket["set_id"])
    return set_view(group, tickets)


def list_sets(dataset_id):
    with pool.connection() as conn:
        if datasets.retrieve(conn, dataset_id) is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        groups = blind.sets_with_tickets(conn, dataset_id)
    return [set_view(group) for group in groups]


def build_draft(dataset, parameters, model_sets):
    try:
        result = bias.draft(dataset["rows"], parameters, model_sets)
    except ValueError as error:
        raise Problem(422, "invalid_observations", str(error)) from None
    return {
        "dataset_id": str(dataset["id"]),
        "dataset_sha256": dataset["checksum"],
        "parameters": parameters.model_dump(),
        **result,
        "sets": [set_view(group) for group in model_sets],
    }


def current(dataset_id, shrinkage):
    parameters = Parameters() if shrinkage is None else Parameters(shrinkage=shrinkage)
    with pool.connection() as conn:
        dataset = datasets.retrieve(conn, dataset_id)
        if dataset is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        model_sets = blind.sets_with_tickets(conn, dataset_id, state="in_model")
    if not model_sets:
        raise Problem(409, "no_completed_sets", "Left bias needs at least one completed swapped set.")
    # The unsigned ranking is recomputed from the current ledger on every read.
    return {"signed": False, **build_draft(dataset, parameters, model_sets)}


def sign(data, actor_id):
    with pool.connection() as conn:
        dataset = datasets.retrieve(conn, data.dataset_id)
        if dataset is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        model_sets = blind.sets_with_tickets(conn, dataset_id, state="in_model")
        if not model_sets:
            raise Problem(409, "no_completed_sets", "Left bias needs at least one completed swapped set.")
        payload = build_draft(dataset, data.parameters, model_sets)
        if not payload["eligible"]:
            errors = payload["errors"]
            raise Problem(
                409, "correction_not_earned",
                f"Corrected error {errors['corrected_holdout_pair_log_loss']} must stay "
                f"<= {errors['threshold']} and below the original {errors['original_holdout_pair_log_loss']}.",
            )
        snapshot = {key: payload[key] for key in (
            "dataset_id", "dataset_sha256", "parameters", "bias", "errors", "records", "diagnostics", "sets",
        )}
        ranking = blind.insert_ranking(conn, data.dataset_id, data.parameters.model_dump(), snapshot, actor_id)
        audit.record(conn, actor_id, "bias_ranking.signed", ranking["id"], {
            "dataset_id": str(data.dataset_id), **payload["errors"],
        })
        saved = blind.retrieve_ranking(conn, ranking["id"])
    return shape_ranking(saved)


def shape_ranking(row):
    return {
        "id": str(row["id"]),
        "dataset_id": str(row["dataset_id"]),
        "signed": True,
        "signed_by": row["signed_by"],
        "signed_at": row["signed_at"].isoformat(),
        "parameters": row["parameters"],
        "snapshot": row["snapshot"],
    }


def list_rankings(dataset_id):
    with pool.connection() as conn:
        if datasets.retrieve(conn, dataset_id) is None:
            raise Problem(404, "dataset_missing", "Observation batch was not found.")
        rows = blind.rankings_for_dataset(conn, dataset_id)
    return [
        {
            "id": str(row["id"]),
            "dataset_id": str(row["dataset_id"]),
            "signed": True,
            "signed_by": row["signed_by"],
            "signed_at": row["signed_at"].isoformat(),
            "errors": row["snapshot"]["errors"],
            "sets_in_model": row["snapshot"]["bias"]["sets_in_model"],
        }
        for row in rows
    ]


def ranking_detail(ranking_id):
    with pool.connection() as conn:
        row = blind.retrieve_ranking(conn, ranking_id)
    if row is None:
        raise Problem(404, "ranking_missing", "Signed ranking was not found.")
    return shape_ranking(row)
