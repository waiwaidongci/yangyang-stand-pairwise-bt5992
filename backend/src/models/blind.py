from collections import defaultdict
from uuid import uuid4

from psycopg.types.json import Jsonb


SET_COLS = "id, dataset_id, pair_key, volunteer, state, supersedes, created_by, created_at, completed_at"
TICKET_COLS = "id, set_id, left_stand, right_stand, status, left_first, issued_at, expires_at, returned_at, late"


def insert_set(conn, dataset_id, key, volunteer, actor_id, supersedes=None):
    return conn.execute(
        f"INSERT INTO blind_sets(id,dataset_id,pair_key,volunteer,supersedes,created_by) "
        f"VALUES (%s,%s,%s,%s,%s,%s) RETURNING {SET_COLS}",
        (uuid4(), dataset_id, key, volunteer, supersedes, actor_id),
    ).fetchone()


def insert_ticket(conn, set_id, left_stand, right_stand, expires_at):
    return conn.execute(
        f"INSERT INTO blind_tickets(id,set_id,left_stand,right_stand,expires_at) "
        f"VALUES (%s,%s,%s,%s,%s) RETURNING {TICKET_COLS}",
        (uuid4(), set_id, left_stand, right_stand, expires_at),
    ).fetchone()


def retrieve_set(conn, set_id, lock=False):
    statement = f"SELECT {SET_COLS} FROM blind_sets WHERE id=%s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (set_id,)).fetchone()


def retrieve_ticket(conn, ticket_id, lock=False):
    statement = f"SELECT {TICKET_COLS} FROM blind_tickets WHERE id=%s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (ticket_id,)).fetchone()


def set_tickets(conn, set_id):
    return conn.execute(
        f"SELECT {TICKET_COLS} FROM blind_tickets WHERE set_id=%s ORDER BY issued_at, id", (set_id,),
    ).fetchall()


def pair_sets(conn, dataset_id, key):
    return conn.execute(
        f"SELECT {SET_COLS} FROM blind_sets WHERE dataset_id=%s AND pair_key=%s ORDER BY created_at, id",
        (dataset_id, key),
    ).fetchall()


def tickets_for_sets(conn, set_ids):
    if not set_ids:
        return []
    return conn.execute(
        f"SELECT {TICKET_COLS} FROM blind_tickets WHERE set_id = ANY(%s) ORDER BY set_id, issued_at, id",
        (set_ids,),
    ).fetchall()


def sets_with_tickets(conn, dataset_id, state=None):
    query = f"SELECT {SET_COLS} FROM blind_sets WHERE dataset_id=%s"
    args = [dataset_id]
    if state is not None:
        query += " AND state=%s"
        args.append(state)
    sets = conn.execute(query + " ORDER BY created_at, id", args).fetchall()
    grouped = defaultdict(list)
    for ticket in tickets_for_sets(conn, [item["id"] for item in sets]):
        grouped[ticket["set_id"]].append(ticket)
    return [{**item, "tickets": grouped[item["id"]]} for item in sets]


def mark_returned(conn, ticket_id, left_first, late):
    return conn.execute(
        f"UPDATE blind_tickets SET status='returned', left_first=%s, returned_at=now(), late=%s "
        f"WHERE id=%s AND status='issued' RETURNING {TICKET_COLS}",
        (left_first, late, ticket_id),
    ).fetchone()


def complete_set(conn, set_id, state):
    return conn.execute(
        f"UPDATE blind_sets SET state=%s, completed_at=now() WHERE id=%s AND state='open' RETURNING {SET_COLS}",
        (state, set_id),
    ).fetchone()


def lock_dataset(conn, dataset_id):
    """Serialize set completion per dataset so the first completed set enters the model."""
    return conn.execute("SELECT id FROM datasets WHERE id=%s FOR UPDATE", (dataset_id,)).fetchone()


def insert_ranking(conn, dataset_id, parameters, snapshot, actor_id):
    return conn.execute(
        "INSERT INTO bias_rankings(id,dataset_id,parameters,snapshot,signed_by) "
        "VALUES (%s,%s,%s,%s,%s) RETURNING id, dataset_id, signed_at",
        (uuid4(), dataset_id, Jsonb(parameters), Jsonb(snapshot), actor_id),
    ).fetchone()


RANKING_COLS = "b.id, b.dataset_id, b.parameters, b.snapshot, b.signed_at, u.username AS signed_by"


def retrieve_ranking(conn, ranking_id):
    return conn.execute(
        f"SELECT {RANKING_COLS} FROM bias_rankings b JOIN users u ON u.id=b.signed_by WHERE b.id=%s",
        (ranking_id,),
    ).fetchone()


def rankings_for_dataset(conn, dataset_id):
    return conn.execute(
        f"SELECT {RANKING_COLS} FROM bias_rankings b JOIN users u ON u.id=b.signed_by "
        "WHERE b.dataset_id=%s ORDER BY b.signed_at DESC, b.id DESC",
        (dataset_id,),
    ).fetchall()
