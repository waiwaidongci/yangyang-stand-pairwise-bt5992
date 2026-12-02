from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Query

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.schemas.blind import (
    BlindSetInput,
    BlindSetItem,
    ReissueInput,
    SignInput,
    TicketReturnInput,
)
from src.security import current_user, require
from src.services import blind


router = APIRouter(tags=["Left-bias correction"])


@router.post("/blind-sets", response_model=BlindSetItem, status_code=201)
def issue(data: BlindSetInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"blind-issue:{user['id']}", 20):
        raise Problem(429, "blind_limited", "Blind set quota reached.")
    return blind.issue_set(data, user["id"])


@router.get("/blind-sets", response_model=list[BlindSetItem])
def list_sets(dataset_id: UUID, _user=Depends(current_user)):
    return blind.list_sets(dataset_id)


@router.post("/blind-sets/{set_id}/reissue", response_model=BlindSetItem, status_code=201)
def reissue(set_id: UUID, data: ReissueInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"blind-reissue:{user['id']}", 20):
        raise Problem(429, "blind_limited", "Blind set quota reached.")
    return blind.reissue(set_id, data, user["id"])


@router.post("/blind-tickets/{ticket_id}/return", response_model=BlindSetItem)
def return_ticket(ticket_id: UUID, data: TicketReturnInput, user=Depends(require(Role.ANALYST))):
    if not write_allowed(f"blind-return:{user['id']}", 60):
        raise Problem(429, "blind_limited", "Ticket return quota reached.")
    return blind.return_ticket(ticket_id, data, user["id"])


@router.get("/bias-rankings/current")
def current_ranking(
    dataset_id: UUID,
    shrinkage: Annotated[float | None, Query(ge=0.03, le=0.5)] = None,
    _user=Depends(current_user),
):
    return blind.current(dataset_id, shrinkage)


@router.post("/bias-rankings", status_code=201)
def sign(data: SignInput, user=Depends(require(Role.REVIEWER))):
    if not write_allowed(f"bias-sign:{user['id']}", 20):
        raise Problem(429, "blind_limited", "Sign-off quota reached.")
    return blind.sign(data, user["id"])


@router.get("/bias-rankings")
def list_rankings(dataset_id: UUID, _user=Depends(current_user)):
    return blind.list_rankings(dataset_id)


@router.get("/bias-rankings/{ranking_id}")
def ranking_detail(ranking_id: UUID, _user=Depends(current_user)):
    return blind.ranking_detail(ranking_id)
