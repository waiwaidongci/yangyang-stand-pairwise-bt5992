from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.domain.contract import Parameters


STAND = r"^[A-Za-z0-9._-]+$"
VOLUNTEER = r"^[A-Za-z0-9._-]+$"


class BlindSetInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    dataset_id: UUID
    left_stand: str = Field(min_length=1, max_length=32, pattern=STAND)
    right_stand: str = Field(min_length=1, max_length=32, pattern=STAND)
    volunteer: str = Field(min_length=1, max_length=80, pattern=VOLUNTEER)
    expires_in_minutes: int = Field(1440, ge=1, le=10080)

    @model_validator(mode="after")
    def different_stands(self):
        if self.left_stand == self.right_stand:
            raise ValueError("A blind set needs two different stands.")
        return self


class ReissueInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    volunteer: str = Field(min_length=1, max_length=80, pattern=VOLUNTEER)
    expires_in_minutes: int = Field(1440, ge=1, le=10080)


class TicketReturnInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left_first: int = Field(ge=0, le=1)


class SignInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: UUID
    parameters: Parameters = Parameters()


class BlindTicketItem(BaseModel):
    id: UUID
    set_id: UUID
    left_stand: str
    right_stand: str
    status: str
    left_first: int | None
    issued_at: datetime
    expires_at: datetime
    returned_at: datetime | None
    late: bool


class BlindSetItem(BaseModel):
    id: UUID
    dataset_id: UUID
    pair_key: str
    volunteer: str
    state: str
    supersedes: UUID | None
    created_at: datetime
    completed_at: datetime | None
    tickets: list[BlindTicketItem]
