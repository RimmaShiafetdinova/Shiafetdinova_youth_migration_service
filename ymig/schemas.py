"""Схема входа: одна и та же для сервиса и для проверки невалидных eval-случаев."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

Score = Field(ge=0, le=100, description="Балл направления, 0–100")


class CityScores(BaseModel):
    """Баллы города по 12 направлениям Индекса качества жизни."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_max_length=100)

    city: str | None = Field(default=None, max_length=100, description="Необязательная подпись города")
    housing: float = Score
    work: float = Score
    finance: float = Score
    health: float = Score
    education: float = Score
    transport: float = Score
    urban: float = Score
    ecology: float = Score
    safety: float = Score
    social: float = Score
    leisure: float = Score
    family: float = Score
