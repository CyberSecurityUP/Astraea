from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from astraea.api.deps import get_db
from astraea.auth.rbac import Role, require_role
from astraea.db.models.model_config import ModelConfig
from astraea.db.models.user import User

router = APIRouter()


# ---- Pydantic schemas ----

class ModelConfigCreate(BaseModel):
    name: str
    model_type: str
    provider: str
    endpoint_url: Optional[str] = None
    api_key_encrypted: Optional[str] = None
    enabled: bool = True
    priority: int = 0
    config_json: Optional[dict] = None


class ModelConfigUpdate(BaseModel):
    name: Optional[str] = None
    model_type: Optional[str] = None
    provider: Optional[str] = None
    endpoint_url: Optional[str] = None
    api_key_encrypted: Optional[str] = None
    enabled: Optional[bool] = None
    priority: Optional[int] = None
    config_json: Optional[dict] = None


def _serialize_model_config(mc: ModelConfig) -> dict:
    """Serialize a ModelConfig row, masking api_key_encrypted."""
    return {
        "id": str(mc.id),
        "name": mc.name,
        "model_type": mc.model_type,
        "provider": mc.provider,
        "endpoint_url": mc.endpoint_url,
        "api_key_encrypted": "***" if mc.api_key_encrypted else None,
        "enabled": mc.enabled,
        "priority": mc.priority,
        "config_json": mc.config_json,
        "created_at": mc.created_at.isoformat() if mc.created_at else None,
        "updated_at": mc.updated_at.isoformat() if mc.updated_at else None,
    }


# ---- Presets ----

MODEL_PRESETS = [
    {"name": "EfficientNet-B4", "model_type": "detection", "provider": "local", "description": "Image deepfake detection"},
    {"name": "XceptionNet", "model_type": "detection", "provider": "local", "description": "Image deepfake baseline"},
    {"name": "ECAPA-TDNN", "model_type": "detection", "provider": "local", "description": "Audio anti-spoofing"},
    {"name": "LFCC-LCNN", "model_type": "detection", "provider": "local", "description": "Audio anti-spoofing baseline"},
    {"name": "Temporal BiLSTM", "model_type": "detection", "provider": "local", "description": "Video temporal analysis"},
    {"name": "ELA Forensic", "model_type": "forensic", "provider": "local", "description": "Error Level Analysis"},
    {"name": "JPEG Ghost", "model_type": "forensic", "provider": "local", "description": "Double compression detection"},
    {"name": "Noise Analysis", "model_type": "forensic", "provider": "local", "description": "Noise inconsistency"},
    {"name": "NSFW Classifier", "model_type": "safety", "provider": "local", "description": "NSFW content scoring"},
    {"name": "Age Estimator", "model_type": "safety", "provider": "local", "description": "Apparent age estimation"},
    {"name": "OpenAI GPT-4 Vision", "model_type": "ai_api", "provider": "openai", "description": "AI vision analysis", "requires_api_key": True},
    {"name": "Anthropic Claude Vision", "model_type": "ai_api", "provider": "anthropic", "description": "AI vision analysis", "requires_api_key": True},
    {"name": "Google Gemini Vision", "model_type": "ai_api", "provider": "google", "description": "AI vision analysis", "requires_api_key": True},
]


@router.get("/presets")
async def list_presets(
    user: User = Depends(require_role(Role.ADMIN)),
):
    return MODEL_PRESETS


# ---- CRUD endpoints ----

@router.get("")
async def list_model_configs(
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(ModelConfig).order_by(ModelConfig.priority.desc(), ModelConfig.name)
    )
    configs = result.scalars().all()
    return [_serialize_model_config(mc) for mc in configs]


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_model_config(
    body: ModelConfigCreate,
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    mc = ModelConfig(
        id=uuid.uuid4(),
        name=body.name,
        model_type=body.model_type,
        provider=body.provider,
        endpoint_url=body.endpoint_url,
        api_key_encrypted=body.api_key_encrypted,
        enabled=body.enabled,
        priority=body.priority,
        config_json=body.config_json,
    )
    db.add(mc)
    await db.commit()
    await db.refresh(mc)
    return _serialize_model_config(mc)


@router.put("/{config_id}")
async def update_model_config(
    config_id: uuid.UUID,
    body: ModelConfigUpdate,
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(ModelConfig).where(ModelConfig.id == config_id)
    )
    mc = result.scalar_one_or_none()
    if mc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model config not found",
        )

    update_data = body.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(mc, field, value)
    mc.updated_at = datetime.now(timezone.utc)
    await db.commit()
    await db.refresh(mc)
    return _serialize_model_config(mc)


@router.delete("/{config_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_model_config(
    config_id: uuid.UUID,
    user: User = Depends(require_role(Role.ADMIN)),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(ModelConfig).where(ModelConfig.id == config_id)
    )
    mc = result.scalar_one_or_none()
    if mc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Model config not found",
        )
    await db.delete(mc)
    await db.commit()
