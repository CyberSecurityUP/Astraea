"""Shared test fixtures for Astraea test suite."""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import torch
from sqlalchemy.ext.asyncio import AsyncSession


# ---------------------------------------------------------------------------
# Event loop
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


# ---------------------------------------------------------------------------
# Mock database session
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_db():
    """Return an AsyncMock pretending to be an AsyncSession."""
    session = AsyncMock(spec=AsyncSession)
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.add = MagicMock()
    return session


# ---------------------------------------------------------------------------
# Dummy image / audio data
# ---------------------------------------------------------------------------

@pytest.fixture
def dummy_rgb_image():
    """Return a random 224×224 RGB numpy array (uint8)."""
    return np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)


@pytest.fixture
def dummy_rgb_image_pil(dummy_rgb_image):
    """Return a PIL Image from dummy_rgb_image."""
    from PIL import Image
    return Image.fromarray(dummy_rgb_image)


@pytest.fixture
def dummy_audio():
    """Return 1 second of random float32 audio at 16 kHz."""
    return np.random.randn(16000).astype(np.float32)


@pytest.fixture
def dummy_jpeg_bytes():
    """Return valid JPEG bytes from a tiny red image."""
    from PIL import Image
    import io
    img = Image.new("RGB", (8, 8), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def dummy_png_bytes():
    """Return valid PNG bytes from a tiny blue image."""
    from PIL import Image
    import io
    img = Image.new("RGB", (8, 8), color="blue")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# User helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_user_id():
    return uuid.uuid4()


@pytest.fixture
def sample_submission_id():
    return uuid.uuid4()


# ---------------------------------------------------------------------------
# Torch device
# ---------------------------------------------------------------------------

@pytest.fixture
def device():
    return "cpu"
