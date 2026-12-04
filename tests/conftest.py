from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docqa.answer import ExtractiveAnswerer
from docqa.api import create_app
from docqa.config import Settings
from docqa.service import DocQA
from docqa.store import Store

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


@pytest.fixture
def qa(tmp_path: Path) -> Iterator[DocQA]:
    service = DocQA(Store(tmp_path / "test.sqlite3"), ExtractiveAnswerer(), chunk_chars=600)
    yield service
    service.store.close()


@pytest.fixture
def loaded_qa(qa: DocQA) -> DocQA:
    for f in sorted(SAMPLES.iterdir()):
        qa.ingest(f.name, f.read_bytes())
    return qa


@pytest.fixture
def client(qa: DocQA, tmp_path: Path) -> TestClient:
    return TestClient(create_app(qa, Settings(data_dir=tmp_path, max_upload_mb=1)))
