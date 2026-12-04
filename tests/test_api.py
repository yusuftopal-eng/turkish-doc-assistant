from fastapi.testclient import TestClient

from tests.conftest import SAMPLES


def _upload(client: TestClient, name: str, data: bytes) -> dict:
    r = client.post("/api/documents", files={"file": (name, data)})
    return {"status": r.status_code, **r.json()}


def test_full_flow(client: TestClient) -> None:
    assert client.get("/health").json()["documents"] == 0
    for f in sorted(SAMPLES.iterdir()):
        assert _upload(client, f.name, f.read_bytes())["status"] == 201

    docs = client.get("/api/documents").json()
    assert [d["name"] for d in docs] == [
        "bilgi-guvenligi-politikasi.pdf",
        "calisan-el-kitabi.md",
        "iade-ve-garanti.docx",
    ]
    assert docs[0]["pages"] == 3

    r = client.post("/api/ask", json={"question": "Kutusu açılmış ürünü iade edebilir miyim?"}).json()
    assert "arızalıysa" in r["answer"]
    assert r["citations"][0]["document"] == "iade-ve-garanti.docx"
    assert r["citations"][0]["section"] == "Donanım İadesi"

    pdf_id = docs[0]["id"]
    scoped = client.post("/api/ask", json={"question": "iade", "document_ids": [pdf_id]}).json()
    assert all(s["document_id"] == pdf_id for s in scoped["sources"])

    assert client.delete(f"/api/documents/{pdf_id}").status_code == 204
    assert client.delete(f"/api/documents/{pdf_id}").status_code == 404
    r = client.post("/api/ask", json={"question": "Parola en az kaç karakter olmalı?"}).json()
    assert all(s["document"] != "bilgi-guvenligi-politikasi.pdf" for s in r["sources"])


def test_duplicate_upload_is_detected_by_content(client: TestClient) -> None:
    first = _upload(client, "a.md", "Garanti iki yıldır.".encode())
    second = _upload(client, "renamed.md", "Garanti iki yıldır.".encode())
    assert second["duplicate"] is True and second["document"]["id"] == first["document"]["id"]


def test_upload_validation(client: TestClient) -> None:
    assert _upload(client, "x.exe", b"MZ")["status"] == 422
    assert _upload(client, "empty.md", b"   ")["status"] == 422
    assert _upload(client, "big.txt", b"a" * (1024 * 1024 + 1))["status"] == 413


def test_question_validation(client: TestClient) -> None:
    assert client.post("/api/ask", json={"question": "a"}).status_code == 422
    assert client.post("/api/ask", json={"question": "geçerli soru", "top_k": 50}).status_code == 422


def test_ui_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "Belge Asistanı" in r.text
