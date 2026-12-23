import io, json, os, sys
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "samples"))
from make_powerfuel_pdf import build
import app.main as m
from packguard.ocr_engine import PageOCRResult, TextBlock

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
SAMPLES = os.path.join(os.path.dirname(__file__), "..", "samples")
client = TestClient(m.app)


@pytest.fixture(scope="module")
def pdf_bytes(tmp_path_factory):
    return open(build(str(tmp_path_factory.mktemp("p") / "bar.pdf")), "rb").read()


def post(files):
    return client.post("/api/analyze", files=[("files", f) for f in files])


def test_health_and_index_served():
    assert client.get("/api/health").json() == {"status": "ok"}
    r = client.get("/")
    assert r.status_code == 200 and "PackGuard AI" in r.text


def test_analyze_pdf_returns_findings_and_downloadable_report(pdf_bytes):
    r = post([("bar.pdf", pdf_bytes, "application/pdf")])
    assert r.status_code == 200
    d = r.json()
    assert d["overall"] == "NEEDS CORRECTION" and d["from_ocr"] is False and d["files"] == ["bar.pdf"]
    ids = {f["rule_id"]: f for f in d["findings"]}
    assert ids["R05"]["status"] == "FLAG" and ids["R05"]["recommendation"]
    assert "15" in ids["C03"]["message"] and ids["C03"]["explanation"]
    pdf = client.get(f"/api/report/{d['id']}.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF" and pdf.headers["content-type"] == "application/pdf"


def test_uploads_are_deleted_after_analysis(pdf_bytes):
    before = {p for p in os.listdir(m._work) if os.path.isdir(os.path.join(m._work, p))}
    post([("bar.pdf", pdf_bytes, "application/pdf")])
    after = {p for p in os.listdir(m._work) if os.path.isdir(os.path.join(m._work, p))}
    assert after == before


def test_formulation_reference_is_exported_and_retained_after_correction(pdf_bytes):
    response = client.post(
        "/api/analyze",
        files={"files": ("bar.pdf", pdf_bytes, "application/pdf")},
        data={"animal_fat": "absent", "animal_fat_reference": "Approved specification PG-17"},
    )
    assert response.status_code == 200
    result = response.json()
    assert any("Approved specification PG-17" in note for note in result["notes"])

    reviewed = client.post(f"/api/review/{result['id']}", json={
        "changes": {"batch_number": "TEST123"}, "reason": "Checked the printed batch",
    })
    assert reviewed.status_code == 200
    report = client.get(f"/api/report/{reviewed.json()['id']}.pdf")
    assert report.status_code == 200
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(report.content)).pages)
    assert "Approved specification PG-17" in text


@pytest.mark.parametrize("name,data,code", [
    ("notes.txt", b"hello", 400), ("evil.exe", b"MZ", 400), ("empty.pdf", b"", 400)])
def test_bad_uploads_rejected(name, data, code):
    assert post([(name, data, "application/octet-stream")]).status_code == code


def test_too_many_files_rejected():
    files = [(f"{i}.jpg", b"x", "image/jpeg") for i in range(m.MAX_FILES + 1)]
    assert post(files).status_code == 400


def test_oversize_rejected(monkeypatch):
    monkeypatch.setattr(m, "MAX_BYTES", 10)
    assert post([("a.pdf", b"x" * 50, "application/pdf")]).status_code == 413


def test_corrupt_pdf_gives_friendly_error():
    r = post([("bad.pdf", b"%PDF-1.4 not really", "application/pdf")])
    assert r.status_code == 422 and "could not be read" in r.json()["detail"]


def test_client_filename_cannot_escape_workdir(pdf_bytes):
    r = post([("../../../etc/evil.pdf", pdf_bytes, "application/pdf")])
    assert r.status_code == 200 and not os.path.exists("/etc/evil.pdf")


def test_report_id_validation():
    assert client.get("/api/report/..%2f..%2fetc%2fpasswd.pdf").status_code == 404
    assert client.get("/api/report/doesnotexist.pdf").status_code == 404


def test_images_use_ocr_engine_and_missing_ocr_is_a_clear_503(monkeypatch):
    class Fake:
        n = 0
        def run(self, image, page_number=0):
            name = ["noice_front", "noice_back"][Fake.n % 2]; Fake.n += 1
            d = json.load(open(os.path.join(FIX, name + ".json")))
            return PageOCRResult(page_number, "ocr_fallback", [TextBlock(x["text"], x["confidence"], tuple(map(tuple, x["bbox"]))) for x in d])
    monkeypatch.setattr(m, "get_engine", lambda: Fake())
    imgs = [(n, open(os.path.join(SAMPLES, n), "rb").read(), "image/jpeg") for n in ("noice_front.jpg", "noice_back.jpg")]
    d = post(imgs).json()
    assert d["from_ocr"] is True and d["overall"] == "NEEDS REVIEW" and d["counts"]["FLAG"] == 0

    def boom():
        raise m.OCRUnavailable("The OCR engine could not be started.")
    monkeypatch.setattr(m, "get_engine", boom)
    r = post(imgs)
    assert r.status_code == 503 and "OCR engine" in r.json()["detail"]
