"""
HRES API Test Suite
Tests all FastAPI endpoints for correct connectivity and response structure.

Run with: python tests/test_api.py  (from project root)
"""
import sys
import time
import requests

BASE_URL = "http://localhost:8000"


def print_section(title):
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_pass(msg):
    print(f"  OK  {msg}")


def print_fail(msg):
    print(f"  FAIL  {msg}")


def print_info(key, value):
    print(f"        {key}: {value}")


def test_root():
    print_section("TEST 1 -- Root  GET /")
    try:
        r = requests.get(f"{BASE_URL}/", timeout=10)
        assert r.status_code == 200, f"Expected 200, got {r.status_code}"
        data = r.json()
        assert "message" in data and "version" in data
        print_pass("Status 200 OK")
        print_info("message", data["message"])
        print_info("version", data["version"])
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_health():
    print_section("TEST 2 -- Health  GET /health")
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=10)
        assert r.status_code == 200
        assert r.json().get("status") == "healthy"
        print_pass("Status 200 OK -- backend is healthy")
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_preloaded_pdfs():
    print_section("TEST 3 -- Preloaded PDFs  GET /api/preloaded-pdfs")
    try:
        r = requests.get(f"{BASE_URL}/api/preloaded-pdfs", timeout=10)
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list) and len(data) > 0
        print_pass(f"Returned {len(data)} preloaded PDFs")
        for pdf in data[:5]:
            print_info("PDF", f"{pdf['filename']} -> '{pdf['display_name']}'")
        if len(data) > 5:
            print_info("...", f"and {len(data) - 5} more")
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_cors():
    print_section("TEST 4 -- CORS (Frontend -> Backend)")
    try:
        headers = {
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        }
        r = requests.options(f"{BASE_URL}/api/predict", headers=headers, timeout=10)
        acao = r.headers.get("access-control-allow-origin", "")
        print_info("access-control-allow-origin", acao or "(not set)")
        if "5173" in acao or acao == "*":
            print_pass("CORS allows http://localhost:5173")
            return True
        else:
            print_fail("CORS header missing for http://localhost:5173")
            return False
    except Exception as e:
        print_fail(str(e))
        return False


def test_predict_validation():
    print_section("TEST 5 -- Input Validation  POST /api/predict")
    try:
        r = requests.post(f"{BASE_URL}/api/predict", timeout=10)
        assert r.status_code == 422, f"Expected 422, got {r.status_code}"
        print_pass("Empty body -> 422 Unprocessable Entity (correct)")
        r2 = requests.post(f"{BASE_URL}/api/predict", data={"question": "What is this?"}, timeout=10)
        assert r2.status_code == 422, f"Expected 422, got {r2.status_code}"
        print_pass("Missing answer -> 422 Unprocessable Entity (correct)")
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_predict_bad_pdf():
    print_section("TEST 6 -- Nonexistent PDF  POST /api/predict")
    try:
        data = {
            "preloaded_pdf": "nonexistent_file.pdf",
            "question": "What is this device?",
            "answer": "It is a smartphone.",
        }
        r = requests.post(f"{BASE_URL}/api/predict", data=data, timeout=10)
        assert r.status_code == 404, f"Expected 404, got {r.status_code}"
        print_pass(f"Nonexistent PDF -> 404 Not Found (correct)")
        print_info("detail", r.json().get("detail", ""))
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_openapi():
    print_section("TEST 7 -- OpenAPI Docs  GET /docs")
    try:
        r = requests.get(f"{BASE_URL}/docs", timeout=10)
        assert r.status_code == 200
        print_pass("Swagger UI accessible at http://localhost:8000/docs")
        r2 = requests.get(f"{BASE_URL}/openapi.json", timeout=10)
        assert r2.status_code == 200
        paths = list(r2.json().get("paths", {}).keys())
        print_pass(f"OpenAPI schema loaded -- {len(paths)} routes")
        for p in paths:
            print_info("route", p)
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_frontend():
    print_section("TEST 8 -- Frontend  GET http://localhost:5173/")
    try:
        r = requests.get("http://localhost:5173/", timeout=10)
        assert r.status_code == 200
        print_pass("Frontend reachable at http://localhost:5173/")
        print_info("Content-Type", r.headers.get("Content-Type", ""))
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_frontend_proxy():
    print_section("TEST 9 -- Vite Proxy  http://localhost:5173/api/preloaded-pdfs")
    try:
        r = requests.get("http://localhost:5173/api/preloaded-pdfs", timeout=15)
        assert r.status_code == 200, f"Expected 200, got {r.status_code}"
        data = r.json()
        assert isinstance(data, list) and len(data) > 0
        print_pass(f"Vite proxy forwards /api -> backend (got {len(data)} PDFs)")
        return True
    except Exception as e:
        print_fail(str(e))
        return False


def test_predict_real():
    print_section("TEST 10 -- Full Prediction  POST /api/predict (apple_watch.pdf)")
    print("  (Loads ML models on first call -- may take 1-2 min...)")
    try:
        data = {
            "preloaded_pdf": "apple_watch.pdf",
            "question": "What is the battery life of the Apple Watch?",
            "answer": "The Apple Watch has a battery life of up to 18 hours.",
        }
        start = time.time()
        r = requests.post(f"{BASE_URL}/api/predict", data=data, timeout=300)
        elapsed = time.time() - start
        assert r.status_code == 200, f"Expected 200, got {r.status_code}\n{r.text}"
        result = r.json()
        print_pass(f"Status 200 OK  ({elapsed:.1f}s)")
        print_info("success", result.get("success"))

        wb = result.get("whitebox")
        wb_err = result.get("whitebox_error")
        if wb:
            print_pass("Whitebox pipeline OK")
            print_info("  model", wb.get("model"))
            print_info("  label", wb.get("label"))
            print_info("  confidence", f"{wb.get('confidence', 0):.3f}")
        else:
            print_fail(f"Whitebox failed: {wb_err}")

        bb = result.get("blackbox")
        bb_err = result.get("blackbox_error")
        if bb:
            print_pass("Blackbox pipeline OK")
            print_info("  verdict", bb.get("verdict"))
            print_info("  entailment", f"{bb.get('entailment', 0):.3f}")
            print_info("  contradiction", f"{bb.get('contradiction', 0):.3f}")
        else:
            print_fail(f"Blackbox failed: {bb_err}")

        return wb is not None or bb is not None
    except Exception as e:
        print_fail(str(e))
        return False


if __name__ == "__main__":
    print("\n" + "#" * 60)
    print("  HRES -- Hallucination Risk Estimation System")
    print("  Full API Test Suite  (10 tests)")
    print("#" * 60)

    results = {
        "root":           test_root(),
        "health":         test_health(),
        "preloaded_pdfs": test_preloaded_pdfs(),
        "cors":           test_cors(),
        "validation":     test_predict_validation(),
        "bad_pdf":        test_predict_bad_pdf(),
        "openapi":        test_openapi(),
        "frontend":       test_frontend(),
        "frontend_proxy": test_frontend_proxy(),
        "predict_real":   test_predict_real(),
    }

    print_section("SUMMARY")
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    for name, ok in results.items():
        status = "PASS" if ok else "FAIL"
        print(f"  {status:<6}  {name}")
    print(f"\n  Result: {passed}/{total} tests passed")
    if passed == total:
        print("  All tests passed! Frontend <-> Backend fully connected.\n")
        sys.exit(0)
    else:
        print("  Some tests failed -- check output above.\n")
        sys.exit(1)
