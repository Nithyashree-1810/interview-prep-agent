from app.utils.privacy import redact_pii


def test_masks_contact_details_but_keeps_resume_numbers():
    text = "a@b.com | +91 98765 43210 | linkedin.com/in/x | CGPA 8.81 | 2022-2026 | 13 tests"
    out = redact_pii(text)
    assert "[email]" in out and "[phone]" in out and "[linkedin]" in out
    assert "8.81" in out and "2022-2026" in out and "13 tests" in out
