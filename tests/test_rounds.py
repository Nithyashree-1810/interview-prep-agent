from app.utils.rounds import normalize_round, round_for_category


def test_normalize_round():
    assert normalize_round("Online Assessment") == "Online Assessment"
    assert normalize_round("OA") == "Online Assessment"
    assert normalize_round("Technical Round 1") == "Technical"
    assert normalize_round("Tech interview") == "Technical"
    assert normalize_round("HR round") == "HR"
    assert normalize_round("Managerial") == "Managerial"
    assert normalize_round("Unknown") == "General"
    assert normalize_round(None) == "General"


def test_round_for_category():
    assert round_for_category("Behavioral") == "HR"
    assert round_for_category("Project Deep-Dive") == "Technical"
    assert round_for_category("Something else") == "General"
