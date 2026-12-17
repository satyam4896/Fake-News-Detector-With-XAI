from backend.app.preprocessing.format_input import format_input

def test_enriched_format_matches_training_schema():
    assert format_input(" A claim ", {"speaker": "A", "party": "B"}) == (
        "Speaker: A. Party: B. Job: unknown. Subject: unknown. Context: unknown. Statement: A claim"
    )

def test_missing_metadata_is_explicit():
    assert format_input("Claim") == "Speaker: unknown. Party: unknown. Job: unknown. Subject: unknown. Context: unknown. Statement: Claim"
