"""Shared input format for metadata-enriched LIAR training and serving."""
FIELDS = ("speaker", "party", "job", "subject", "context")

def format_input(statement, metadata=None):
    metadata = metadata or {}
    values = []
    for field in FIELDS:
        value = metadata.get(field)
        value = str(value).strip() if value is not None else ""
        values.append(f"{field.title()}: {value or 'unknown'}. ")
    return "".join(values) + "Statement: " + str(statement).strip()
