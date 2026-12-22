"""Read the answer-free prompt used by the merge calibration backends."""


def first_prompt(row):
    """Return (optional system, first user text), without modifying media or the row."""
    if not isinstance(row, dict):
        raise ValueError("Expected a calibration record")
    system = row.get("system")
    if "messages" in row:
        if "question" in row:
            raise ValueError("Ambiguous question/messages")
        turns = row["messages"]
        if not isinstance(turns, list) or not turns:
            raise ValueError("Missing conversation")
        first = turns[0]
        if not isinstance(first, dict):
            raise ValueError("Invalid conversation turn")
        if first.get("role") == "system":
            system = first.get("content")
            first = turns[1] if len(turns) > 1 else None
        if not isinstance(first, dict) or first.get("role") != "user":
            raise ValueError("Missing first user prompt")
        question = first.get("content")
    else:
        question = row.get("question", row.get("query"))
        if isinstance(question, list) and len(question) == 1:
            question = question[0]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Missing question")
    if system is not None and not isinstance(system, str):
        raise ValueError("Invalid system prompt")
    return system, question
