"""Tests for the tactical memory-formation prompt instruction (CE05 / NPC-2616)."""

from mind.cognitive_architecture.nodes.reflection.node import TACTICAL_BREVITY_INSTRUCTION


def test_tactical_brevity_instruction_preserves_everyday_facts_and_skips_trivia() -> None:
    """The lean tactical instruction should keep concise working memory while storing
    single-sentence facts/requests/people news and skipping greetings/movements."""
    text = TACTICAL_BREVITY_INSTRUCTION.lower()
    assert "still store memories" in text
    assert "single-sentence memory" in text
    assert "names and details" in text
    assert "greetings, goodbyes, invitations to talk" in text
    assert "your own movements, waiting and plans" in text
