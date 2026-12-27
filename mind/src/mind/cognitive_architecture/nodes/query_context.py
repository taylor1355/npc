"""What a memory search may be told about the moment, shared by both query nodes."""

from mind.cognitive_architecture.observations import MindEvent, MindEventType

# Interactions that are only talk between people.
SOCIAL_INTERACTIONS = frozenset({"conversation", "chat"})

# Events whose rendering says what happened in words. The rest are left out: the mind's own
# choices and bid bookkeeping would search for the machinery, a conversation update carries
# only an id (the typed transcript holds the words), and "Interaction started: chat" names
# nothing a memory would be about.
_SEARCHABLE_EVENTS = frozenset(
    {
        MindEventType.DEED_PERCEIVED,
        MindEventType.ERROR,
        MindEventType.INTERACTION_BID_REJECTED,
        MindEventType.INTERACTION_CANCELED,
    }
)


def searchable_events(events: list[MindEvent]) -> list[MindEvent]:
    """The events worth searching memory for, in the order given."""
    return [event for event in events if event.event_type in _SEARCHABLE_EVENTS]
