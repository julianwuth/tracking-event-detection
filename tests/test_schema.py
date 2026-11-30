from tracking_events import schema


def test_class_order_is_stable() -> None:
    assert schema.CLASS_NAMES == ("no_event", "pass", "shot", "other")
    assert schema.CLASS_TO_INT["no_event"] == schema.NO_EVENT == 0
    assert set(schema.EVENT_CLASSES) == set(schema.CLASS_NAMES) - {"no_event"}


def test_seven_matches() -> None:
    assert len(schema.MATCH_IDS) == 7 and len(set(schema.MATCH_IDS)) == 7
