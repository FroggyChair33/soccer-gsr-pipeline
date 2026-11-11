from gsr.ingest.gamestate_parser import _load_labels, parse_pitch_lines, parse_image_sizes

SEQ_PATH = "SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-033/Labels-GameState.json"


def test_parsing_the_same_file_twice_reuses_the_cached_parse():
    _load_labels.cache_clear()

    parse_pitch_lines(SEQ_PATH)
    parse_image_sizes(SEQ_PATH)

    assert _load_labels.cache_info().hits >= 1


def test_parses_named_lines_for_a_known_frame():
    lines_by_frame = parse_pitch_lines(SEQ_PATH)

    first_frame_lines = lines_by_frame["2033000001"]

    assert "Side line top" in first_frame_lines
    point = first_frame_lines["Side line top"][0]
    assert 0.0 <= point["x"] <= 1.0
    assert 0.0 <= point["y"] <= 1.0


def test_parses_image_dimensions_per_frame():
    sizes = parse_image_sizes(SEQ_PATH)

    assert sizes["2033000001"] == (1920, 1080)
