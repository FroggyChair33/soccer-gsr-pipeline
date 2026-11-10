from gsr.ingest.gamestate_parser import parse_game_half


def test_parses_game_id_and_half_from_game_time_start():
    # SNGS-021 and SNGS-026 are both clips from game 2, first half -- same camera
    # framing and kits, the basis for cross-clip team-label reconciliation.
    assert parse_game_half("SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-021/Labels-GameState.json") == ("2", "1")
    assert parse_game_half("SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-026/Labels-GameState.json") == ("2", "1")


def test_distinguishes_the_second_half_of_the_same_game():
    assert parse_game_half("SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-029/Labels-GameState.json") == ("2", "2")
