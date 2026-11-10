import numpy as np

from gsr.team.affiliation import assign_roles_and_teams


def _make_tracks(rng, center, n, x_center, track_ids):
    features = {t: center + rng.normal(scale=0.03, size=3) for t in track_ids}
    mean_x = {t: x_center + rng.normal(scale=20) for t in track_ids}
    return features, mean_x


def test_two_team_clusters_get_labeled_left_and_right_by_screen_position():
    rng = np.random.default_rng(0)
    left_ids = list(range(10))
    right_ids = list(range(10, 20))

    left_features, left_x = _make_tracks(rng, np.array([1.0, 0.0, 0.8]), 10, x_center=300, track_ids=left_ids)
    right_features, right_x = _make_tracks(rng, np.array([-1.0, 0.0, 0.3]), 10, x_center=1600, track_ids=right_ids)

    features = {**left_features, **right_features}
    mean_x = {**left_x, **right_x}

    result = assign_roles_and_teams(features, mean_x)

    assert all(result[t] == ("player", "left") for t in left_ids)
    assert all(result[t] == ("player", "right") for t in right_ids)


def test_separates_teams_on_saturation_even_when_hue_barely_differs():
    # Real broadcast footage case: both teams wear a similar hue, and saturation is the
    # only real signal -- but saturation's natural range (~0.1-0.5) is numerically smaller
    # than hue's jitter in [cos,sin] space. Unstandardized features let hue noise dominate
    # the distance metric and swamp the real saturation signal.
    rng = np.random.default_rng(2)
    low_sat_ids, high_sat_ids = list(range(10)), list(range(10, 20))
    low_sat_features, low_sat_x = _make_tracks(rng, np.array([-0.7, -0.7, 0.15]), 10, x_center=300, track_ids=low_sat_ids)
    high_sat_features, high_sat_x = _make_tracks(rng, np.array([-0.7, -0.7, 0.45]), 10, x_center=1600, track_ids=high_sat_ids)

    features = {**low_sat_features, **high_sat_features}
    mean_x = {**low_sat_x, **high_sat_x}

    result = assign_roles_and_teams(features, mean_x)

    assert len({result[t] for t in low_sat_ids}) == 1
    assert len({result[t] for t in high_sat_ids}) == 1
    assert result[low_sat_ids[0]] != result[high_sat_ids[0]]


def test_lone_color_outlier_among_many_outliers_is_the_goalkeeper():
    rng = np.random.default_rng(1)
    left_ids, right_ids = list(range(10)), list(range(10, 20))
    left_features, left_x = _make_tracks(rng, np.array([1.0, 0.0, 0.8]), 10, x_center=300, track_ids=left_ids)
    right_features, right_x = _make_tracks(rng, np.array([-1.0, 0.0, 0.3]), 10, x_center=1600, track_ids=right_ids)

    referee_ids = [20, 21, 22]
    referee_features, referee_x = _make_tracks(rng, np.array([0.0, -1.0, 0.1]), 3, x_center=900, track_ids=referee_ids)
    goalkeeper_features, goalkeeper_x = _make_tracks(rng, np.array([0.0, 1.0, 0.9]), 1, x_center=900, track_ids=[23])

    features = {**left_features, **right_features, **referee_features, **goalkeeper_features}
    mean_x = {**left_x, **right_x, **referee_x, **goalkeeper_x}

    result = assign_roles_and_teams(features, mean_x)

    assert all(result[t][0] == "referee" for t in referee_ids)
    assert result[23][0] == "goalkeeper"
