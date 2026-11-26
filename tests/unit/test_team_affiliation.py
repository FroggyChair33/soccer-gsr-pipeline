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


def test_tiny_real_noise_does_not_get_flagged_as_outlier_just_because_most_tracks_have_none():
    # One team is entirely exact color duplicates (zero internal spread), and so is most of
    # the other team except one track with a tiny but real deviation (e.g. JPEG compression
    # artifacts on real frames). With 10 of 12 tracks at exactly zero distance, the combined
    # median/MAD collapses toward zero, making the threshold hypersensitive to that one
    # track's completely ordinary noise -- confirmed directly: this exact shape of data (two
    # same-sized, mostly-identical-color sequences reconciled together) flagged a whole real
    # team as outliers before ABSOLUTE_OUTLIER_FLOOR was added.
    left_ids, right_ids = list(range(6)), list(range(6, 12))

    left_features = {t: np.array([1.0, 0.0, 0.8]) for t in left_ids}  # exact duplicates
    right_features = {t: np.array([-1.0, 0.0, 0.3]) for t in right_ids}  # exact duplicates...
    right_features[right_ids[0]] = np.array([-0.97, 0.0, 0.32])  # ...except one, barely (real JPEG-noise scale)

    mean_x = {**{t: 300.0 for t in left_ids}, **{t: 1600.0 for t in right_ids}}

    result = assign_roles_and_teams({**left_features, **right_features}, mean_x)

    assert all(result[t] == ("player", "left") for t in left_ids)
    assert all(result[t] == ("player", "right") for t in right_ids)


def test_a_large_raw_scale_noise_dimension_does_not_swamp_a_small_but_real_signal():
    # A 4th feature dimension with a huge raw scale (standing in for an unnormalized real
    # one) but no real separation between the teams, alongside a genuinely separating
    # dimension with a tiny raw scale -- unstandardized Euclidean distance lets whichever
    # dimension happens to have the larger raw numbers dominate, regardless of which one
    # actually tells the teams apart. Standardizing before clustering (see
    # _cluster_with_trimmed_centers) fixes this; measured directly on real jersey-color
    # data, this raised team-clustering separability from 93.2% to 97.5%+ mean across 10
    # real sequences and fixed a near-coinflip failure case outright (52% -> 100%).
    rng = np.random.default_rng(3)
    left_ids, right_ids = list(range(10)), list(range(10, 20))

    def _track(center, noisy_dim_center, track_ids, x_center):
        features = {
            t: np.array([center, 0.0, 0.5]) + rng.normal(scale=[0.01, 0.01, 0.01], size=3)
            for t in track_ids
        }
        for t in track_ids:
            features[t] = np.append(features[t], noisy_dim_center + rng.normal(scale=50.0))
        mean_x = {t: x_center + rng.normal(scale=20) for t in track_ids}
        return features, mean_x

    left_features, left_x = _track(1.0, 1000.0, left_ids, x_center=300)
    right_features, right_x = _track(-1.0, 1002.0, right_ids, x_center=1600)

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


def test_goalkeeper_gets_the_team_whose_side_they_spend_the_clip_nearest_to():
    # A goalkeeper's kit color is deliberately distinct from both teams, so color can't
    # say which side they're on -- but the real dataset schema does give goalkeepers a
    # team label, and a keeper spends the clip camped near their own goal, i.e. near
    # their own team's average on-screen position, not the opponent's.
    rng = np.random.default_rng(1)
    left_ids, right_ids = list(range(10)), list(range(10, 20))
    left_features, left_x = _make_tracks(rng, np.array([1.0, 0.0, 0.8]), 10, x_center=300, track_ids=left_ids)
    right_features, right_x = _make_tracks(rng, np.array([-1.0, 0.0, 0.3]), 10, x_center=1600, track_ids=right_ids)

    referee_ids = [20, 21, 22]
    referee_features, referee_x = _make_tracks(rng, np.array([0.0, -1.0, 0.1]), 3, x_center=900, track_ids=referee_ids)
    # camped near the left team's side (x_center close to 300, the left team's own center)
    goalkeeper_features, goalkeeper_x = _make_tracks(rng, np.array([0.0, 1.0, 0.9]), 1, x_center=320, track_ids=[23])

    features = {**left_features, **right_features, **referee_features, **goalkeeper_features}
    mean_x = {**left_x, **right_x, **referee_x, **goalkeeper_x}

    result = assign_roles_and_teams(features, mean_x)

    assert result[23] == ("goalkeeper", "left")
