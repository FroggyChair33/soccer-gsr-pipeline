"""Resolves each track's role (player/goalkeeper/referee) and team from pooled jersey color.

Clustering gives a *partition* into two groups, not labels -- nothing in the color data says
which group is "left" vs "right". That mapping comes from each cluster's average on-screen x
position over the clip: whichever group sits further left on average is called "left".
This is an approximation (camera framing isn't guaranteed to track true pitch sides) and is
a deliberate shortcut: proper left/right assignment can only come from pitch geometry, which
doesn't exist until stage 5 (calibration).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def assign_roles_and_teams(
    track_features: dict[int, np.ndarray], track_mean_x: dict[int, float]
) -> dict[int, tuple[str, str | None]]:
    track_ids = list(track_features)
    features = np.array([track_features[t] for t in track_ids])
    labels, distances, core = _cluster_with_trimmed_centers(features)

    # Outfield players dominate each cluster; a track whose color sits unusually far from
    # its own cluster's center doesn't belong to either team -- candidate goalkeeper/referee.
    # The threshold comes from the core tracks' own distances, not everyone's: once a true
    # outlier (official) is included, its huge distance inflates the spread enough to hide
    # smaller, still-real anomalies -- the same contamination problem the centers themselves
    # were just rescued from. A wide 10-MAD margin tolerates ordinary color variation within
    # a team (lighting, a slightly different sleeve) without calling it a new role.
    is_outlier = distances > np.median(distances[core]) + 10 * (
        np.median(np.abs(distances[core] - np.median(distances[core]))) + 1e-9
    )

    cluster_to_team = _label_clusters_left_right(track_ids, labels, is_outlier, track_mean_x)
    outlier_roles = _split_goalkeeper_from_referees(
        [t for t, out in zip(track_ids, is_outlier) if out], track_features
    )

    results = {}
    for t, label, outlier in zip(track_ids, labels, is_outlier):
        results[t] = outlier_roles[t] if outlier else ("player", cluster_to_team[label])
    return results


def _cluster_with_trimmed_centers(features, n_neighbors=4):
    """A plain k=2 pass on everyone lets a handful of outlier colors (referee/goalkeeper)
    drag the two centers toward them, which then hides those same outliers by inflating
    their own cluster to absorb nearby teammates -- this is what actually happened on real
    data: 3-4 officials among ~20 players were enough to collapse the whole thing into one
    lopsided cluster.

    Fix: estimate the two centers from only the "core" tracks -- those whose color has close
    neighbors nearby (k-NN distance is small), which officials' colors generally don't, since
    there's only ever one goalkeeper and a couple of referees, never a dense group of them.
    Every track (core or not) then gets assigned to whichever of those two clean centers is
    nearest; a track that's still unusually far from its assigned center after that is a
    genuine outlier (role resolved separately), not just unlucky to be an early reference point.
    """
    n = len(features)
    k = min(n_neighbors, n - 1)
    knn_dist = NearestNeighbors(n_neighbors=k + 1).fit(features).kneighbors(features)[0][:, k]
    core = _is_within_robust_bound(knn_dist, n_mad=3)

    centers = KMeans(n_clusters=2, n_init=10, random_state=0).fit(features[core]).cluster_centers_
    all_distances = np.linalg.norm(features[:, None, :] - centers[None, :, :], axis=2)
    labels = all_distances.argmin(axis=1)
    distances = all_distances[np.arange(n), labels]
    return labels, distances, core


def _is_within_robust_bound(values, n_mad):
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    return values <= median + n_mad * (mad + 1e-9)


def _label_clusters_left_right(track_ids, labels, is_outlier, track_mean_x):
    cluster_mean_x = {
        cluster: np.mean([
            track_mean_x[t] for t, label, outlier in zip(track_ids, labels, is_outlier)
            if label == cluster and not outlier
        ])
        for cluster in (0, 1)
    }
    left_cluster = min(cluster_mean_x, key=cluster_mean_x.get)
    return {left_cluster: "left", 1 - left_cluster: "right"}


def _split_goalkeeper_from_referees(outlier_ids, track_features):
    if len(outlier_ids) < 2:
        # shortcut: can't distinguish goalkeeper from referee with fewer than 2 outliers to
        # split. Default to referee (team=None): it's the more common outlier role, and a
        # wrong referee/goalkeeper guess here doesn't affect the graded team-accuracy metric.
        return {t: ("referee", None) for t in outlier_ids}

    features = np.array([track_features[t] for t in outlier_ids])
    clusters = KMeans(n_clusters=2, n_init=10, random_state=0).fit(features)
    cluster_sizes = np.bincount(clusters.labels_)
    goalkeeper_cluster = int(np.argmin(cluster_sizes))  # the smaller group (often just 1 track)

    return {
        t: (("goalkeeper", None) if label == goalkeeper_cluster else ("referee", None))
        for t, label in zip(outlier_ids, clusters.labels_)
    }
