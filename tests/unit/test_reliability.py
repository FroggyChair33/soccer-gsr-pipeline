from gsr.calibration.reliability import per_id_pixel_errors, select_reliable_ids


def test_per_id_pixel_errors_computes_euclidean_distance_for_shared_ids():
    predicted = {1: (0.0, 0.0), 2: (10.0, 0.0)}
    gt = {1: (3.0, 4.0), 2: (10.0, 0.0)}

    errors = per_id_pixel_errors(predicted, gt)

    assert errors == {1: 5.0, 2: 0.0}


def test_per_id_pixel_errors_ignores_ids_only_in_one_dict():
    predicted = {1: (0.0, 0.0), 3: (1.0, 1.0)}
    gt = {1: (0.0, 0.0), 2: (5.0, 5.0)}

    errors = per_id_pixel_errors(predicted, gt)

    assert errors == {1: 0.0}


def test_select_reliable_ids_keeps_ids_under_threshold_median():
    id_errors = {1: [10.0, 20.0, 30.0], 2: [200.0, 300.0, 400.0]}

    reliable = select_reliable_ids(id_errors, max_median_error=150.0)

    assert reliable == {1}


def test_select_reliable_ids_drops_ids_with_too_few_samples():
    id_errors = {1: [10.0], 2: [10.0, 20.0, 30.0, 40.0, 50.0]}

    reliable = select_reliable_ids(id_errors, max_median_error=150.0, min_samples=5)

    assert reliable == {2}
