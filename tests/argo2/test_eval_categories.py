from pcdet.datasets.argo2.argo2_dataset import known_eval_categories


def test_restricts_to_known_upper_and_present():
    competition = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD', 'DOG', 'MOTORCYCLE']
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD', 'DOG', 'MOTORCYCLE']
    class_names = ['Regular_vehicle', 'Pedestrian', 'Bollard']  # Dog/Motorcycle are unknown
    assert known_eval_categories(competition, gt_present, class_names) == {
        'REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD'}


def test_excludes_known_class_absent_from_gt():
    competition = ['REGULAR_VEHICLE', 'PEDESTRIAN', 'BOLLARD']
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN']  # no Bollard GT in this run
    class_names = ['Regular_vehicle', 'Pedestrian', 'Bollard']
    assert known_eval_categories(competition, gt_present, class_names) == {
        'REGULAR_VEHICLE', 'PEDESTRIAN'}


def test_excludes_category_not_in_competition_set():
    competition = ['REGULAR_VEHICLE']  # only valid competition category
    gt_present = ['REGULAR_VEHICLE', 'PEDESTRIAN']
    class_names = ['Regular_vehicle', 'Pedestrian']
    assert known_eval_categories(competition, gt_present, class_names) == {'REGULAR_VEHICLE'}
