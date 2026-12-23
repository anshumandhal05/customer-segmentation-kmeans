from src.train import FEATURES, make_demo_data, segment_customers


def test_demo_segmentation():
    frame = make_demo_data(rows=120)
    segmented, profiles, metrics = segment_customers(frame, k=4)
    assert len(segmented) == 120
    assert set(FEATURES).issubset(segmented.columns)
    assert len(profiles) == 4
    assert metrics["selected_k"] == 4
