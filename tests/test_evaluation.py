from traffic.evaluation import compare, read_events, write_events


def test_csv_round_trip_and_one_to_one_matching(tmp_path):
    actual = [("west", "right", 1.1), ("west", "right", 1.2), ("west", "left", 5)]
    path = tmp_path / "actual.csv"
    write_events(path, actual)
    assert read_events(path) == actual
    expected = [("west", "right", 1), ("west", "right", 3)]
    result = compare(expected, actual, {("west", "right"), ("west", "left"), ("east", "right")})
    assert result == {
        ("west", "right"): (1, 1, 1),
        ("west", "left"): (0, 0, 1),
        ("east", "right"): (0, 0, 0),
    }
