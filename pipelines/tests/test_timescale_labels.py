from temporal_pyramids.labels import timescale_labels


def test_hourly():
    assert timescale_labels([4, 6, 7, 4], 1) == ["1 h", "4 h", "1 day", "1 week", "4 weeks"]
    assert timescale_labels([3, 8, 7, 4, 13], 1) == ["1 h", "3 h", "1 day", "1 week", "4 weeks", "52 weeks"]


def test_other_steps():
    assert timescale_labels([4, 7, 4, 13], 6) == ["6 h", "1 day", "1 week", "4 weeks", "52 weeks"]
    assert timescale_labels([7, 13, 4, 4], 24) == ["1 day", "1 week", "13 weeks", "52 weeks", "208 weeks"]
    assert timescale_labels([5], 24) == ["1 day", "5 days"]
    assert timescale_labels([10], 24) == ["1 day", "10 days"]


def test_year_and_odd_days():
    assert timescale_labels([365], 24) == ["1 day", "1 yr"]
    assert timescale_labels([8, 4], 24) == ["1 day", "8 days", "32 days"]
