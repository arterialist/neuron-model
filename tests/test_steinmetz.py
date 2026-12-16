"""Synthetic adapter fixtures only. No network or recording access."""
import json
import numpy as np
import pytest

from frontier_lab.event_prediction import steinmetz as st


def test_subject_and_source_refusal(tmp_path):
    for subject in (*st.MICE[2:], "cori", "../../Cori"):
        with pytest.raises(ValueError, match="reserved"):
            st.Session(subject, "2017-01-01", "001")
    for day, number in (("2016/12/14", "001"), ("2016-12-14", "1")):
        with pytest.raises(ValueError, match="invalid"):
            st.Session("Cori", day, number)
    bad = tmp_path / "inventory.json"
    bad.write_text(json.dumps({"doi": st.VERSION, "files": []}))
    with pytest.raises(ValueError, match="inventory"):
        st.inventory(bad)


def test_selection_uses_released_units_and_metadata_only():
    s = st.Session("Cori", "2016-12-14", "001")
    ann = np.tile([1., 0., 2., 3.], 64)
    probe = np.arange(len(ann)) % 3
    depth = np.arange(len(ann))[::-1].astype(float)
    ids, a, b = st.select(s, ann[:, None], probe, depth)
    assert len(set(ids)) == st.N_UNITS and (ann[ids] >= 2).all()
    assert list(zip(a, b, ids)) == sorted(zip(a, b, ids))
    other = st.select(s, ann, probe[::-1], depth[::-1])[0]
    assert set(ids) == set(other)
    with pytest.raises(ValueError, match="insufficient"):
        st.select(s, ann[:125], probe[:125], depth[:125])
    depth[ids[0]] = np.nan
    with pytest.raises(ValueError, match="depth"):
        st.select(s, ann, probe, depth)


def test_origin_comes_from_all_probe_endpoints():
    x = np.array([[0., -2.2], [5_000_000, 1803]])
    y = np.array([[0., 2.4], [6_000_000, 2300]])
    assert st.interval([x, y]) == 3
    assert st.interval([x]) == 0
    x[1, 1] -= .01
    with pytest.raises(ValueError, match="insufficient"):
        st.interval([x, y])


def test_events_half_open_duplicate_and_future_cut():
    ids = np.arange(65)[1:][::-1]
    times = np.array([2.1, 3, 3.0, 3.05, np.nextafter(3.05, 0.), 3.1,
                      3.1, 900., 1803., np.nextafter(1803., 0.)])
    units = np.array([1, 1, 1, 64, 64, 0, 2, 2, 2, 3])
    def make(z, v, block):
        return st.bin_counts(z, v, ids, 65, 3, block)
    counts = make(times, units, 2)
    assert counts[0, 63] == 2 and counts[0, 0] == counts[1, 0] == 1
    assert counts[2, 62] == counts[-1, 61] == 1
    assert counts.sum() == 7 and (counts > 0).sum() == 6
    np.testing.assert_array_equal(make(times[::-1], units[::-1], 8), counts)
    a = times.copy()
    a[7:] = 3.20
    np.testing.assert_array_equal(make(a, units, 3)[:4], counts[:4])
    with pytest.raises(ValueError, match="invalid spike"):
        make(times, units + 1, 9)
    u = units.astype(float)
    u[2] = .5
    with pytest.raises(ValueError, match="integral"):
        make(times, u, 3)
