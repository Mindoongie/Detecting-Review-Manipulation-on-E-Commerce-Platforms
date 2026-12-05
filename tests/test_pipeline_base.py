import sqlite3

import pandas as pd
import pytest

from drm.io import read_table, write_table
from drm.mock import make_mock
from drm.raw_loaders import load_raw
from drm.schema import FEATURES, REVIEWS, SchemaError, assert_valid, validate
from drm.snapshot import (LeakageError, build_snapshots, check_features_no_future,
                          compute_by_snapshot, iter_snapshots)


@pytest.fixture(scope="module")
def mock():
    return make_mock(n_users=800, n_products=40, n_reviews=3000, n_groups=4, seed=1)


def test_mock_matches_schema(mock):
    for name in ("reviews", "groups", "group_members", "group_products", "group_reviews"):
        from drm.schema import ALL_SCHEMAS
        assert validate(mock[name], ALL_SCHEMAS[name]) == [], name
    r = mock["reviews"]
    assert set(mock["group_reviews"]["review_id"]) <= set(r["review_id"])
    assert 0.05 < r["label"].mean() < 0.25


@pytest.mark.parametrize("freq", ["W", "M"])
def test_snapshots_partition_reviews(mock, freq):
    r = mock["reviews"]
    snaps = build_snapshots(r, freq)
    assert snaps["n_batch"].sum() == len(r)
    assert snaps["n_observed"].iloc[-1] == len(r)
    seen = []
    for s in iter_snapshots(r, freq, snaps):
        assert "label" not in s.observed.columns           # nhãn không lộ cho module đặc trưng
        assert (s.observed["timestamp"] <= s.cutoff).all()  # không thấy tương lai
        if s.prev_cutoff is not None:
            assert (s.batch["timestamp"] > s.prev_cutoff).all()
        seen += list(s.batch["review_id"])
    assert len(seen) == len(set(seen)) == len(r)


def test_compute_by_snapshot_ok(mock):
    r = mock["reviews"]

    def fn(s):  # số review trước đó của user, tính đến cutoff
        cnt = s.observed.groupby("user_id").size()
        return pd.DataFrame({"review_id": s.batch["review_id"].values,
                             "beh_user_count": s.batch["user_id"].map(cnt).values})
    f = compute_by_snapshot(r, fn, freq="M")
    assert len(f) == len(r)
    assert_valid(f, FEATURES)


def test_leak_detected(mock):
    r = mock["reviews"]
    snaps = build_snapshots(r, "M")
    first = snaps.iloc[0]["snapshot_id"]
    future = r.loc[r["timestamp"] > snaps.iloc[0]["cutoff"], "review_id"].head(5)
    bad = pd.DataFrame({"snapshot_id": first, "review_id": future.values, "x": 1})
    with pytest.raises(LeakageError):
        check_features_no_future(bad, r, snaps)
    with_label = pd.DataFrame({"snapshot_id": [first], "review_id": [r["review_id"].iloc[0]], "label": [1]})
    with pytest.raises(LeakageError):
        check_features_no_future(with_label, r, snaps)


def test_io_roundtrip(tmp_path, mock):
    for fmt in ("parquet", "csv"):
        write_table(mock["reviews"], tmp_path, "reviews", fmt)
        back = read_table(tmp_path, "reviews", fmt)
        pd.testing.assert_frame_equal(back.reset_index(drop=True),
                                      mock["reviews"].reset_index(drop=True), check_dtype=False)
        (tmp_path / f"reviews.{fmt}").unlink()


def test_schema_rejects_duplicates(mock):
    r = pd.concat([mock["reviews"].head(3), mock["reviews"].head(1)])
    with pytest.raises(SchemaError):
        assert_valid(r, REVIEWS)


def test_load_sqlite_yelpchi_format(tmp_path):
    con = sqlite3.connect(tmp_path / "yelpResData.db")
    con.execute("CREATE TABLE review (date TEXT, reviewID TEXT, reviewerID TEXT, reviewContent TEXT,"
                " rating INT, usefulCount INT, coolCount INT, funnyCount INT, flagged TEXT, restaurantID TEXT)")
    con.executemany("INSERT INTO review VALUES (?,?,?,?,?,?,?,?,?,?)", [
        ("6/8/2011", "r1", "u1", "Great food", 5, 0, 0, 0, "N", "p1"),
        ("Updated - 7/1/2011", "r2", "u2", "Bad", 1, 0, 0, 0, "Y", "p1"),
        ("8/1/2011", "r3", "u1", "Ok", 3, 0, 0, 0, "YR", "p2"),
        ("9/1/2011", "r4", "u3", "Nice", 4, 0, 0, 0, "NR", "p2"),
    ])
    con.commit(); con.close()
    df = load_raw(tmp_path, "yelpchi")
    assert df.set_index("review_id")["label"].to_dict() == {"r1": 0, "r2": 1, "r3": 1, "r4": 0}
    assert df["timestamp"].min() == pd.Timestamp("2011-06-08")


def test_load_metadata_format(tmp_path):
    (tmp_path / "metadata").write_text(
        "u1\tp1\t5.0\t1\t2012-01-01\nu2\tp1\t1.0\t-1\t2012-01-02\n", encoding="utf-8")
    (tmp_path / "reviewContent").write_text(
        "u1\tp1\t2012-01-01\tlovely\nu2\tp1\t2012-01-02\tterrible\n", encoding="utf-8")
    df = load_raw(tmp_path, "yelpnyc")
    assert list(df["label"]) == [0, 1]
    assert list(df["text"]) == ["lovely", "terrible"]


def test_load_yelpzip_csv_format(tmp_path):
    (tmp_path / "yelpzip.csv").write_text(
        "﻿,user_id,prod_id,rating,label,date,text,tag\n"
        '5,10,0,1.0,-1,2014-11-16,"Bad, not good.",fake\n'
        "7,11,0,5.0,1,2014-11-15,Great!,real\n", encoding="utf-8")
    df = load_raw(tmp_path, "yelpzip")
    assert list(df["review_id"]) == ["yelpzip_0000007", "yelpzip_0000005"]   # sắp theo ngày
    assert list(df["label"]) == [0, 1]                                       # -1 = bị lọc
    assert list(df["product_id"]) == ["0", "0"]
    assert df.loc[1, "text"] == "Bad, not good."                              # giữ text gốc


def test_load_yelpzip_csv_rejects_tag_mismatch(tmp_path):
    (tmp_path / "yelpzip.csv").write_text(
        ",user_id,prod_id,rating,label,date,text,tag\n0,10,0,1.0,1,2014-11-16,x,fake\n",
        encoding="utf-8")
    with pytest.raises(ValueError, match="tag"):
        load_raw(tmp_path, "yelpzip")


def test_load_yelpzip_sub_lowercase_unnamed_col(tmp_path):
    (tmp_path / "yelpzip_sub.csv").write_text(
        "unnamed: 0,user_id,prod_id,rating,label,date,text,tag\n"
        '754,5797,9,1.0,-1,2015-01-06,"Not good",fake\n'
        "755,5798,9,5.0,1,2015-01-05,Great!,real\n", encoding="utf-8")
    df = load_raw(tmp_path, "yelpzip")
    assert list(df["review_id"]) == ["yelpzip_0000755", "yelpzip_0000754"]
    assert list(df["label"]) == [0, 1]
    assert list(df["product_id"]) == ["9", "9"]
