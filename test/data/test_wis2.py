# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from earth2studio.data.base import DataFrameSource
from earth2studio.data.utils import fetch_dataframe
from earth2studio.data.utils_ncep import _conv_stream_schema
from earth2studio.data.wis2 import (
    WIS2ObsAircraft,
    WIS2ObsConv,
    WIS2ObsConvLexicon,
    WIS2ObsMarine,
    WIS2ObsProfiler,
    WIS2ObsSurface,
    WIS2ObsUpperAir,
)

TIME = datetime(2026, 11, 25, 18)
VARIABLES = ["u", "v", "q", "t", "pres"]


def row(identity="surface", variable="t", value=290.5, **changes):
    result = dict.fromkeys(WIS2ObsConv.STORE_SCHEMA.names)
    result.update(
        time=TIME,
        report_time=TIME,
        pres=100000.0,
        elev=100.0,
        type=181,
        level_cat=0,
        lat=45.0,
        lon=280.0,
        report_lat=45.0,
        report_lon=280.0,
        station="00123",
        station_elev=100.0,
        pressure_quality=2,
        quality=2,
        observation=value,
        variable=variable,
        cycle_time=TIME,
        wis2_observation_id=identity,
        wis2_version=1,
        wis2_receipt_time=TIME + timedelta(minutes=1),
        wis2_deleted=False,
    )
    result["class"] = "ADPSFC"
    result.update(changes)
    return result


def write_store(path, rows):
    pq.write_table(pa.Table.from_pylist(rows, schema=WIS2ObsConv.STORE_SCHEMA), path)


@pytest.fixture
def store(tmp_path):
    rows = [row(), row(variable="q", value=0.005), row(variable="pres", value=100000)]
    for variable, value in [("u", -3.0), ("v", 4.0)]:
        rows.append(row("wind", variable, value, type=281, level_cat=6))
    write_store(tmp_path / "data.parquet", rows)
    return tmp_path


@pytest.mark.parametrize("layout", ["long", "wide"])
@pytest.mark.parametrize("use_async", [False, True])
def test_wis2_call_mock(store, layout, use_async):
    source = WIS2ObsConv(store, layout=layout)
    assert isinstance(source, DataFrameSource)
    frame = (
        asyncio.run(source.fetch(TIME, VARIABLES[::-1]))
        if use_async
        else source(TIME, VARIABLES[::-1])
    )
    schema = (
        source.SCHEMA if layout == "long" else _conv_stream_schema(VARIABLES, "NNJA")
    )
    assert list(frame.columns) == schema.names
    assert frame.attrs == {"source": source.SOURCE_ID}
    assert pa.Table.from_pandas(frame, preserve_index=False).schema.equals(
        schema, check_metadata=False
    )
    if layout == "long":
        assert len(frame) == 5
        values = frame.set_index("variable").observation
        assert values["t"] == 290.5
        assert values["q"] == pytest.approx(0.005)
        assert values["u"] == -3
        assert values["v"] == 4
        assert values["pres"] == 100000
    else:
        assert len(frame) == 2
        mass = frame[frame.type == 181].iloc[0]
        wind = frame[frame.type == 281].iloc[0]
        assert mass.observation_t == 290.5
        assert pd.isna(mass.observation_u)
        assert wind.observation_u == -3
        assert pd.isna(wind.observation_t)


def test_wis2_fields_and_fetch_dataframe(store):
    source = WIS2ObsConv(store)
    for fields in [
        "station",
        ["observation", "time"],
        pa.schema([source.SCHEMA.field("pres")]),
    ]:
        result = source(TIME, "t", fields=fields)
        expected = (
            [fields]
            if isinstance(fields, str)
            else fields.names if isinstance(fields, pa.Schema) else fields
        )
        assert list(result.columns) == expected
    result = fetch_dataframe(source, np.array([np.datetime64(TIME)]), np.array(["t"]))
    assert "request_time" in result.attrs
    assert "request_time" not in source(TIME, "t").attrs
    result = WIS2ObsConv(store, layout="wide")(
        TIME, ["t", "u"], ["observation_u", "type"]
    )
    assert list(result.columns) == ["observation_u", "type"]
    assert len(result) == 2


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0, []),
        (59, []),
        (60, [281]),
        (179, [281]),
        (180, [283]),
        (300, [283]),
        (419, [283]),
        (420, []),
    ],
)
def test_wis2_as_of_replay(tmp_path, seconds, expected):
    history = []
    for revision, minute in [(1, 1), (3, 3), (2, 5), (4, 7)]:
        history.append(
            row(
                value=280 + revision,
                wis2_version=revision,
                wis2_receipt_time=TIME + timedelta(minutes=minute),
                wis2_deleted=revision == 4,
            )
        )
    # Old data received recently must not leak into an earlier replay.
    history.append(
        row(
            "backlog",
            report_time=TIME - timedelta(days=8),
            wis2_receipt_time=TIME + timedelta(minutes=8),
        )
    )
    write_store(tmp_path / "journal.parquet", history)
    cutoff = TIME + timedelta(seconds=seconds)
    result = WIS2ObsConv(tmp_path, as_of=cutoff, verbose=False)(TIME, "t")
    assert result.observation.tolist() == expected
    assert WIS2ObsConv(tmp_path, as_of=TIME)(TIME - timedelta(days=8), "t").empty
    assert len(WIS2ObsConv(tmp_path)(TIME - timedelta(days=8), "t")) == 1


def test_wis2_replacement_before_filters(tmp_path):
    write_store(tmp_path / "old.parquet", [row(), row(variable="q", value=0.01)])
    revised = row(
        wis2_version=2,
        wis2_receipt_time=TIME + timedelta(minutes=2),
        report_time=TIME + timedelta(hours=1),
        type=131,
        **{"class": "AIRCFT"},
    )
    write_store(tmp_path / "new.parquet", [revised])
    assert WIS2ObsConv(tmp_path)(TIME, "t").empty
    assert WIS2ObsSurface(tmp_path, time_tolerance=timedelta(hours=2))(TIME, "t").empty
    assert WIS2ObsConv(tmp_path, time_tolerance=timedelta(hours=2))(TIME, "q").empty
    assert len(WIS2ObsAircraft(tmp_path)(TIME + timedelta(hours=1), "t")) == 1
    # Minimal tombstone invalidates the entire level including removed variables.
    deleted = dict.fromkeys(WIS2ObsConv.STORE_SCHEMA.names)
    deleted.update(
        wis2_observation_id="surface",
        wis2_version=3,
        wis2_receipt_time=TIME + timedelta(minutes=3),
        wis2_deleted=True,
    )
    write_store(tmp_path / "deleted.parquet", [deleted])
    assert WIS2ObsConv(tmp_path, time_tolerance=timedelta(hours=2))(TIME, "t").empty


@pytest.mark.parametrize(
    "source,family,code",
    [
        (WIS2ObsSurface, "ADPSFC", 181),
        (WIS2ObsUpperAir, "ADPUPA", 120),
        (WIS2ObsAircraft, "AIRCFT", 131),
        (WIS2ObsMarine, "SFCSHP", 180),
        (WIS2ObsProfiler, "PROFLR", 229),
    ],
)
def test_wis2_categories(tmp_path, source, family, code):
    write_store(
        tmp_path / "all.parquet",
        [
            row("valid", type=code, **{"class": family}),
            row("satellite", type=code, **{"class": "SATWND"}),
            row("wrong-type", type=999, **{"class": family}),
            row("mdcrs", type=133, **{"class": "AIRCAR"}),
        ],
    )
    frame = source(tmp_path)(TIME, "t")
    assert len(frame) == 1
    assert frame.attrs["source"] == source.SOURCE_ID
    assert frame.type.iloc[0] == code


def test_wis2_windows_profiles_and_ids(tmp_path):
    rows = [
        row(
            str(i),
            report_time=TIME + timedelta(minutes=i),
            time=TIME + timedelta(hours=2),
        )
        for i in [-11, -10, 0, 10, 11]
    ]
    rows.append(row("distinct-level", report_time=TIME, pres=100000))
    write_store(tmp_path / "data.parquet", rows)
    source = WIS2ObsConv(tmp_path)
    result = source([TIME, TIME], "t")
    assert (
        len(result) == 4
    )  # closed windows, no repeated requests, same pressure != same ID
    assert (result.time == TIME + timedelta(hours=2)).sum() == 3
    aware = TIME.replace(tzinfo=timezone.utc).astimezone(timezone(timedelta(hours=5)))
    pd.testing.assert_frame_equal(result, source(aware, "t"))
    source = WIS2ObsConv(
        tmp_path, time_tolerance=(np.timedelta64(-10, "m"), np.timedelta64(0, "m"))
    )
    assert len(source(TIME, "t")) == 3


@pytest.mark.parametrize("layout", ["long", "wide"])
def test_wis2_empty_and_atomic_publication(tmp_path, layout):
    source = WIS2ObsConv(tmp_path, layout=layout)
    empty = source(TIME, "t")
    assert empty.empty
    write_store(tmp_path / ".pending.parquet", [row()])
    assert source(TIME, "t").empty
    partition = tmp_path / "hour=18"
    partition.mkdir()
    (tmp_path / ".pending.parquet").rename(partition / "ready.parquet")
    assert len(source(TIME, "t")) == 1
    assert source([], "t").empty
    assert source(TIME + timedelta(days=1), "t").dtypes.equals(empty.dtypes)
    assert len(WIS2ObsConv(partition / "ready.parquet")(TIME, "t")) == 1


def test_wis2_duplicates_and_corruption(tmp_path):
    path = tmp_path / "data.parquet"
    write_store(path, [row(), row()])
    assert len(WIS2ObsConv(tmp_path)(TIME, "t")) == 1
    for changed in [row(value=291), row(variable="q", lat=46)]:
        write_store(path, [row(), changed])
        with pytest.raises(ValueError, match="Conflicting|Inconsistent"):
            WIS2ObsConv(tmp_path)(TIME, "t")
    nullable = pa.schema([f.with_nullable(True) for f in WIS2ObsConv.STORE_SCHEMA])
    pq.write_table(
        pa.Table.from_pylist([row(wis2_receipt_time=None)], schema=nullable), path
    )
    with pytest.raises(ValueError, match="control"):
        WIS2ObsConv(tmp_path, as_of=TIME)(TIME, "t")
    write_store(path, [row(report_time=None)])
    with pytest.raises(ValueError, match="report_time"):
        WIS2ObsConv(tmp_path)(TIME, "t")
    table = pa.Table.from_pylist([row()], schema=WIS2ObsConv.STORE_SCHEMA)
    pq.write_table(table.drop(["wis2_version"]), path)
    with pytest.raises(ValueError, match="wis2_version"):
        WIS2ObsConv(tmp_path)(TIME, "t")
    pq.write_table(table.set_column(0, "time", pa.array(["bad"])), path)
    with pytest.raises(TypeError, match="time"):
        WIS2ObsConv(tmp_path)(TIME, "t")


def test_wis2_dictionary_provenance_and_cutoff(tmp_path):
    table = pa.Table.from_pylist([row()], schema=WIS2ObsConv.STORE_SCHEMA)
    for name in ("class", "station", "variable"):
        table = table.set_column(
            table.schema.get_field_index(name), name, table[name].dictionary_encode()
        )
    table = table.append_column("wis2_metadata_id", pa.array(["urn:wmo:md:example"]))
    pq.write_table(table, tmp_path / "data.parquet")
    cutoff = (TIME + timedelta(minutes=1)).replace(tzinfo=timezone.utc)
    result = WIS2ObsConv(tmp_path, as_of=cutoff, layout="wide")(TIME, "t")
    assert result.station.tolist() == ["00123"]
    assert result.observation_t.tolist() == [290.5]
    assert not any(c.startswith("wis2_") for c in result.columns)


def test_wis2_exceptions(store):
    source = WIS2ObsConv(store)
    for variable in ["gps", "msl", "t:mean:1h"]:
        with pytest.raises(KeyError):
            source(TIME, variable)
    for variables in [[], ["t", "t"]]:
        with pytest.raises(ValueError):
            source(TIME, variables)
    for field, error in [
        ("missing", KeyError),
        (pa.schema([("pres", pa.string())]), TypeError),
        (["time", "time"], ValueError),
    ]:
        with pytest.raises(error):
            source(TIME, "t", field)
    for kwargs in [
        {"layout": "bad"},
        {"time_tolerance": timedelta(minutes=-1)},
        {"time_tolerance": np.timedelta64("NaT")},
        {"as_of": pd.NaT},
    ]:
        with pytest.raises(ValueError):
            WIS2ObsConv(store, **kwargs)
    with pytest.raises(ValueError, match="NaT"):
        source(pd.NaT, "t")
    with pytest.raises(FileNotFoundError):
        WIS2ObsConv(store / "missing")(TIME, "t")
    assert list(WIS2ObsConvLexicon.VOCAB) == VARIABLES
    for variable in VARIABLES:
        _, modifier = WIS2ObsConvLexicon[variable]
        frame = pd.DataFrame({"observation": [1.0]})
        pd.testing.assert_frame_equal(modifier(frame), frame)
