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
import pytest

from earth2studio.data.metoffice import (
    MetOfficeLandObsConv,
    MetOfficeMarineObsConv,
    MetOfficeObsConv,
    _quality,
)
from earth2studio.data.utils_ncep import _conv_stream_schema

TIME = datetime(2026, 11, 27, 5)
VARIABLES = ["u", "v", "q", "t", "pres"]
PREFIX = "202611270615_202611270500_202611270559"


def report(source, **changes):
    row = {
        "timestep": "2026-11-27T05:00:00Z",
        "name": "Station",
        "latitude": 50.0,
        "longitude": -4.0,
    }
    for key, value in {
        "t": 10.0,
        "td": 5.0,
        "rh": 70.0,
        "pres": 1000.0,
        "speed": 10.0,
        "direction": 270.0,
    }.items():
        row[source.COLUMNS[key]] = value
        row[source.COLUMNS[key] + "_qc"] = '{"good": []}'
    row.update(changes)
    return row


class Store:
    def __init__(self, files):
        self.files = files
        self.reads = []
        self.listings = []
        self.active = self.peak = 0

    async def list_with_delimiter_async(self):
        return {"common_prefixes": sorted({k.split("/")[0] for k in self.files})}

    async def list_async(self, prefix, chunk_size=50):
        self.listings.append(prefix)
        keys = [k for k in self.files if k.startswith(prefix)]
        for i in range(0, len(keys), chunk_size):
            yield [{"path": k} for k in keys[i : i + chunk_size]]

    async def get_async(self, key):
        self.reads.append(key)
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        payload = pd.DataFrame(self.files[key]).to_csv(sep="|", index=False).encode()

        class Response:
            async def buffer_async(self):
                return payload

        return Response()


@pytest.mark.parametrize(
    "cls,scale,code",
    [(MetOfficeLandObsConv, 1852 / 3600, 181), (MetOfficeMarineObsConv, 1.0, 180)],
)
@pytest.mark.parametrize("layout", ["long", "wide"])
def test_fetch_units_schema(cls, scale, code, layout):
    source = cls(layout=layout)
    source._store = Store({PREFIX + "/station.csv": [report(source)]})
    frame = source(TIME, VARIABLES)
    assert frame.attrs == {"source": source.SOURCE_ID}
    assert frame.station_elev.isna().all() and frame.elev.isna().all()
    assert set(frame.type) == {code, code + 100}
    assert frame.lon.eq(356).all()
    assert frame.cycle_time.eq(pd.Timestamp("2026-11-27T06:00")).all()
    assert frame.pres.eq(100000).all()
    if layout == "long":
        assert len(frame) == 5
        assert frame.columns.tolist() == source.SCHEMA.names
        values = frame.set_index("variable").observation
        assert frame.quality.eq(1).all()
    else:
        assert len(frame) == 2
        assert frame.columns.tolist() == _conv_stream_schema(VARIABLES, "test").names
        values = {v: frame["observation_" + v].dropna().iloc[0] for v in VARIABLES}
    assert values["t"] == pytest.approx(283.15)
    assert values["u"] == pytest.approx(10 * scale)
    assert values["v"] == pytest.approx(0, abs=1e-6)
    assert values["q"] == pytest.approx(0.00544, rel=0.002)
    assert values["pres"] == 100000


def test_metoffice_windows_and_late_batch_replacement():
    source = MetOfficeLandObsConv(time_tolerance=timedelta(0))
    first = report(source)
    newer = report(source, **{source.COLUMNS["t"]: 12, source.COLUMNS["speed"]: np.nan})
    later = report(source, timestep="2026-11-27T05:59:00Z")
    store = Store(
        {
            PREFIX + "/station.csv": [first, later],
            "202611280900_202611270500_202611270559/station.csv": [newer],
            "202611270715_202611270600_202611270659/station.csv": [first],
            "README/readme.txt": [],
        }
    )
    source._store = store
    times = [TIME, datetime(2026, 11, 27, 5, 59)]
    frame = source(times + [TIME], ["t", "u"])
    assert len(frame) == 3
    first_frame = frame[frame.time == pd.Timestamp(TIME)]
    assert first_frame.variable.tolist() == ["t"]
    assert first_frame.observation.iloc[0] == pytest.approx(285.15)
    assert len(store.reads) == 2  # Select by observation interval, not processing date.
    assert len(store.listings) == 2


def test_metoffice_download_concurrency():
    source = MetOfficeLandObsConv(time_tolerance=timedelta(0))
    source._store = Store(
        {PREFIX + f"/{i}.csv": [report(source, name=str(i))] for i in range(35)}
    )
    assert len(source(TIME, "t")) == 35
    assert source._store.peak == 16


def test_quality_missing_values_and_no_mslp_substitution():
    source = MetOfficeMarineObsConv(layout="wide")
    c = source.COLUMNS
    rows = [
        report(
            source,
            **{
                c["td"] + "_qc": '{"suspect": ["test"]}',
                c["direction"] + "_qc": '{"erroneous": []}',
            },
        ),
        report(
            source,
            name="MSLP only",
            **{c["pres"]: np.nan, "pressure_marine_msl": 1010, c["t"]: np.nan},
        ),
        report(source, name="calm", **{c["speed"]: 0, c["direction"]: np.nan}),
        report(source, name="RH", **{c["td"]: np.nan, c["rh"] + "_qc": "bad JSON"}),
        report(source, name="bad geometry", latitude=100),
        report(source, name="bad humidity", **{c["td"]: 20, c["direction"]: 400}),
    ]
    source._store = Store({PREFIX + "/station.csv": rows})
    frame = source(TIME, VARIABLES)
    assert "bad geometry" not in set(frame.station)
    mass = frame[frame.type == 180].set_index("station")
    wind = frame[frame.type == 280].set_index("station")
    assert mass.loc["Station", "quality_q"] == 3
    assert wind.loc["Station", "quality_u"] == 13
    assert mass.loc["RH", "quality_q"] == 2
    assert pd.isna(mass.loc["bad humidity", "observation_q"])
    assert "MSLP only" not in mass.index
    assert pd.isna(wind.loc["MSLP only", "pres"])
    assert wind.loc["calm", "observation_u"] == 0
    assert wind.loc["calm", "quality_u"] == 1
    assert "bad humidity" not in wind.index
    assert _quality('["good"]') == 2
    assert _quality('{"unknown": []}') == 2


@pytest.mark.asyncio
async def test_metoffice_fetch_async_projection_and_utc():
    source = MetOfficeLandObsConv(time_tolerance=timedelta(0))
    source._store = Store({PREFIX + "/station.csv": [report(source)]})
    time = TIME.replace(hour=6, tzinfo=timezone(timedelta(hours=1)))
    frame = await asyncio.wait_for(
        source.fetch(time, "t", ["observation", "station"]), timeout=5
    )
    assert frame.columns.tolist() == ["observation", "station"]
    assert len(frame) == 1


def test_metoffice_empty_schema():
    source = MetOfficeLandObsConv(time_tolerance=timedelta(0))
    source._store = Store({PREFIX + "/station.csv": [report(source)]})
    fields = pa.schema(
        [source.SCHEMA.field("time"), source.SCHEMA.field("observation")]
    )
    empty = source(TIME - timedelta(hours=2), "t", fields)
    assert empty.empty
    assert (
        pa.Schema.from_pandas(empty, preserve_index=False).remove_metadata() == fields
    )
    assert source([], "t").empty
    assert source(TIME + timedelta(minutes=1), "t").empty


def test_dewpoint_qc_without_temperature_and_pressure_coordinate():
    source = MetOfficeMarineObsConv(layout="wide")
    columns = source.COLUMNS
    row = report(source, **{columns["t"]: np.nan, columns["pres"]: 450.0})
    del row[columns["t"] + "_qc"]
    source._store = Store({PREFIX + "/station.csv": [row]})
    frame = source(TIME, ["q", "pres"])
    assert len(frame) == 1
    assert frame.quality_q.iloc[0] == 1
    assert frame.observation_q.iloc[0] > 0
    assert frame.pres.iloc[0] == 45000
    assert frame.observation_pres.isna().all()
    assert frame.quality_pres.isna().all()


def test_metoffice_invalid_constructor():
    with pytest.raises(TypeError):
        MetOfficeObsConv()
    for tolerance in (timedelta(minutes=-1), np.timedelta64("NaT")):
        with pytest.raises(ValueError):
            MetOfficeLandObsConv(time_tolerance=tolerance)
    with pytest.raises(ValueError):
        MetOfficeLandObsConv(layout="other")


@pytest.mark.parametrize(
    "variables,error", [([], ValueError), (["t", "t"], ValueError), (["gps"], KeyError)]
)
def test_metoffice_invalid_variable(variables, error):
    source = MetOfficeLandObsConv()
    source._store = Store({})
    with pytest.raises(error):
        source(TIME, variables)


@pytest.mark.parametrize(
    "fields,error",
    [
        (["time", "time"], ValueError),
        (["unknown"], KeyError),
        (pa.schema([("time", pa.float32())]), TypeError),
    ],
)
def test_metoffice_invalid_fields(fields, error):
    source = MetOfficeLandObsConv()
    source._store = Store({})
    with pytest.raises(error):
        source(TIME, "t", fields)


def test_metoffice_invalid_time():
    source = MetOfficeLandObsConv()
    with pytest.raises(ValueError):
        source(np.array(["NaT"], dtype="datetime64[ns]"), "t")


@pytest.mark.parametrize("error", [OSError, TimeoutError])
def test_metoffice_download_error(error):
    class Broken(Store):
        async def get_async(self, key):
            raise error("download failed")

    source = MetOfficeLandObsConv()
    source._store = Broken({PREFIX + "/station.csv": []})
    with pytest.raises(error):
        source(TIME, "t")
    with pytest.raises(error, match="download failed"):
        asyncio.run(asyncio.wait_for(source.fetch(TIME, "t"), timeout=5))


def test_metoffice_store_timeouts():
    store = MetOfficeLandObsConv()._store
    assert store.client_options["timeout"] == "60s"
    assert store.client_options["connect_timeout"] == "10s"
    assert store.retry_config["max_retries"] == 2
    assert store.retry_config["retry_timeout"] == timedelta(seconds=180)
