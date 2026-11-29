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

"""Met Office public S3 surface observations in the GDAS dataframe schema."""

import asyncio
import io
import json
from datetime import datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
from obstore.store import S3Store

from earth2studio.data.utils import _sync_async, obstore_read_range, prep_data_inputs
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    PREPBUFR_VARIABLES,
    _conv_stream_schema,
    _validate_layout,
    assemble_frame,
    resolve_output_schema,
)
from earth2studio.lexicon.gdas import GDASObsConvLexicon
from earth2studio.utils.time import normalize_time_tolerance
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray


class MetOfficeObsConvLexicon(GDASObsConvLexicon):
    """Temperature K, specific humidity kg/kg, wind m/s and station pressure Pa."""

    VOCAB = {v: GDASObsConvLexicon.VOCAB[v] for v in PREPBUFR_VARIABLES}


def _quality(value: object) -> int:
    """Translate provider QC into compatibility marks; absent QC is unchecked."""
    try:
        flags = json.loads(value) if isinstance(value, str) else {}
    except (ValueError, TypeError):
        return 2
    if not isinstance(flags, dict):
        return 2
    for flag, mark in (("erroneous", 13), ("suspect", 3), ("good", 1)):
        if flag in flags:
            return mark
    return 2


class MetOfficeObsConv:
    """Shared reader for the Met Office's public land and marine S3 CSV feeds.

    Use :class:`MetOfficeLandObsConv` or :class:`MetOfficeMarineObsConv`.

    Parameters
    ----------
    time_tolerance : TimeTolerance, optional
        Closed observation-time window, default +/-10 minutes.
    layout : {"long", "wide"}, optional
        NCEP conventional output layout, default "long".

    Notes
    -----
    Anonymous obstore access lists batch directories, selects their encoded
    observation intervals and downloads station CSVs with bounded concurrency.
    Listings are refreshed each call to discover late batches. For repeated
    station-name/timestep pairs, the latest processing batch replaces the entire
    report. There is no historical as-of reconstruction or cross-source dedupe.

    Land observations are minute means; marine reports are hourly. Both feeds
    advertise seven days of retention. CSV temperature/pressure are Celsius/hPa;
    land winds are knots, marine winds m/s. Marine units were also checked against
    eight coincident Met Office WIS2 BUFR buoy reports (2026-11-27 05 UTC).
    Humidity is derived from dewpoint (or RH) and station pressure using Bolton's
    liquid-water saturation formula. MSLP, gusts and sea temperature are excluded.
    Pressure coordinates below 500 hPa are retained but are not emitted as surface
    pressure observations, matching the GDAS convention.

    Provider QC maps good/suspect/erroneous to 1/3/13; absent QC maps to 2.
    Derived quantities inherit the worst input mark. These are compatibility
    marks, not NCEP assimilation QC. Mass/wind types are 181/281 (land) and
    180/280 (marine). Six-hour cycles are synthetic, with membership (c-3h,c+3h].
    Station names identify reports; elevations and sensor heights are unavailable
    and remain null. Model workflows requiring heights must supply metadata.

    Only attrs['source'] is set. Data are Crown copyright, CC BY-SA 4.0:
    https://registry.opendata.aws/met-office-uk-land-observations/
    https://registry.opendata.aws/met-office-uk-marine-observations/
    """

    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA
    LEXICON = MetOfficeObsConvLexicon
    BUCKET = ""
    SOURCE_ID = "earth2studio.data.MetOfficeObsConv"
    COLUMNS: dict[str, str] = {}
    WIND_SCALE = 1.0
    MASS_TYPE = 181
    REPORT_CLASS = "ADPSFC"

    def __init__(
        self,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        layout: Literal["long", "wide"] = "long",
    ) -> None:
        if not self.BUCKET:
            raise TypeError("Use MetOfficeLandObsConv or MetOfficeMarineObsConv")
        self.time_tolerance = tuple(
            map(pd.Timedelta, normalize_time_tolerance(time_tolerance))
        )
        lo, hi = self.time_tolerance
        if pd.isna(lo) or pd.isna(hi) or lo > hi:
            raise ValueError("Time tolerance must have finite, ordered bounds")
        self._layout = _validate_layout(layout)
        self._store = S3Store(
            self.BUCKET,
            region="eu-west-2",
            skip_signature=True,
            client_options={"timeout": "60s", "connect_timeout": "10s"},
            retry_config={"max_retries": 2, "retry_timeout": timedelta(seconds=180)},
        )

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Read overlapping batches and return selected observation-time windows."""
        times, variables = prep_data_inputs(time, variable)
        times = pd.to_datetime(times, utc=True).tz_localize(None)
        if times.isna().any():
            raise ValueError("Times must not be NaT")
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable must contain distinct supported variables")
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(v)
        schema = _conv_stream_schema(variables, type(self).__name__)
        output = resolve_output_schema(
            self.SCHEMA if self._layout == "long" else schema,
            fields,
            class_name=type(self).__name__,
        )
        if len(set(output.names)) != len(output):
            raise ValueError("fields must be unique")
        windows = [
            (t + self.time_tolerance[0], t + self.time_tolerance[1]) for t in times
        ]
        frames = []
        columns = {
            "name",
            "timestep",
            "latitude",
            "longitude",
            *self.COLUMNS.values(),
            *(c + "_qc" for c in self.COLUMNS.values()),
        }
        if windows:
            listing = await self._store.list_with_delimiter_async()
            for prefix in sorted(listing["common_prefixes"]):
                parts = prefix.rstrip("/").split("_")
                if len(parts) != 3 or any(
                    len(p) != 12 or not p.isdigit() for p in parts
                ):
                    continue
                _, start, end = pd.to_datetime(parts, format="%Y%m%d%H%M")
                # Directory endpoints have minute precision, CSV timestamps do not.
                end += pd.Timedelta(minutes=1) - pd.Timedelta(nanoseconds=1)
                if not any(start <= hi and end >= lo for lo, hi in windows):
                    continue
                async for chunk in self._store.list_async(
                    prefix.rstrip("/") + "/", chunk_size=16
                ):
                    keys = [r["path"] for r in chunk if r["path"].endswith(".csv")]
                    payloads = await asyncio.gather(
                        *(obstore_read_range(self._store, k) for k in keys)
                    )
                    for data in payloads:
                        frame = await asyncio.to_thread(
                            pd.read_csv,
                            io.BytesIO(data),
                            sep="|",
                            dtype={"name": "string"},
                            usecols=lambda c: c in columns,
                        )
                        frame["timestep"] = pd.to_datetime(
                            frame["timestep"], utc=True, errors="raise"
                        ).dt.tz_localize(None)
                        mask = np.zeros(len(frame), dtype=bool)
                        for lo, hi in windows:
                            mask |= frame.timestep.between(lo, hi).to_numpy()
                        frames.append(frame.loc[mask])
        pieces = []
        if frames:
            raw = pd.concat(frames, ignore_index=True).drop_duplicates(
                ["name", "timestep"], keep="last"
            )
            table = await asyncio.to_thread(self._normalize, raw, schema)
            pieces.append((None, table))
        return assemble_frame(
            pieces, self._layout, variables, self.SCHEMA, output, self.SOURCE_ID
        )

    def _normalize(self, raw: pd.DataFrame, schema: pa.Schema) -> pa.Table:
        """Convert CSV measurements and QC, retaining separate mass/wind rows."""
        values, marks = {}, {}
        for name, column in self.COLUMNS.items():
            values[name] = pd.to_numeric(
                raw.get(column, pd.Series(np.nan, index=raw.index)), errors="coerce"
            ).replace([np.inf, -np.inf], np.nan)
            marks[name] = raw.get(column + "_qc", pd.Series(None, index=raw.index)).map(
                _quality
            )
        t, td, rh = values["t"], values["td"], values["rh"]
        p = (values["pres"] * 100).where(values["pres"] > 0)
        vapor = 611.2 * np.exp(17.67 * td / (td + 243.5))
        vapor = vapor.where(td.between(-123.15, 76.85) & (t.isna() | (td <= t + 0.5)))
        fallback = td.isna() & t.between(-123.15, 76.85) & rh.between(0, 100)
        vapor = vapor.where(
            ~fallback, rh / 100 * 611.2 * np.exp(17.67 * t / (t + 243.5))
        )
        q = (0.622 * vapor / (p - 0.378 * vapor)).where(p > vapor)
        # Dewpoint humidity needs no temperature when it is absent. If temperature
        # is present, its QC participates in the supersaturation consistency check.
        temperature_qc = marks["t"].where(t.notna(), 0)
        qq = pd.concat([marks["td"], marks["pres"], temperature_qc], axis=1).max(axis=1)
        qq = qq.where(
            ~fallback,
            pd.concat([marks["rh"], marks["pres"], marks["t"]], axis=1).max(axis=1),
        )
        speed, direction = values["speed"] * self.WIND_SCALE, values["direction"]
        speed = speed.where((speed >= 0) & (direction.between(0, 360) | (speed == 0)))
        u = (-speed * np.sin(np.deg2rad(direction))).where(speed != 0, 0)
        v = (-speed * np.cos(np.deg2rad(direction))).where(speed != 0, 0)
        wq = pd.concat([marks["speed"], marks["direction"]], axis=1).max(axis=1)
        wq = wq.where(speed != 0, marks["speed"])
        lat = pd.to_numeric(raw.latitude, errors="coerce")
        lon = pd.to_numeric(raw.longitude, errors="coerce")
        base = pd.DataFrame(
            {
                "time": raw.timestep,
                "report_time": raw.timestep,
                "cycle_time": (raw.timestep - pd.Timedelta(hours=3)).dt.ceil("6h"),
                "lat": lat,
                "lon": lon % 360,
                "report_lat": lat,
                "report_lon": lon % 360,
                "station": raw["name"],
                "pres": p,
                "pressure_quality": marks["pres"].where(p.notna()),
                "class": self.REPORT_CLASS,
                "level_cat": 0,
            }
        )
        good = lat.between(-90, 90) & lon.between(-180, 360) & raw.timestep.notna()
        frames = []
        for code, observations in (
            (
                self.MASS_TYPE,
                {
                    "t": (t + 273.15, marks["t"]),
                    "q": (q, qq),
                    "pres": (p.where(p >= 50000), marks["pres"]),
                },
            ),
            (self.MASS_TYPE + 100, {"u": (u, wq), "v": (v, wq)}),
        ):
            frame = base.copy()
            frame["type"] = code
            present = pd.Series(False, index=raw.index)
            for name, (value, quality) in observations.items():
                if "observation_" + name not in schema.names:
                    continue
                frame["observation_" + name] = value
                frame["quality_" + name] = quality.where(value.notna())
                present |= value.notna()
            frames.append(frame.loc[good & present])
        frame = pd.concat(frames).reindex(columns=schema.names)
        return pa.Table.from_pandas(frame, schema=schema, preserve_index=False)


class MetOfficeLandObsConv(MetOfficeObsConv):
    """Minute land observations from the Met Office's public S3 bucket."""

    SOURCE_ID = "earth2studio.data.MetOfficeLandObsConv"
    BUCKET = "met-office-land-observations-data"
    WIND_SCALE = 1852 / 3600
    COLUMNS = {
        "t": "air_temperature_near_surface_1_minute_mean",
        "td": "dew_point_temperature_1_minute_mean",
        "rh": "relative_humidity_near_surface_1_minute_mean",
        "pres": "air_pressure_near_surface_1_minute_mean",
        "speed": "wind_speed_near_surface_1_minute_mean",
        "direction": "wind_direction_near_surface_1_minute_mean",
    }


class MetOfficeMarineObsConv(MetOfficeObsConv):
    """Hourly marine observations from the Met Office's public S3 bucket."""

    SOURCE_ID = "earth2studio.data.MetOfficeMarineObsConv"
    BUCKET = "met-office-marine-observations-data"
    MASS_TYPE = 180
    REPORT_CLASS = "SFCSHP"
    COLUMNS = {
        "t": "temperature_air_marine",
        "td": "dew_point_humidity_marine_mean",
        "rh": "humidity_relative_marine",
        "pres": "pressure_marine",
        "speed": "wind_speed_marine",
        "direction": "wind_direction_marine",
    }
