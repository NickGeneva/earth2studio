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

"""Offline readers for the normalized, versioned WIS2 conventional store."""

from __future__ import annotations

import asyncio
import os
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as pads
from loguru import logger

from earth2studio.data.utils import _sync_async, prep_data_inputs
from earth2studio.data.utils_ncep import (
    NCEP_CONVENTIONAL_PUBLIC_SCHEMA,
    PREPBUFR_VARIABLES,
    _conv_stream_schema,
    _validate_layout,
    resolve_output_schema,
    to_dataframe,
)
from earth2studio.lexicon.gdas import GDASObsConvLexicon
from earth2studio.utils.time import normalize_time_tolerance
from earth2studio.utils.type import TimeArray, TimeTolerance, VariableArray


class WIS2ObsConvLexicon(GDASObsConvLexicon):
    """Normalized conventional quantities: K, kg/kg, m/s and Pa (identity maps)."""

    VOCAB = {v: GDASObsConvLexicon.VOCAB[v] for v in PREPBUFR_VARIABLES}


class WIS2ObsConv:
    """Read as-of WIS2 conventional observations from local Parquet snapshots.

    Parameters
    ----------
    store : str or os.PathLike
        Parquet file or directory (recursively scanned). Writers must publish
        complete files by atomic rename and retain revisions for replay. Temporary
        files must start with ``.`` or ``_``; only ``*.parquet`` files are read.
    time_tolerance : TimeTolerance, optional
        Closed report-time window around each requested time, default +/-10 min.
        Level times outside that window are retained for complete profiles.
    as_of : datetime, optional
        Include only revisions received by this UTC cutoff. None uses all rows
        visible in the file listing at the start of each call.
    layout : {"long", "wide"}, optional
        NCEP layout, default "long". HealDAv2 requires "wide".
    verbose : bool, optional
        Log the number of returned rows, default True.

    Notes
    -----
    This is the reader boundary of the collector described in
    ``WIS2_CONVENTIONAL_OBSERVATIONS.md``. The store contains already normalized
    sensible temperature, specific humidity, wind components and pressure in SI;
    it must already have type/CAT, heights, QC and six-hour cycle assignments.
    No NCEP processing or BUFR decoding is performed here.

    STORE_SCHEMA extends the shared long schema with four required columns:

    * ``wis2_observation_id``: globally stable ID for one *typed report level*,
      shared by its variables and revisions. Mass/wind and distinct profile levels
      need separate IDs (including distinct cycle copies). The collector
      reconciles native/gateway identities.
    * ``wis2_version``: monotonically increasing uint64 revision per ID, ordered
      by the collector's correction policy, not by delivery order.
    * ``wis2_receipt_time``: naive UTC timestamp[ns] at which the complete revision
      became available. All rows of a revision have the same value.
    * ``wis2_deleted``: bool; a tombstone needs only these four columns populated.

    Every revision is a complete replacement of that level's variables, not a
    patch. Corrections may move the report to another hour or family. Selection
    therefore resolves revisions *before* time, variable and category filtering;
    all retained partitions are scanned, with only the receipt cutoff pushed
    down. Additional ``wis2_*`` provenance remains in the store, not the public
    frame. Conflicting copies of an ID/revision fail rather than silently win.

    The collector must publish a complete revision in one atomic file and must
    not remove files during a read. Empty directories return a typed empty frame;
    nonexistent paths and malformed stores raise. Missing future observations
    are accepted. Only ``attrs['source']`` is set; ``fetch_dataframe`` supplies
    request-time metadata. Coverage and model survival need separate qualification.

    References: https://community.wmo.int/en/wis2
    """

    SOURCE_ID = "earth2studio.data.WIS2ObsConv"
    LEXICON = WIS2ObsConvLexicon
    SCHEMA = NCEP_CONVENTIONAL_PUBLIC_SCHEMA
    STORE_SCHEMA = pa.schema(
        [
            *SCHEMA,
            pa.field("wis2_observation_id", pa.string(), nullable=False),
            pa.field("wis2_version", pa.uint64(), nullable=False),
            pa.field("wis2_receipt_time", pa.timestamp("ns"), nullable=False),
            pa.field("wis2_deleted", pa.bool_(), nullable=False),
        ]
    )
    # Joint family/type selection excludes satellite and unqualified report types.
    REPORT_TYPES = {
        "ADPSFC": (181, 183, 187, 281, 284, 287),
        "ADPUPA": (120, 132, 220, 221, 232),
        "AIRCFT": (130, 131, 134, 135, 230, 231, 234, 235),
        "SFCSHP": (180, 280, 282),
        "PROFLR": (223, 224, 228, 229),
    }

    def __init__(
        self,
        store: str | os.PathLike,
        time_tolerance: TimeTolerance = np.timedelta64(10, "m"),
        as_of: datetime | None = None,
        layout: Literal["long", "wide"] = "long",
        verbose: bool = True,
    ) -> None:
        self.store = Path(store)
        self.time_tolerance = normalize_time_tolerance(time_tolerance)
        lower, upper = self.time_tolerance
        if np.isnat(lower) or np.isnat(upper) or lower > upper:
            raise ValueError("time_tolerance must have finite, ordered bounds")
        self.as_of = self._utc(as_of) if as_of is not None else None
        self._layout = _validate_layout(layout)
        self._verbose = verbose

    def __call__(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Return observations in the union of the requested report-time windows."""
        return _sync_async(self.fetch, time, variable, fields)

    async def fetch(
        self,
        time: datetime | list[datetime] | TimeArray,
        variable: str | list[str] | VariableArray,
        fields: str | list[str] | pa.Schema | None = None,
    ) -> pd.DataFrame:
        """Read a local snapshot off the event loop, with the same contract as call."""
        times, variables = prep_data_inputs(time, variable)
        times = [self._utc(t) for t in times]
        if not variables or len(set(variables)) != len(variables):
            raise ValueError("variable must contain distinct, supported variables")
        for v in variables:
            if v not in self.LEXICON.VOCAB:
                raise KeyError(f"Unsupported WIS2 variable: {v!r}")
        schema = (
            self.SCHEMA
            if self._layout == "long"
            else _conv_stream_schema(variables, type(self).__name__)
        )
        output = resolve_output_schema(schema, fields, class_name=type(self).__name__)
        if len(set(output.names)) != len(output):
            raise ValueError("fields must be unique")
        return await asyncio.to_thread(self._read, times, variables, schema, output)

    @staticmethod
    def _utc(value: datetime) -> pd.Timestamp:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp):
            raise ValueError("Times must not be NaT")
        if timestamp.tzinfo is not None:
            timestamp = timestamp.tz_convert("UTC").tz_localize(None)
        return timestamp

    def _read(
        self,
        times: list[pd.Timestamp],
        variables: list[str],
        schema: pa.Schema,
        output: pa.Schema,
    ) -> pd.DataFrame:
        if not self.store.exists():
            raise FileNotFoundError(self.store)
        files = (
            [self.store]
            if self.store.is_file()
            else sorted(
                p
                for p in self.store.rglob("*.parquet")
                if not any(
                    x.startswith((".", "_")) for x in p.relative_to(self.store).parts
                )
            )
        )
        if not files or not times:
            return to_dataframe(schema.empty_table(), output, self.SOURCE_ID)
        dataset = pads.dataset([str(p) for p in files], format="parquet")
        # Check each fragment: dataset schema inference alone can hide a missing
        # provenance column in a later file, which would compromise as-of replay.
        for fragment in dataset.get_fragments():
            actual = fragment.physical_schema
            for field in self.STORE_SCHEMA:
                if field.name not in actual.names:
                    raise ValueError(
                        f"Missing store column {field.name!r}: {fragment.path}"
                    )
                dtype = actual.field(field.name).type
                if pa.types.is_dictionary(dtype):
                    dtype = dtype.value_type
                if dtype != field.type:
                    raise TypeError(
                        f"Store column {field.name!r}: {dtype}, expected {field.type}"
                    )
        cutoff = (
            (
                pads.field("wis2_receipt_time")
                <= pa.scalar(self.as_of, pa.timestamp("ns"))
            )
            | pads.field("wis2_receipt_time").is_null()
            if self.as_of is not None
            else None
        )
        table = dataset.to_table(columns=self.STORE_SCHEMA.names, filter=cutoff)
        frame = table.to_pandas(types_mapper=pd.ArrowDtype)
        key, version = "wis2_observation_id", "wis2_version"
        control = [key, version, "wis2_receipt_time", "wis2_deleted"]
        if frame[control].isna().any().any() or (frame[key] == "").any():
            raise ValueError("Null or empty WIS2 revision identity/control fields")
        # Revisions are ordered independently of network arrival; late old copies
        # cannot roll back a correction. No value-based physical deduplication.
        frame = frame[frame[version] == frame.groupby(key)[version].transform("max")]
        shared = [
            c
            for c in self.SCHEMA.names
            if c not in ("variable", "observation", "quality")
        ]
        for columns in (control, [key, *shared]):
            if (frame.groupby(key)[columns[1:]].nunique(dropna=False) > 1).any().any():
                raise ValueError("Inconsistent metadata within a WIS2 revision")
        frame = frame.drop_duplicates()
        if frame.duplicated([key, "variable"]).any():
            raise ValueError("Conflicting values within a WIS2 revision")
        frame = frame[~frame.wis2_deleted]
        if frame.report_time.isna().any():
            raise ValueError("Live WIS2 rows require report_time")
        keep = pd.Series(False, index=frame.index)
        lower, upper = map(pd.Timedelta, self.time_tolerance)
        for time in times:
            keep |= frame.report_time.between(time + lower, time + upper)
        family = pd.Series(False, index=frame.index)
        for name, types in self.REPORT_TYPES.items():
            family |= (frame["class"] == name) & frame["type"].isin(types)
        frame = frame[
            keep & family & frame.variable.isin(variables) & frame.observation.notna()
        ]
        frame = frame.sort_values(["report_time", key, "variable"])
        if self._layout == "wide" and not frame.empty:
            base = frame.drop_duplicates(key).set_index(key)[shared]
            for v in variables:
                values = frame[frame.variable == v].set_index(key)
                base[f"observation_{v}"] = values.observation
                base[f"quality_{v}"] = values.quality
            frame = base
        table = (
            pa.Table.from_pandas(
                frame[schema.names], schema=schema, preserve_index=False
            )
            if not frame.empty
            else schema.empty_table()
        )
        if self._verbose:
            logger.info(f"[{self.SOURCE_ID}] read {table.num_rows} observation rows")
        return to_dataframe(table, output, self.SOURCE_ID)


class WIS2ObsSurface(WIS2ObsConv):
    """Land SYNOP/METAR observations from the normalized WIS2 store."""

    SOURCE_ID = "earth2studio.data.WIS2ObsSurface"
    REPORT_TYPES = {"ADPSFC": WIS2ObsConv.REPORT_TYPES["ADPSFC"]}


class WIS2ObsUpperAir(WIS2ObsConv):
    """Radiosonde, PILOT and dropsonde observations from the WIS2 store."""

    SOURCE_ID = "earth2studio.data.WIS2ObsUpperAir"
    REPORT_TYPES = {"ADPUPA": WIS2ObsConv.REPORT_TYPES["ADPUPA"]}


class WIS2ObsAircraft(WIS2ObsConv):
    """Qualified AIREP, AMDAR and TAMDAR observations from the WIS2 store."""

    SOURCE_ID = "earth2studio.data.WIS2ObsAircraft"
    REPORT_TYPES = {"AIRCFT": WIS2ObsConv.REPORT_TYPES["AIRCFT"]}


class WIS2ObsMarine(WIS2ObsConv):
    """Atmospheric ship, buoy and platform observations from the WIS2 store."""

    SOURCE_ID = "earth2studio.data.WIS2ObsMarine"
    REPORT_TYPES = {"SFCSHP": WIS2ObsConv.REPORT_TYPES["SFCSHP"]}


class WIS2ObsProfiler(WIS2ObsConv):
    """Qualified profiler/radar wind observations from the WIS2 store."""

    SOURCE_ID = "earth2studio.data.WIS2ObsProfiler"
    REPORT_TYPES = {"PROFLR": WIS2ObsConv.REPORT_TYPES["PROFLR"]}
