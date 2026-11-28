import math
from pathlib import Path

import pandas as pd


class WeatherData:
    """
    Loads hourly weather data from an Environment Canada .xlsx export and
    organises it as:

        data[month][day][hour] -> {
            "Temp": float,            # °C
            "Dew Point Temp": float,  # °C
            "Precip. Amount": float,  # mm
            "Wind Dir": float,        # tens of degrees (as in the file)
            "Wind Spd": float,        # km/h
            "Stn Press": float,       # kPa
        }

    Months are stored in chronological order (the file can span several
    years); `self.months[i]` gives the (year, month) of `self.data[i]`.
    Day and hour indices are 0-based (day 1 -> index 0, 00:00 -> index 0).
    Missing hours are filled by linear interpolation between the closest
    available values before and after the gap (see `_fill_gaps`).
    """

    # Output key -> column-name prefix in the spreadsheet. Matching on the
    # prefix avoids problems with the "°" character in the headers.
    FIELDS = {
        "Temp": "Temp (",
        "Dew Point Temp": "Dew Point Temp (",
        "Precip. Amount": "Precip. Amount (",
        "Wind Dir": "Wind Dir (",
        "Wind Spd": "Wind Spd (",
        "Stn Press": "Stn Press (",
    }

    def __init__(self, path="weather_data_52038.xlsx"):
        self.path = Path(path)
        if not self.path.is_absolute():
            self.path = Path(__file__).parent / self.path
        self.months = []  # list of (year, month)
        self.data = []    # [months][days][hours] -> dict
        self.load()

    def _find_column(self, columns, prefix):
        for col in columns:
            if str(col).startswith(prefix):
                return col
        raise KeyError(f"No column starting with '{prefix}' in {self.path.name}")

    @staticmethod
    def _to_float(value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return math.nan
        return value

    @staticmethod
    def _fill_gaps(df, cols):
        """
        Fill missing hours in place. For each gap, take the last available
        value before it and the first available value after it, and give
        every missing hour its own value on the straight line joining them:

            v(h) = v_before + (v_after - v_before) * (h - h_before) / (h_after - h_before)

        The interpolation runs over the whole chronological series (one row
        per hour), so gaps spanning midnight or a month change are handled.
        A gap at the very start or end of the file, with no value on one
        side, takes the nearest available value.
        """
        cols = list(cols)
        for col in cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df[cols] = df[cols].interpolate(method="linear", limit_direction="both")

    def load(self):
        df = pd.read_excel(self.path)
        columns = {key: self._find_column(df.columns, prefix)
                   for key, prefix in self.FIELDS.items()}
        df["Hour"] = df["Time (LST)"].astype(str).str.slice(0, 2).astype(int)
        df = df.sort_values(["Year", "Month", "Day", "Hour"]).reset_index(drop=True)
        self._fill_gaps(df, columns.values())

        self.months = []
        self.data = []
        for (year, month), month_df in df.groupby(["Year", "Month"], sort=True):
            days = []
            for _, day_df in month_df.groupby("Day", sort=True):
                hours = [
                    {key: self._to_float(row[col]) for key, col in columns.items()}
                    for _, row in day_df.iterrows()
                ]
                days.append(hours)
            self.months.append((int(year), int(month)))
            self.data.append(days)
        return self.data

    def get(self, year, month, day, hour):
        """Return the hour dict for a calendar date (day 1-31, hour 0-23)."""
        return self.data[self.months.index((year, month))][day - 1][hour]

    def with_values(self, **fields):
        """
        Copy of this weather data where every hour has the given values,
        the other fields being unchanged, e.g. with_values(Temp=-45.0) for
        an air temperature of -45 °C at every hour. The file is not read
        again and this WeatherData is not modified.
        """
        unknown = set(fields) - set(self.FIELDS)
        if unknown:
            raise KeyError(f"unknown field(s) {sorted(unknown)}, expected "
                           f"some of {list(self.FIELDS)}")
        return self._copy(len(self.months), fields)

    def first_months(self, n):
        """
        Copy of this weather data limited to its first n months, e.g.
        first_months(6) for half a year. The file is not read again and
        this WeatherData is not modified.
        """
        if not 1 <= n <= len(self.months):
            raise ValueError(f"n must be between 1 and {len(self.months)}, "
                             f"got {n}")
        return self._copy(n, {})

    def _copy(self, n_months, fields):
        """Copy of the first n_months months, with `fields` set every hour."""
        copy = WeatherData.__new__(WeatherData)   # without load()
        copy.path = self.path
        copy.months = list(self.months[:n_months])
        copy.data = [[[dict(hour, **fields) for hour in day] for day in days]
                     for days in self.data[:n_months]]
        return copy

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


if __name__ == "__main__":
    wd = WeatherData()
    print(f"{len(wd)} months loaded: {wd.months[0]} -> {wd.months[-1]}")

    temps = [hour["Temp"]
             for month in wd.data
             for day in month
             for hour in day
             if not math.isnan(hour["Temp"])]

    max_temp = max(temps)
    avg_temp = sum(temps) / len(temps)
    print(f"Maximum temperature: {max_temp:.1f} °C")
    print(f"Average temperature: {avg_temp:.2f} °C")

    speeds = [hour["Wind Spd"]
              for month in wd.data
              for day in month
              for hour in day
              if not math.isnan(hour["Wind Spd"])]

    max_speed = max(speeds)
    min_speed = min(speeds)
    avg_speed = sum(speeds) / len(speeds)
    print(f"Maximum wind speed: {max_speed:.1f} km/h")
    print(f"Minimum wind speed: {min_speed:.1f} km/h")
    print(f"Average wind speed: {avg_speed:.2f} km/h")
