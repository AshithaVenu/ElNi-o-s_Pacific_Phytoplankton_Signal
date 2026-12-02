from pathlib import Path
import io
import time

import numpy as np
import pandas as pd
import requests
import xarray as xr


# ============================================================
# 1. SETTINGS
# ============================================================

OUTPUT_DIR = Path(r"D:\Mini-projects\Oceanbiomass")

ERDDAP_BASE = (
    "https://coastwatch.noaa.gov/erddap/griddap/"
    "noaacwNPPVIIRSSQchlaMonthly"
)

ANOM_2015_FILE = OUTPUT_DIR / "anom_2015.nc"
ANOM_2026_FILE = OUTPUT_DIR / "anom_2026.nc"


# Study area
LAT_MIN = -40.0
LAT_MAX = 40.0

# Pacific region:
# 120°E → 180°E → 180°W → 70°W
PACIFIC_LON_MIN = 120.0
PACIFIC_LON_MAX = 290.0

# Split at the dateline because NOAA longitude is -180 to +180
EAST_LON_MIN = 120.0
EAST_LON_MAX = 179.98125

WEST_LON_MIN = -179.98125
WEST_LON_MAX = -70.0


# Years
REFERENCE_YEAR = 2015
CURRENT_YEAR = 2026

# Baseline = 2012–2022, excluding 2015
BASELINE_YEARS = [
    year for year in range(2012, 2023)
    if year != REFERENCE_YEAR
]

# Common months currently available for both years
TARGET_MONTHS = [7, 8]


# Download approximately every 4th original grid cell
# Original resolution ~0.0375°
# New resolution ~0.15°
SPATIAL_STRIDE = 4

REQUEST_TIMEOUT = 180
MAX_RETRIES = 4


# ============================================================
# 2. CREATE OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 3. DOWNLOAD A SUBSET FROM NOAA ERDDAP
# ============================================================

def download_subset(
    time_value,
    lon_min,
    lon_max,
    latitude_stride=SPATIAL_STRIDE,
    longitude_stride=SPATIAL_STRIDE,
):
    """
    Download one monthly NOAA VIIRS chlorophyll-a subset.

    Latitude is requested from +40 to -40 because the NOAA
    coordinate grid is naturally ordered north-to-south.
    """

    query = (
        "chlor_a"
        f"[({time_value})]"
        "[0]"
        f"[({LAT_MAX}):{latitude_stride}:({LAT_MIN})]"
        f"[({lon_min}):{longitude_stride}:({lon_max})]"
    )

    url = f"{ERDDAP_BASE}.nc?{query}"

    print(f"    Downloading: {time_value}")
    print(f"    Longitude: {lon_min} to {lon_max}")

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            response = requests.get(
                url,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()

            print(
                f"    Download successful "
                f"({len(response.content) / 1024**2:.2f} MB)"
            )

            # Read directly from memory
            try:

                ds = xr.open_dataset(
                    io.BytesIO(response.content),
                    engine="scipy"
                )

                ds = ds.load()
                ds.close()

                return ds

            except Exception as memory_error:

                print(
                    "    In-memory reading failed; "
                    "trying temporary file..."
                )

                temp_file = OUTPUT_DIR / "temp_erddap_subset.nc"

                with open(temp_file, "wb") as f:
                    f.write(response.content)

                ds = xr.open_dataset(
                    temp_file,
                    engine="scipy"
                )

                ds = ds.load()
                ds.close()

                try:
                    temp_file.unlink()
                except Exception:
                    pass

                return ds

        except Exception as error:

            last_error = error

            print(
                f"    Attempt {attempt}/{MAX_RETRIES} failed: "
                f"{error}"
            )

            if attempt < MAX_RETRIES:
                wait_time = 2 ** attempt
                print(
                    f"    Retrying in {wait_time} seconds..."
                )
                time.sleep(wait_time)

    raise RuntimeError(
        f"Failed to download {time_value}, "
        f"longitude {lon_min}–{lon_max}"
    ) from last_error


# ============================================================
# 4. GET AVAILABLE NOAA MONTHLY DATES
# ============================================================

def get_available_times():

    print("\nChecking available NOAA monthly observations...")

    url = f"{ERDDAP_BASE}.csv?time"

    response = requests.get(
        url,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    time_df = pd.read_csv(io.StringIO(response.text))

    # First column contains time values.
    raw_times = (
        time_df.iloc[:, 0]
        .astype(str)
        .str.strip()
    )

    # Ignore metadata/unit rows.
    raw_times = raw_times[
        raw_times.str.match(
            r"^\d{4}-\d{2}-\d{2}T"
        )
    ]

    available_times = pd.DatetimeIndex(
        pd.to_datetime(
            raw_times,
            utc=True,
            errors="coerce"
        )
    )

    available_times = available_times[
        ~available_times.isna()
    ]

    print(
        f"Available monthly observations: "
        f"{len(available_times)}"
    )

    if len(available_times) > 0:

        print(
            f"First available date: "
            f"{available_times.min()}"
        )

        print(
            f"Last available date: "
            f"{available_times.max()}"
        )

    return available_times


# ============================================================
# 5. FIND NOAA DATE FOR A GIVEN YEAR AND MONTH
# ============================================================

AVAILABLE_TIMES = get_available_times()


def get_month_date(year, month):

    matches = AVAILABLE_TIMES[
        (AVAILABLE_TIMES.year == year)
        & (AVAILABLE_TIMES.month == month)
    ]

    if len(matches) == 0:

        raise ValueError(
            f"No NOAA observation available for "
            f"{year}-{month:02d}"
        )

    # NOAA monthly product may use dates such as:
    # 2022-08-10 instead of exactly 2022-08-01.
    # Therefore we use the actual available timestamp.
    return matches[0]


# ============================================================
# 6. LOAD ONE MONTH OF THE PACIFIC
# ============================================================

def load_month(time_value):

    print(
        f"\n  Processing monthly observation: "
        f"{time_value}"
    )

    # --------------------------------------------------------
    # East side of the Pacific
    # 120E → 180E
    # --------------------------------------------------------

    east = download_subset(
        time_value,
        EAST_LON_MIN,
        EAST_LON_MAX
    )

    # --------------------------------------------------------
    # West side of the Pacific
    # -180 → -70
    # --------------------------------------------------------

    west = download_subset(
        time_value,
        WEST_LON_MIN,
        WEST_LON_MAX
    )

    # --------------------------------------------------------
    # Convert western longitudes from
    # -180...-70 to 180...290
    # --------------------------------------------------------

    west = west.assign_coords(
        longitude=(
            west.longitude % 360
        )
    )

    # --------------------------------------------------------
    # IMPORTANT FIX:
    #
    # Sort latitude and longitude before spatial selection.
    #
    # NOAA was requested as:
    # +40 → -40
    #
    # Therefore latitude was descending.
    # slice(-40, 40) on a descending coordinate
    # returns an empty array.
    # --------------------------------------------------------

    east = east.sortby("latitude")
    east = east.sortby("longitude")

    west = west.sortby("latitude")
    west = west.sortby("longitude")

    # --------------------------------------------------------
    # Concatenate east and west Pacific sections
    # --------------------------------------------------------

    ds = xr.concat(
        [east, west],
        dim="longitude"
    )

    # Sort after concatenation
    ds = ds.sortby("latitude")
    ds = ds.sortby("longitude")

    # Remove any duplicated longitude values
    longitude_values = ds.longitude.values

    _, unique_indices = np.unique(
        longitude_values,
        return_index=True
    )

    unique_indices = np.sort(unique_indices)

    ds = ds.isel(
        longitude=unique_indices
    )

    # --------------------------------------------------------
    # Spatial selection
    # --------------------------------------------------------

    ds = ds.sel(
        latitude=slice(
            LAT_MIN,
            LAT_MAX
        )
    )

    ds = ds.sel(
        longitude=slice(
            PACIFIC_LON_MIN,
            PACIFIC_LON_MAX
        )
    )

    # --------------------------------------------------------
    # Safety checks
    # --------------------------------------------------------

    if ds.sizes.get("latitude", 0) == 0:

        raise RuntimeError(
            f"Latitude selection returned zero points "
            f"for {time_value}."
        )

    if ds.sizes.get("longitude", 0) == 0:

        raise RuntimeError(
            f"Longitude selection returned zero points "
            f"for {time_value}."
        )

    # --------------------------------------------------------
    # Keep only chlorophyll
    # --------------------------------------------------------

    chlor_a = ds["chlor_a"]

    # Remove unnecessary dimensions
    chlor_a = chlor_a.squeeze()

    # Load into memory before closing dataset
    chlor_a = chlor_a.load()

    ds.close()

    # --------------------------------------------------------
    # Print extracted grid information
    # --------------------------------------------------------

    print(
        "    Extracted latitude: "
        f"{float(chlor_a.latitude.min()):.3f} to "
        f"{float(chlor_a.latitude.max()):.3f}"
    )

    print(
        "    Extracted longitude: "
        f"{float(chlor_a.longitude.min()):.3f} to "
        f"{float(chlor_a.longitude.max()):.3f}"
    )

    print(
        "    Grid size: "
        f"{chlor_a.sizes['latitude']} × "
        f"{chlor_a.sizes['longitude']}"
    )

    return chlor_a


# ============================================================
# 7. LOAD ALL MONTHS FOR ONE YEAR
# ============================================================

def load_year(year):

    print("\n" + "=" * 70)
    print(f"Loading July–August {year}")
    print("=" * 70)

    monthly_data = []

    for month in TARGET_MONTHS:

        date_value = get_month_date(
            year,
            month
        )

        print(
            f"\n  {year}-{month:02d} "
            f"→ NOAA date: {date_value}"
        )

        chlor_a = load_month(
            date_value
        )

        monthly_data.append(
            chlor_a
        )

    # Add monthly dimension
    year_data = xr.concat(
        monthly_data,
        dim="monthly_observation"
    )

    return year_data


# ============================================================
# 8. LOAD BASELINE
# ============================================================

print("\n")
print("=" * 70)
print("BASELINE YEARS")
print("=" * 70)

print(
    "Baseline years:",
    BASELINE_YEARS
)

baseline_monthly = []

for year in BASELINE_YEARS:

    year_data = load_year(year)

    baseline_monthly.append(
        year_data
    )


# Combine all baseline July-August observations
baseline_all = xr.concat(
    baseline_monthly,
    dim="monthly_observation"
)

print("\nBaseline observations loaded:")
print(
    baseline_all.sizes
)


# ============================================================
# 9. LOAD 2015 AND 2026
# ============================================================

print("\n")
print("=" * 70)
print("TARGET YEAR: 2015")
print("=" * 70)

data_2015 = load_year(
    REFERENCE_YEAR
)


print("\n")
print("=" * 70)
print("TARGET YEAR: 2026")
print("=" * 70)

data_2026 = load_year(
    CURRENT_YEAR
)


# ============================================================
# 10. CALCULATE LOG10 CHLOROPHYLL
# ============================================================

print("\n")
print("=" * 70)
print("CALCULATING CHLOROPHYLL ANOMALIES")
print("=" * 70)


def log10_chlorophyll(data):

    # NOAA uses negative/fill values for missing data.
    # Keep only physically valid positive chlorophyll values.
    data = data.where(
        data > 0
    )

    return np.log10(data)


baseline_log = log10_chlorophyll(
    baseline_all
)

data_2015_log = log10_chlorophyll(
    data_2015
)

data_2026_log = log10_chlorophyll(
    data_2026
)


# ============================================================
# 11. BASELINE CLIMATOLOGY
# ============================================================

print(
    "\nCalculating July-August "
    "2012-2022 climatology "
    "(excluding 2015)..."
)

baseline_climatology = (
    baseline_log
    .mean(
        dim="monthly_observation",
        skipna=True
    )
)


# ============================================================
# 12. 2015 SEASONAL MEAN
# ============================================================

mean_2015 = (
    data_2015_log
    .mean(
        dim="monthly_observation",
        skipna=True
    )
)


# ============================================================
# 13. 2026 SEASONAL MEAN
# ============================================================

mean_2026 = (
    data_2026_log
    .mean(
        dim="monthly_observation",
        skipna=True
    )
)


# ============================================================
# 14. CALCULATE ANOMALIES
# ============================================================

anom_2015 = (
    mean_2015
    - baseline_climatology
)

anom_2026 = (
    mean_2026
    - baseline_climatology
)


# ============================================================
# 15. CLEAN / SORT COORDINATES
# ============================================================

anom_2015 = anom_2015.sortby(
    "latitude"
)

anom_2015 = anom_2015.sortby(
    "longitude"
)


anom_2026 = anom_2026.sortby(
    "latitude"
)

anom_2026 = anom_2026.sortby(
    "longitude"
)


# ============================================================
# 16. FINAL GRID VALIDATION
# ============================================================

print("\n")
print("=" * 70)
print("FINAL GRID CHECK")
print("=" * 70)


lat_2015 = anom_2015.latitude.values
lon_2015 = anom_2015.longitude.values

lat_2026 = anom_2026.latitude.values
lon_2026 = anom_2026.longitude.values


print(
    "2015 latitude:",
    float(lat_2015.min()),
    "to",
    float(lat_2015.max())
)

print(
    "2015 longitude:",
    float(lon_2015.min()),
    "to",
    float(lon_2015.max())
)

print(
    "2015 grid:",
    len(lat_2015),
    "×",
    len(lon_2015)
)


print(
    "\n2026 latitude:",
    float(lat_2026.min()),
    "to",
    float(lat_2026.max())
)

print(
    "2026 longitude:",
    float(lon_2026.min()),
    "to",
    float(lon_2026.max())
)

print(
    "2026 grid:",
    len(lat_2026),
    "×",
    len(lon_2026)
)


# ============================================================
# 17. CHECK THAT 2015 AND 2026 HAVE THE SAME GRID
# ============================================================

if not np.array_equal(
    lat_2015,
    lat_2026
):

    raise RuntimeError(
        "2015 and 2026 latitude grids do not match."
    )


if not np.array_equal(
    lon_2015,
    lon_2026
):

    raise RuntimeError(
        "2015 and 2026 longitude grids do not match."
    )


print(
    "\n2015 and 2026 grids match."
)


# ============================================================
# 18. ADD METADATA
# ============================================================

anom_2015.name = (
    "chlorophyll_a_log10_anomaly"
)

anom_2026.name = (
    "chlorophyll_a_log10_anomaly"
)


anom_2015.attrs.update({
    "description": (
        "July-August 2015 log10 chlorophyll-a "
        "anomaly relative to the 2012-2022 "
        "July-August climatology, excluding 2015."
    ),
    "variable": (
        "Satellite-derived chlorophyll-a"
    ),
    "units": (
        "log10(mg m-3) anomaly"
    ),
    "source": (
        "NOAA CoastWatch VIIRS Science Quality "
        "Global 4 km Monthly"
    ),
    "baseline_years": (
        "2012-2022 excluding 2015"
    ),
    "months": (
        "July-August"
    ),
    "spatial_extent": (
        "40S-40N, 120E-70W"
    ),
})


anom_2026.attrs.update({
    "description": (
        "July-August 2026 log10 chlorophyll-a "
        "anomaly relative to the 2012-2022 "
        "July-August climatology, excluding 2015."
    ),
    "variable": (
        "Satellite-derived chlorophyll-a"
    ),
    "units": (
        "log10(mg m-3) anomaly"
    ),
    "source": (
        "NOAA CoastWatch VIIRS Science Quality "
        "Global 4 km Monthly"
    ),
    "baseline_years": (
        "2012-2022 excluding 2015"
    ),
    "months": (
        "July-August"
    ),
    "spatial_extent": (
        "40S-40N, 120E-70W"
    ),
})


# ============================================================
# 19. SAVE NETCDF FILES
# ============================================================

print("\n")
print("=" * 70)
print("SAVING NETCDF FILES")
print("=" * 70)


anom_2015.to_netcdf(
    ANOM_2015_FILE
)

print(
    f"Saved:\n{ANOM_2015_FILE}"
)


anom_2026.to_netcdf(
    ANOM_2026_FILE
)

print(
    f"Saved:\n{ANOM_2026_FILE}"
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("PROCESSING COMPLETE")
print("=" * 70)

print(
    "\n2015 anomaly file:"
)

print(
    ANOM_2015_FILE
)

print(
    "\n2026 anomaly file:"
)

print(
    ANOM_2026_FILE
)

print(
    "\nSpatial extent:"
)

print(
    "Latitude:",
    f"{lat_2015.min():.3f} to {lat_2015.max():.3f}"
)

print(
    "Longitude:",
    f"{lon_2015.min():.3f} to {lon_2015.max():.3f}"
)

print(
    "\nGrid:",
    f"{len(lat_2015)} × {len(lon_2015)}"
)

print(
    "\nBaseline:"
)

print(
    "2012-2022 excluding 2015"
)

print(
    "Months: July-August"
)

print(
    "\nNext step: visualize the saved NetCDF files."
)