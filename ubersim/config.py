"""Shared constants."""
import numpy as np

UBER_LICENSE = "HV0003"          # TLC license number for Uber in the HVFHV data
BIN_MIN = 15                     # minutes per time bin used for calibration targets
N_BINS = 1440 // BIN_MIN         # 96
N_ZONES = 263                    # TLC taxi zones 1..263 (264/265 are "unknown")
PERIOD_H = 4                     # destination / duration tables are split into 4-hour periods
N_PERIODS = 24 // PERIOD_H       # 6
SURGE_CAP = 5.0                  # simulator never prices above this multiplier
# Per-trip charges that TLC lists in separate columns (base_passenger_fare is "before tolls, tips, taxes, and fees").
# Flat fees (not proportional to the fare) enter the baseline-fare fit as covariates; bcf and sales_tax are
# percentages of the fare, so they scale with surge and are deliberately left out.
FEE_COLS = ("tolls", "congestion_surcharge", "airport_fee", "cbd_congestion_fee")
PCT_FEE_COLS = ("bcf", "sales_tax")
H_WAIT = 31                      # wait histograms: 1-minute bins 0..29 plus one bin for >= 30 minutes

# Day types: Friday and Saturday nights behave very differently from Mon-Thu.
DAYTYPES = ("weekday", "friday", "saturday", "sunday")
DAYTYPE_BY_DOW = np.array([0, 0, 0, 0, 1, 2, 3])   # Monday=0 ... Sunday=6

DATA_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{ym}.parquet"
ZONE_ZIP_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"

# Default months for a first run: four consecutive recent months so that "a normal day"
# is not blurred across seasons. Change freely.
DEFAULT_MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]
