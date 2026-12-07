from collections import defaultdict, deque
import numpy as np
import pandas as pd
import geopandas as gpd


# ---------------------------------------------------------
# 1. LOAD & PRE-GROUP INPUT DATA
# ---------------------------------------------------------
def load_and_prep(parquet_path: str):
    df = pd.read_parquet(parquet_path).reset_index(drop=True)
    df["trip_id"] = df.index  # Stable join key for comparing against real TLC data

    # Convert request time to integer minute of the day (0 to 1439)
    df["request_min"] = (
        df["request_datetime"].dt.hour * 60 + df["request_datetime"].dt.minute
    ).astype(int)

    # Real TLC benchmark wait time (in seconds); for comparison with real data only
    df["actual_wait_sec"] = (
        df["pickup_datetime"] - df["request_datetime"]
    ).dt.total_seconds()

    # Pre-group trips by request minute so the main loop is O(1) lookup
    # Note: raw TLC `trip_time` is in seconds
    requests_by_min = defaultdict(list)                                                             #create a default dictionary to store each minute as a key with values being a list of row objects that belong to that minute
    for row in df[                                                                                  #iterate through each row in the dataframe 
        ["trip_id", "request_min", "PULocationID", "DOLocationID", "trip_time", "trip_miles"]
    ].itertuples(index=False):                                                                      #df.itertuples() makes each row an object with its own instance variables for each column entry
        requests_by_min[row.request_min].append(row)                                                #populate the requests_by_min dictionary with corresponding trips (rows) for each minute (key)

    max_zone = int(max(df["PULocationID"].max(), df["DOLocationID"].max()))                         #record and return the number of zones the simulator is working with (decides the NumPy array of the simulator, which is of shape 1440 (each minute) x max_zone + 1)
    return df, requests_by_min, max_zone


# ---------------------------------------------------------------------------------------------------
# 2. ESTIMATE BASELINE FLEET SIZE & INITIAL PLACEMENT; COMPUTE NEAREST NEIGHBOR ZONES FOR EACH ZONE
# ---------------------------------------------------------------------------------------------------
def estimate_peak_concurrent_trips(df: pd.DataFrame) -> int:
    """Counts max simultaneous active Uber trips (request -> dropoff) on this day."""
    starts = df["request_datetime"].values                                                          #trips' start time stamps as a Pandas series
    ends = (df["pickup_datetime"] + pd.to_timedelta(df["trip_time"], unit="s")).values              #trips' end time stamps as a Pandas series; pd.to_timedelta converts the trip_time into seconds that can be added onto the pickup_datetime timestamp to create a new timestamp

    times = np.concatenate([starts, ends])
    deltas = np.concatenate([np.ones(len(starts), dtype=int), -np.ones(len(ends), dtype=int)])
    order = np.argsort(times, kind="mergesort")
    return int(np.cumsum(deltas[order]).max())                                                      #return the starting number of drivers based on the maximum number of concurrently active drivers during the day


def initialize_idle_drivers(df: pd.DataFrame, total_drivers: int, max_zone: int) -> np.ndarray:
    """Distributes initial idle drivers across zones proportionally to early-hour dropoffs."""
    early = df[df["request_min"] < 60]
    counts = early["DOLocationID"].value_counts()
    probs = np.zeros(max_zone + 1, dtype=float)
    probs[counts.index.values] = counts.values / counts.sum()

    rng = np.random.default_rng(seed=42)
    return rng.multinomial(total_drivers, probs)                                                    #return an array of number of drivers in each zone as an initial driver distribution


def build_zone_neighbors(shapefile_path: str, max_radius_miles: float = 3.0, max_neighbors: int = 12):
    """Returns {zone_id: [(neighbor_id, dist_miles), ...]} sorted nearest-first."""
    gdf = gpd.read_file(shapefile_path).to_crs(epsg=2263)
    gdf["centroid"] = gdf.geometry.centroid

    # Map LocationID -> (x, y) in feet
    coords = {
        int(row.LocationID): (row.centroid.x, row.centroid.y)
        for row in gdf.itertuples()
        if int(row.LocationID) not in (264, 265)
    }

    neighbors = {}
    for z1, (x1, y1) in coords.items():
        nearby = []
        for z2, (x2, y2) in coords.items():
            if z1 == z2:
                continue
            dist_miles = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 / 5280.0
            if dist_miles <= max_radius_miles:
                nearby.append((z2, dist_miles))
        nearby.sort(key=lambda pair: pair[1])
        neighbors[z1] = nearby[:max_neighbors]
    return neighbors                                                                               #return a dictionary containing each zone as a key with value being a list of tuples of form (neighbor_zone_id, dist_miles)


# ---------------------------------------------------------
# 3. PLUG-IN FUNCTIONS (EASY TO CALIBRATE LATER)
# ---------------------------------------------------------

def calculate_uniform_fare(
    trip_miles: float,
    trip_time_sec: float,
    base_fee: float,           # Replace with off-peak OLS regression coefficients
    rate_per_mile: float,
    rate_per_min: float,
) -> float:
    return base_fee + (rate_per_mile * trip_miles) + (rate_per_min * (trip_time_sec / 60.0))

def pickup_time_from_miles(
    dist_miles: float,
    same_zone_sec: float,        # Intra-zone travel + curb pickup (tune for Hours 10-12)
    cross_zone_overhead_sec: float,  # Dispatch/curb buffer when crossing zones
    pickup_speed_mph: float,
    street_factor: float = 1.3,
    max_pickup_sec: float = 900.0,
) -> float:
    if dist_miles == 0.0:
        return same_zone_sec
    travel_sec = (dist_miles * street_factor / pickup_speed_mph) * 3600.0
    return min(cross_zone_overhead_sec + travel_sec, max_pickup_sec)


# ---------------------------------------------------------
# 4. CORE 1-MINUTE ZONE SIMULATION LOOP
# ---------------------------------------------------------
def run_simulation(
    df: pd.DataFrame,
    requests_by_min: dict,
    max_zone: int,
    fleet_buffer: float = 1.45,       # Calibration knob #1: N = peak_active * fleet_buffer
    same_zone_sec: float = 95.0,   # Calibration knob #2
    cross_zone_overhead_sec: float = 55.0,   # Calibration knob #3
    max_radius_miles: float = 3.0,
    pickup_speed_mph: float = 8.45
) -> pd.DataFrame:
    
    peak_active = estimate_peak_concurrent_trips(df)
    total_drivers = int(round(peak_active * fleet_buffer))                                          #number of active drivers during the simulation (constant value N)

    idle_drivers = initialize_idle_drivers(df, total_drivers, max_zone)                             #call the initial driver distribution function to get an array of the number of drivers in each zone at the beginning of the simulation
    arriving_drivers = np.zeros((1440, max_zone + 1), dtype=int)
    waiting_queues = defaultdict(deque)                                                             #create deque that stores the FIFO queue of rider requests in each zone
    zone_neighbors = build_zone_neighbors("taxi_zones.shp")

    completed_trips = []                                                                            #create list to store completed trips
    abandoned_count = 0
    max_wait_min = 15

    off_peak = df[(df["request_min"] >= 600) & (df["request_min"] < 840)]
    X = np.column_stack([
    np.ones(len(off_peak)),
    off_peak["trip_miles"].values,
    off_peak["trip_time"].values / 60.0,
    ])
    base_fee, rate_per_mile, rate_per_min = np.linalg.lstsq(X, off_peak["base_passenger_fare"].values, rcond=None)[0]
    print(f"Off-peak OLS: base=${base_fee:.2f}, per_mile=${rate_per_mile:.2f}, per_min=${rate_per_min:.2f}")

    for t in range(1440):
        # Step A: Free drivers whose previous trips ended at minute t
        idle_drivers += arriving_drivers[t]

        # Step B: Enqueue all rider requests arriving at minute t
        for req in requests_by_min.get(t, []):
            waiting_queues[req.PULocationID].append(req)

        # Step C: Match waiting riders to idle drivers inside each zone
        for zone_id, queue in waiting_queues.items():
            # 1. Remove riders who waited longer than max_wait_min (e.g., 15 min)
            while queue and (t - queue[0].request_min) > max_wait_min:
                queue.popleft()
                abandoned_count += 1

            if not queue:
                continue

            # 2. Search own zone first (dist=0.0), then sorted neighbors
            search_zones = [(zone_id, 0.0)] + zone_neighbors.get(zone_id, [])

            for supply_zone, dist_miles in search_zones:
                if not queue:
                    break
                avail = int(idle_drivers[supply_zone])
                if avail <= 0:
                    continue

                pickup_sec = pickup_time_from_miles(dist_miles, same_zone_sec, cross_zone_overhead_sec, pickup_speed_mph)
                num_matches = min(len(queue), avail)
                idle_drivers[supply_zone] -= num_matches

                for _ in range(num_matches):                                                            #for each matched trip
                    req = queue.popleft()
                    queue_wait_sec = (t - req.request_min) * 60.0
                    total_wait_sec = queue_wait_sec + pickup_sec

                    # Schedule driver to reappear as idle in dropoff zone after pickup + trip
                    dropoff_tick = t + int(round((pickup_sec + req.trip_time) / 60.0))
                    if dropoff_tick < 1440:
                        arriving_drivers[dropoff_tick, req.DOLocationID] += 1

                    sim_fare = calculate_uniform_fare(req.trip_miles, req.trip_time, base_fee, rate_per_mile, rate_per_min)

                    completed_trips.append((                                                             #append the matched trip's data as a tuple
                        req.trip_id,
                        req.request_min,
                        req.PULocationID,
                        req.DOLocationID,
                        queue_wait_sec,
                        pickup_sec,
                        total_wait_sec,
                        sim_fare,
                    ))

    unmatched_count = sum(len(q) for q in waiting_queues.values())
    print(f"Number of disappearing drivers: {actual_df["DOLocationID"].isin([264, 265]).sum()}")
    print(f"Fleet size: {total_drivers:,} | Completed: {len(completed_trips):,} | Unmatched at EOD: {unmatched_count:,} | Abandoned ride requests: {abandoned_count}")

    return pd.DataFrame(
        completed_trips,
        columns=[
            "trip_id",
            "request_min",
            "PULocationID",
            "DOLocationID",
            "queue_wait_sec",
            "pickup_wait_sec",
            "sim_wait_sec",
            "sim_fare",
        ],
    )



def compare_for_calibration(actual_df: pd.DataFrame, sim_df: pd.DataFrame, warmup_min: int = 60):
    # Filter out the warm-up hour from both datasets
    act = actual_df[actual_df["request_min"] >= warmup_min].copy()
    sim = sim_df[sim_df["request_min"] >= warmup_min].copy()

    # Join real fare & wait onto completed simulated trips for an apples-to-apples fare comparison
    sim = sim.merge(
        act[["trip_id", "base_passenger_fare", "actual_wait_sec"]],
        on="trip_id",
        how="left",
    )

    act["hour"] = act["request_min"] // 60
    sim["hour"] = sim["request_min"] // 60

    actual_hourly = act.groupby("hour").agg(
        actual_trips=("trip_id", "count"),
        actual_mean_wait=("actual_wait_sec", "mean"),
        actual_p95_wait=("actual_wait_sec", lambda s: s.quantile(0.95)),
        actual_mean_fare=("base_passenger_fare", "mean"),
    )

    sim_hourly = sim.groupby("hour").agg(
        sim_trips=("trip_id", "count"),
        sim_mean_wait=("sim_wait_sec", "mean"),
        sim_mean_queue=("queue_wait_sec", "mean"),
        sim_p95_wait=("sim_wait_sec", lambda s: s.quantile(0.95)),
        sim_mean_fare=("sim_fare", "mean"),
        matched_actual_fare=("base_passenger_fare", "mean"),
    )

    comparison = actual_hourly.join(sim_hourly)
    comparison["wait_error_sec"] = comparison["sim_mean_wait"] - comparison["actual_mean_wait"]
    comparison["fare_diff_usd"] = comparison["matched_actual_fare"] - comparison["sim_mean_fare"]
    comparison["completion_rate"] = comparison["sim_trips"] / comparison["actual_trips"]
    return comparison


# --- Run everything ---
actual_df, requests_by_min, max_zone = load_and_prep("filtered_TLC")
sim_df = run_simulation(actual_df, requests_by_min, max_zone)
#sim_df.to_parquet("sim_baseline_output.parquet", index=False)
midday_local = actual_df[
    (actual_df["request_min"] >= 600)
    & (actual_df["request_min"] < 780)
    & (actual_df["trip_miles"] <= 3.0)
]
empirical_pickup_mph = float(
    (midday_local["trip_miles"] / (midday_local["trip_time"] / 3600.0)).median()
)
print(f"Empirical midday local speed: {empirical_pickup_mph:.2f} mph")

cal_table = compare_for_calibration(actual_df, sim_df)
print(cal_table[["actual_mean_wait", "sim_mean_wait", "sim_mean_queue", "wait_error_sec", "fare_diff_usd", "completion_rate"]])