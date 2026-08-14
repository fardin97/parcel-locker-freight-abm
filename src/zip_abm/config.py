from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    # ---- Study area ----
    zcta: str = "11221"
    tiger_year: int = 2021           # used for ZCTA polygon (TIGER)
    block_year: int = 2020           # blocks are TIGER2020 tabblock20
    state_fips: str = "36"           # NY = 36

    # ---- Repro / sizing ----
    seed: int = 42
    n_agents: int = 2000             # you can bump to 35000 later

    # ---- Paths ----
    project_root: Path = Path(__file__).resolve().parents[2]   # .../zip_freight_abm
    outputs_dir: Path = project_root / "outputs"
    cache_dir: Path = outputs_dir / "cache"
    logs_dir: Path = outputs_dir / "logs"

    # ---- OSM ----
    osm_drive_graphml: Path = None
    osm_walk_graphml: Path = None

    # ---- Routing ----
    route_cache_max: int = 20000

    # speed assumptions (mph) for fallback when no OSM speed data
    default_drive_speed_mph: float = 25.0
    default_walk_speed_mph: float = 3.0
    default_bike_speed_mph: float = 10.0
    default_transit_speed_mph: float = 12.0  # placeholder

    # ---- Commute timing (later modules will use) ----
    start_sec: int = 0
    end_sec: int = 24 * 3600 - 1

    depart_morning: int = 9 * 3600
    return_part_time: int = 14 * 3600
    return_full_time: int = 17 * 3600

    depart_jitter_sd_s: int = 30 * 60
    return_jitter_sd_s: int = 30 * 60

    walk_to_transit_threshold_m: float = 1609.34  # 1 mile

    def __post_init__(self):
        self.outputs_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        if self.osm_drive_graphml is None:
            self.osm_drive_graphml = self.cache_dir / f"osm_drive_zcta_{self.zcta}.graphml"
        if self.osm_walk_graphml is None:
            self.osm_walk_graphml = self.cache_dir / f"osm_walk_zcta_{self.zcta}.graphml"
    # freight config additions (put into your cfg / config.py)

    # --- income bins used by demand.py ---
    INC_25_50 = 1
    INC_50_75 = 2
    INC_75_100 = 3
    
    # --- mode bins (must match your project) ---
    MODE_CAR = 0
    MODE_WFH = 4
    
    # which person modes are "motorized for pickup VMT"
    person_motorized_modes = {0, 5}  # car + (your 'other' bucket if it represents taxi/moto)
    
    # demand / scenario
    pl_preference = 0.055
    attended_share = 0.10
    exclude_few_times_year = False
    
    # category->monthly frequency (tune if needed)
    freq_month_few_times_year = 0.25
    freq_month_once_month = 1.0
    freq_month_few_times_month = 3.0
    freq_month_once_week = 4.0
    freq_month_several_week_or_more = 10.0
    
    # times
    start_sec = 0
    end_sec = 24 * 3600 - 1
    order_create_sec = 60  # 00:01
    
    # DC clustering / dispatch (you can set 7 AM if you want)
    dc_cluster_sec = 7 * 3600
    
    # driver departure time distribution (7:30-8:30, mean 8:00)
    dd_depart_lo_sec = 7 * 3600 + 30 * 60
    dd_depart_hi_sec = 8 * 3600 + 30 * 60
    dd_depart_mean_sec = 8 * 3600
    dd_depart_sd_sec = 15 * 60
    
    # driver work window
    dd_end_sec = 19 * 3600
    
    # system size
    dd_per_dc = 11
    locker_capacity = 999999
    max_attempts = 4

    use_anylogic_dispatch = True
    max_orders_per_dc = 1300
    
    # locations: list of (lon, lat, node_drive)
    dc_points = []      # YOU fill (3 items)
    locker_points = []  # YOU fill (3 items)
    
    # parking
    parking_success_probs = (0.10, 0.20, 0.30)
    parking_attempt_probs = [0.10, 0.20, 0.30]
    parking_k_candidates = 12     # how many nearby candidates to consider
    parking_attempts = 3          # you described 3 attempts
    parking_candidate_max_r_m = 250.0
    parking_candidates = 12   
    
    # delivery behavior
    subcluster_radius_m = 0.25 * 1609.344
    sec_per_package = 30.0
    idle_threshold_s = 15 * 60

    
    dolly_order_cap = 2
    dolly_reload_s = 45
    walk_speed_mps = 1.5 * 0.44704  # 1.5 mph
    
    # lon/lat -> meters approx (NYC-ish)
    lon_scale_m = 84000.0
    lat_scale_m = 111000.0
    
    # service-time triangles (seconds)
    unattended_a = 45.0;   unattended_c = 60.0;   unattended_b = 100
    attended_a = 90.0;    attended_c = 120.0;    attended_b = 240.0
    
    locker_dd_service_a = 20.0; locker_dd_service_c = 40.0; locker_dd_service_b = 120.0
    locker_person_service_a = 10.0; locker_person_service_c = 30.0; locker_person_service_b = 60.0
    
    # attended success: household member probability if hh_size>1 and recipient not available
    hh_member_receive_prob = 0.50
    
    # availability schedule
    avail_full_time_sec = 17 * 3600
    avail_part_time_sec = 14 * 3600
    avail_home_sec = 8 * 3600
    avail_jitter_hours = 1.0  # Normal(0,1) hours
    
    # pickup rules
    walk_pickup_threshold_mi = 0.5
    unemployed_pickup_earliest_sec = 10 * 3600
    
    # emissions
    count_car_idling = True  # optional (your spec includes it)
    car_factors = {
    5:  {"CO2": 1.0797, "NOx": 0.00062,  "PM10": 0.000028},
    20: {"CO2": 0.4387, "NOx": 0.00031,  "PM10": 0.0000055},
    25: {"CO2": 0.4001, "NOx": 0.00032,  "PM10": 0.0000057},
    35: {"CO2": 0.3496, "NOx": 0.00034,  "PM10": 0.000012},
    }
    
    van_factors = {
    5:  {"CO2": 3.9012, "NOx": 0.0175,   "PM10": 0.0008},
    20: {"CO2": 1.5127, "NOx": 0.0054,   "PM10": 0.00023},
    25: {"CO2": 1.4239, "NOx": 0.0051,   "PM10": 0.00022},
    35: {"CO2": 1.1411, "NOx": 0.0039,   "PM10": 0.00017},

    # Idling factors in your table are typically reported as kg/min.
    # We store kg/sec here so the sim can do: emissions += idle_rate * idle_seconds
    "IDL": {
        "CO2": 0.0128 / 60.0,
        "NOx": 0.00178 / 60.0,
        "PM10": 0.00115 / 60.0,
    },
    }

    # dispatch cutoff: no NEW dispatches after 7 PM
    dd_dispatch_cutoff_sec = 19 * 3600
    
    # van capacity
    van_capacity_pkgs = 200
    
    # if a driver comes back early and there are clusters left:
    # time to reload / prep before leaving again (triangular minutes)
    redispatch_prep_a_min = 2.0
    redispatch_prep_c_min = 6.0
    redispatch_prep_b_min = 12.0


    # person pickup rules
    home_walk_to_locker_threshold_m = 0.5 * 1609.344
    notify_delay_s = 5 * 60
    
    # person parking behavior
    person_parking_success_probs = (0.10, 0.20, 0.30)
    person_parking_attempt_s = 60
    
    # locker pickup service (person)
    locker_pickup_a = 10
    locker_pickup_c = 30
    locker_pickup_b = 60
    
    # define which modes are "motorized" for pickup VMT
    motorized_modes = [0, 5]   # example: 0=car, 5=other motorized
    MODE_CAR = 0
    
    # geometry scales & walk speed
    lon_scale_m = 84000.0
    lat_scale_m = 111000.0
    walk_speed_mps = 3.5 * 1609.344 / 3600.0