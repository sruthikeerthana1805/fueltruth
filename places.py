"""
Places: Indian cities, sample areas, and turning a place name into map coordinates.

geocode() asks OpenStreetMap (Nominatim, free) for coordinates. Answers are cached
in data/geocache.json so each place is looked up only once. If there's no internet
or the place isn't found, it falls back to the city centre (slightly shifted so
pins don't sit on top of each other).
"""
import json
import math
import os
import random
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(HERE, "data", "geocache.json")

# City centres (lat, lon)
CITIES = {
    "Hyderabad": (17.3850, 78.4867), "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707), "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090), "Pune": (18.5204, 73.8567),
    "Kolkata": (22.5726, 88.3639), "Ahmedabad": (23.0225, 72.5714),
    "Jaipur": (26.9124, 75.7873), "Lucknow": (26.8467, 80.9462),
    "Visakhapatnam": (17.6868, 83.2185), "Vijayawada": (16.5062, 80.6480),
    "Warangal": (17.9689, 79.5941), "Kochi": (9.9312, 76.2673),
    "Coimbatore": (11.0168, 76.9558),
}

# Common other spellings -> the name used in CITIES
ALIASES = {"bangalore": "Bengaluru", "bengaluru": "Bengaluru", "new delhi": "Delhi", "vizag": "Visakhapatnam",
           "bombay": "Mumbai", "madras": "Chennai", "calcutta": "Kolkata", "cochin": "Kochi",
           "secunderabad": "Hyderabad", "cyberabad": "Hyderabad", "gurgaon": "Gurugram"}


def nice_name(text):
    """Tidy spaces and capitalise words, but keep abbreviations like KPHB / LB / ECIL as typed."""
    return " ".join(w if w.isupper() else w.capitalize() for w in str(text).split())


def clean_city(name):
    name = " ".join(str(name).split())
    return ALIASES.get(name.lower(), nice_name(name))


# Areas used by the SAMPLE data generator (6 cities)
SAMPLE_AREAS = {
    "Hyderabad": {"Kukatpally": (17.4948, 78.3996), "Ameerpet": (17.4375, 78.4482),
                  "Madhapur": (17.4483, 78.3915), "Secunderabad": (17.4399, 78.4983),
                  "LB Nagar": (17.3457, 78.5522), "Uppal": (17.4058, 78.5591),
                  "Miyapur": (17.4968, 78.3614), "Bachupally": (17.5449, 78.3640)},
    "Bengaluru": {"Koramangala": (12.9352, 77.6245), "Whitefield": (12.9698, 77.7500),
                  "Indiranagar": (12.9784, 77.6408), "Jayanagar": (12.9250, 77.5938),
                  "Hebbal": (13.0358, 77.5970)},
    "Chennai": {"T Nagar": (13.0418, 80.2341), "Velachery": (12.9815, 80.2180),
                "Anna Nagar": (13.0850, 80.2101), "Tambaram": (12.9249, 80.1000),
                "Adyar": (13.0012, 80.2565)},
    "Mumbai": {"Andheri": (19.1136, 72.8697), "Dadar": (19.0178, 72.8478),
               "Thane": (19.2183, 72.9781), "Bandra": (19.0596, 72.8295),
               "Powai": (19.1176, 72.9060)},
    "Delhi": {"Connaught Place": (28.6315, 77.2167), "Dwarka": (28.5921, 77.0460),
              "Rohini": (28.7495, 77.0565), "Lajpat Nagar": (28.5677, 77.2433),
              "Karol Bagh": (28.6519, 77.1909)},
    "Pune": {"Kothrud": (18.5074, 73.8077), "Hinjewadi": (18.5913, 73.7389),
             "Viman Nagar": (18.5679, 73.9143), "Hadapsar": (18.5089, 73.9260),
             "Shivajinagar": (18.5308, 73.8475)},
}


def _load_cache():
    try:
        with open(CACHE_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _save_cache(cache):
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(cache, f, indent=1)
    except OSError:
        pass  # read-only disk (e.g. some hosting) - just skip caching


def _nominatim(query):
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1, "countrycodes": "in"})
    req = urllib.request.Request(url, headers={"User-Agent": "FuelTruth student project"})
    with urllib.request.urlopen(req, timeout=6) as r:
        hits = json.load(r)
    return (float(hits[0]["lat"]), float(hits[0]["lon"])) if hits else None


def geocode(bunk_name, area, city):
    """Best-effort (lat, lon) for a petrol bunk, or None. Never raises."""
    cache = _load_cache()
    queries = [f"{bunk_name}, {area}, {city}, India", f"{area}, {city}, India", f"{city}, India"]
    for q in queries:
        key = q.lower()
        if key in cache:
            if cache[key]:
                return tuple(cache[key])
            continue
        try:
            hit = _nominatim(q)
            time.sleep(1)                      # OpenStreetMap asks for max 1 request/second
        except Exception:
            break                              # offline -> use fallback below
        cache[key] = hit
        _save_cache(cache)
        if hit:
            return hit
    if city not in CITIES:
        return None                            # unknown town and offline: no map pin
    lat, lon = CITIES[city]
    return lat + random.uniform(-0.03, 0.03), lon + random.uniform(-0.03, 0.03)


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line distance between two points on Earth (haversine formula)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))