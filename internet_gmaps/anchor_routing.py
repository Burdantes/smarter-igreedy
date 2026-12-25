"""Routing (fiber-path) distance from a list of anchor cities to every city
above a population threshold — not great-circle distance.

route_km is the OPEN atlas floor converted back to path length,
km = floor_ms * KM_PER_MS: the unrestricted shortest mapped-fiber path
(cable/terrestrial length + last-mile legs), no transit policy.  A lower
bound on the real route.  floor_query knobs: direct_km_max =
lastmile_km_max = 300 km.  Cities > lastmile_km_max from all mapped infrastructure get blank
distances (the atlas refuses to invent a route).

Inputs: anchors as "City, Region, Country" lines (region optional);
GeoNames gazetteers in data/raw/geonames/ (gitignored; fetched on first
run).  Targets exclude city sections (PPLX) and historical places (PPLH).

    python anchor_routing.py ~/Downloads/anchor_cities.txt \
        --out ~/Downloads/anchor_routing_distances

Outputs: anchors_geocoded.csv, anchor_city_routing_km.csv (one row per
pair), matrices.npz (n_cities x n_anchors arrays).  City names are not
unique — join on city_geonameid.  Runtime ~2 min for 97 x 11.5K.
"""

import argparse
import csv
import io
import time
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import geo
from fiber_graph import FiberGraph
from floor_query import FloorEstimator

HERE = Path(__file__).resolve().parent
GN_DIR = HERE / "data" / "raw" / "geonames"
GN_BASE = "https://download.geonames.org/export/dump/"
GN_FILES = ("cities15000.txt", "cities500.txt", "countryInfo.txt", "admin1CodesASCII.txt")

# country names in the anchor list that GeoNames spells differently
COUNTRY_ALIAS = {"thenetherlands": "NL", "southkorea": "KR", "unitedstates": "US",
                 "unitedkingdom": "GB", "unitedarabemirates": "AE"}
CITY_ALIAS = {"newyorkcity": "newyork", "stlouis": "saintlouis", "delhi": "newdelhi"}


def norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "".join(c for c in s if c.isalnum())


def ensure_geonames():
    GN_DIR.mkdir(parents=True, exist_ok=True)
    for name in GN_FILES:
        if (GN_DIR / name).exists():
            continue
        zipped = name.startswith("cities")
        url = GN_BASE + (name.replace(".txt", ".zip") if zipped else name)
        print(f"fetching {url}")
        data = urllib.request.urlopen(url, timeout=300).read()
        if zipped:
            data = zipfile.ZipFile(io.BytesIO(data)).read(name)
        (GN_DIR / name).write_bytes(data)


def read_gn(path):
    for line in open(path, encoding="utf8"):
        f = line.rstrip("\n").split("\t")
        yield dict(id=f[0], name=f[1], ascii=f[2], alt=f[3], lat=float(f[4]),
                   lon=float(f[5]), fcode=f[7], cc=f[8], a1=f[10], pop=int(f[14] or 0))


def geocode_anchors(anchor_file):
    cc_of = dict(COUNTRY_ALIAS)
    for line in open(GN_DIR / "countryInfo.txt", encoding="utf8"):
        if not line.startswith("#"):
            f = line.rstrip("\n").split("\t")
            cc_of[norm(f[4])] = f[0]
    admin1 = {}
    for line in open(GN_DIR / "admin1CodesASCII.txt", encoding="utf8"):
        code, name, ascii_, _ = line.rstrip("\n").split("\t")
        admin1[code] = {norm(name), norm(ascii_)}
    gn500 = list(read_gn(GN_DIR / "cities500.txt"))

    anchors = []
    for raw in open(anchor_file, encoding="utf8"):
        raw = raw.strip()
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",")]
        city, country = parts[0], parts[-1]
        region = parts[1] if len(parts) == 3 else ""
        cc = cc_of[norm(country)]
        keys = {CITY_ALIAS.get(norm(city), norm(city)), norm(city)}
        cands = [r for r in gn500 if r["cc"] == cc and (
            norm(r["name"]) in keys or norm(r["ascii"]) in keys
            or keys & {norm(a) for a in r["alt"].split(",")})]
        if not cands:
            raise SystemExit(f"no GeoNames match for anchor: {raw}")

        def score(r):
            a1ok = bool(region) and bool(admin1.get(f"{cc}.{r['a1']}", set())
                                         & {norm(region), norm(region.split()[0])})
            exact = norm(r["name"]) in keys or norm(r["ascii"]) in keys
            return (a1ok, exact, r["pop"])

        best = max(cands, key=score)
        anchors.append(dict(anchor=raw, cc=cc, lat=best["lat"], lon=best["lon"],
                            gn_name=best["name"], gn_pop=best["pop"], gn_id=best["id"],
                            a1_match=score(best)[0]))
    return anchors


def load_graph():
    z = np.load(sorted((HERE / "data").glob("graph_*.npz"))[-1])
    return FiberGraph(z["node_lat"], z["node_lon"], z["edge_src"], z["edge_dst"],
                      z["edge_rtt_ms"], edge_feature=z["edge_feature"],
                      feature_names=tuple(z["feature_names"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("anchors", type=Path, help='"City, Region, Country" per line')
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-pop", type=int, default=50000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    ensure_geonames()

    anchors = geocode_anchors(args.anchors)
    with open(args.out / "anchors_geocoded.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(anchors[0]))
        w.writeheader()
        w.writerows(anchors)
    print(f"{len(anchors)} anchors geocoded; no region match:",
          [a["anchor"] for a in anchors if not a["a1_match"]])

    cities = [r for r in read_gn(GN_DIR / "cities15000.txt")
              if r["pop"] > args.min_pop and r["fcode"] not in ("PPLX", "PPLH")]
    print(f"{len(cities)} target cities > {args.min_pop}")

    alat = np.array([a["lat"] for a in anchors])
    alon = np.array([a["lon"] for a in anchors])
    t0 = time.time()
    est = FloorEstimator(load_graph(), alat, alon)
    route_ms = np.empty((len(cities), len(anchors)))
    for k, c in enumerate(cities):
        route_ms[k] = est.floor_ms(c["lat"], c["lon"])
        if k % 1000 == 0:
            print(f"  {k}/{len(cities)}  {time.time() - t0:.0f}s", flush=True)

    gcd = geo.haversine_km(np.array([c["lat"] for c in cities])[:, None],
                           np.array([c["lon"] for c in cities])[:, None],
                           alat[None], alon[None])
    route_km = route_ms * geo.KM_PER_MS
    np.savez_compressed(args.out / "matrices.npz", route_km=route_km, gcd_km=gcd, anchor=[a["anchor"] for a in anchors],
                        city_geonameid=[c["id"] for c in cities])

    def km(x):
        return f"{x:.1f}" if np.isfinite(x) else ""

    def stretch(x, g):
        return f"{x / g:.3f}" if np.isfinite(x) and g >= 1 else ""

    with open(args.out / "anchor_city_routing_km.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["anchor", "city", "city_geonameid", "city_cc", "city_pop", "city_lat",
                    "city_lon", "gcd_km", "route_km", "stretch"])
        for i, c in enumerate(cities):
            for j, a in enumerate(anchors):
                g, r = gcd[i, j], route_km[i, j]
                w.writerow([a["anchor"], c["name"], c["id"], c["cc"], c["pop"], c["lat"],
                            c["lon"], f"{g:.1f}", km(r), stretch(r, g)])

    fin = np.isfinite(route_km)
    print(f"done {time.time() - t0:.0f}s; unreachable pairs: {(~fin).sum()} "
          f"across {(~fin).any(1).sum()} cities")
    ok = fin & (gcd > 100)
    r = route_km[ok] / gcd[ok]
    print(f"stretch: median {np.median(r):.3f}  p90 {np.percentile(r, 90):.3f}")


if __name__ == "__main__":
    main()
