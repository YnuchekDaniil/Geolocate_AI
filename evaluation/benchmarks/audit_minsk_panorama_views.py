"""Audit directional panorama views for the previously reviewed Minsk misses."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import cv2
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from PIL import Image, ImageDraw, ImageOps
from threadpoolctl import threadpool_limits

from evaluation.audit_minsk_targeted_views import extract
from evaluation.benchmark_belarus_district_pairwise import NEW, OUT as PAIRWISE
from evaluation.benchmark_belarus_districts import MANIFEST as DISTRICTS
from evaluation.city_coverage import read_rows, reserved_sequences
from evaluation.collect_belarus_final_holdout import MANIFEST as PRIOR
from evaluation.collect_belarus_sequences import MANIFEST as SEQUENCES, gallery_fields
from evaluation.expand_belarus import download
from evaluation.patch_consensus_belarus import saved
from evaluation.train_belarus import distances
from models.belarus_geometry import geometric_evidence, local_features
from models.panorama_views import perspective
from utils import DATASET, ROOT

OUTPUT = ROOT / "output/belarus_minsk_panoramas"
EXISTING = DATASET / "minsk/panorama"
DOWNLOADED = DATASET / "minsk_targeted_panorama_v1/photos"
FLAT_PHOTOS = DATASET / "minsk_targeted_live_views_v1/photos"
MAX_DISTANCE = 150
MATCH_THRESHOLD = 16.
VIEWS = tuple(product(range(-180, 180, 45), (0., -13.), (74., 98.)))


def save(name, value):
    (OUTPUT / name).write_text(json.dumps(value, indent=2), encoding="utf-8")


def excluded(plan):
    ids, drives = gallery_fields()
    drives.update(reserved_sequences())
    for path in (PRIOR, DISTRICTS, NEW, SEQUENCES):
        heldout = read_rows(path)
        ids.update(row["image_id"] for row in heldout)
        drives.update(row["sequence_id"] for row in heldout)
    ids.update(map(str, plan["image_ids"]))
    drives.update(map(str, plan["sequence_ids"]))
    return ids, drives


def inventory(plan, anchors, radius=MAX_DISTANCE):
    fields = ("image_id", "sequence_id", "city", "latitude", "longitude", "is_pano")
    dtypes = {"image_id": str, "sequence_id": str}
    complete = pd.read_csv(ROOT / "data/coverage/images_minsk_v3_full.csv", usecols=fields, dtype=dtypes)
    downloaded = pd.read_csv(DATASET / "metadata/images.csv", usecols=fields, dtype=dtypes)
    pieces = [downloaded[downloaded["city"] == "Minsk"], complete[complete["is_pano"]]]
    live = OUTPUT / "live_catalog.json"
    if live.is_file():
        fresh = json.loads(live.read_text(encoding="utf-8"))["panoramas"]
        if fresh:
            pieces.append(pd.DataFrame(fresh))
    frame = pd.concat(pieces).dropna(subset=list(fields)).drop_duplicates("image_id")
    ids, drives = excluded(plan)
    frame = frame.loc[frame["is_pano"] & ~frame["image_id"].isin(ids) & ~frame["sequence_id"].isin(drives)]
    geo = frame[["latitude", "longitude"]].to_numpy()
    candidates = []
    for i in anchors:
        where = plan["truth"][i]
        meters = distances(np.broadcast_to(where, geo.shape), geo)
        ranked = np.argsort(meters, kind="stable")
        fills = []
        seen = {}
        for j in ranked[meters[ranked] <= radius]:
            row = frame.iloc[j]
            series = str(row.sequence_id)
            if seen.get(series, 0) >= 2:
                continue
            seen[series] = seen.get(series, 0) + 1
            fills.append(rec(row, meters[j]))
            if len(fills) == 5:
                break
        negative = next((rec(frame.iloc[j], meters[j]) for j in ranked
                         if meters[j] >= 1800 and (EXISTING / f"{frame.iloc[j].image_id}.jpg").is_file()), None)
        closest = [round(float(meters[j]), 1) for j in ranked[:1]]
        candidates.append(dict(anchor=i, query_id=str(plan["image_ids"][i]), query=str(plan["query_paths"][i]),
                               nearby=fills, distant=negative, closest_panorama_m=closest[0] if closest else None))
    return candidates


def refresh(plan, anchors, token):
    import mercantile

    from evaluation.refresh_city_coverage import fetch_tile

    tiles = set()
    for lat, lon in plan["truth"][anchors]:
        dy, dx = 240 / 111195., 240 / (111195. * np.cos(np.radians(lat)))
        tiles.update(mercantile.tiles(lon - dx, lat - dy, lon + dx, lat + dy, zooms=14))
    tiles = sorted(tiles)
    panoramas = {}
    flats = {}
    statuses = []
    centers = plan["truth"][anchors]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for tile, (status, features) in zip(tiles, pool.map(lambda tile: fetch_tile(tile, token), tiles), strict=True):
            statuses.append(dict(tile=[tile.x, tile.y, tile.z], status=status, images=len(features)))
            if not features:
                continue
            locations = np.asarray([feature["geometry"]["coordinates"] for feature in features])[:, ::-1]
            close = np.zeros(len(locations), dtype=bool)
            for center in centers:
                close |= distances(np.broadcast_to(center, locations.shape), locations) <= 95.
            for i, feature in enumerate(features):
                meta = feature["properties"]
                is_pano = str(meta.get("is_pano", False)).lower() in ("true", "1")
                image_id, sequence = str(meta.get("id", "")), meta.get("sequence_id")
                if image_id.isdigit() and sequence and (is_pano or close[i]):
                    lat, lon = locations[i]
                    target = panoramas if is_pano else flats
                    target[image_id] = dict(image_id=image_id, sequence_id=str(sequence), city="Minsk",
                                            latitude=float(lat), longitude=float(lon), is_pano=is_pano,
                                            compass_angle=meta.get("compass_angle"))
    save("live_catalog.json", dict(tiles=statuses, panoramas=list(panoramas.values()), flats=list(flats.values())))
    print(f"Live catalog: {sum(item['status'] != 'error' for item in statuses)}/{len(statuses)} tiles, "
          f"{len(panoramas)} panoramas, {len(flats)} nearby flat views", flush=True)


def flat_audit(plan, anchors, token, score_images):
    source = json.loads((OUTPUT / "live_catalog.json").read_text(encoding="utf-8"))
    ids, drives = excluded(plan)
    old = json.loads((PAIRWISE / "targeted_audit.json").read_text(encoding="utf-8"))["observations"]
    ids.update(r["image_id"] for group in old.values() for r in group)
    metadata = pd.read_csv(DATASET / "metadata/images.csv", usecols=["image_id", "compass_angle"],
                           dtype={"image_id": str}).drop_duplicates("image_id").set_index("image_id")
    flat = [r for r in source["flats"] if r["image_id"] not in ids and r["sequence_id"] not in drives]
    points = np.asarray([(r["latitude"], r["longitude"]) for r in flat]).reshape(-1, 2)
    headings = pd.to_numeric(pd.Series([r["compass_angle"] for r in flat]), errors="coerce").to_numpy()
    result = []
    if score_images:
        FLAT_PHOTOS.mkdir(parents=True, exist_ok=True)
    for i in anchors:
        key = str(plan["image_ids"][i])
        target = plan["truth"][i]
        meters = distances(np.broadcast_to(target, points.shape), points)
        heading = float(metadata.at[key, "compass_angle"]) if key in metadata.index else np.nan
        gap = np.abs((headings - heading + 180) % 360 - 180)
        eligible = np.flatnonzero(meters <= 95.)
        order = np.argsort(meters[eligible] + np.where(np.isfinite(gap[eligible]), 1.25 * gap[eligible], 80.),
                           kind="stable")
        query = extract(ROOT / plan["query_paths"][i]) if score_images and len(eligible) else None
        seen = set()
        observed = []
        for j in eligible[order]:
            row = flat[j]
            if row["sequence_id"] in seen:
                continue
            seen.add(row["sequence_id"])
            case = dict(**row, meters=float(meters[j]), heading_gap=float(gap[j]) if np.isfinite(gap[j]) else None)
            if score_images:
                path = FLAT_PHOTOS / f"{row['image_id']}.jpg"
                if not path.is_file():
                    download(row, token, output=path, thumbnail="thumb_2048_url")
                if not path.is_file():
                    continue
                score = geometric_evidence(query, extract(path), include_weak=False, use_blas=True)[0]
                case.update(path=path.relative_to(ROOT).as_posix(), sift=float(score))
            observed.append(case)
            if len(observed) == 2:
                break
        result.append(dict(query_id=key, query=str(plan["query_paths"][i]), references=observed))
    summary = dict(locations=len(result), locations_with_candidates=sum(bool(row["references"]) for row in result),
                   views=sum(len(row["references"]) for row in result),
                   confirmed=sum(any(r.get("sift", 0.) >= MATCH_THRESHOLD for r in row["references"]) for row in result))
    save("flat_test.json" if score_images else "flat_plan.json", dict(summary=summary, observations=result))
    print(summary, flush=True)


def rec(row, distance):
    id_ = str(row.image_id)
    cached = EXISTING / f"{id_}.jpg"
    return dict(image_id=id_, sequence_id=str(row.sequence_id), city="Minsk",
                latitude=float(row.latitude), longitude=float(row.longitude), meters=float(distance),
                local_path=cached.relative_to(ROOT).as_posix() if cached.is_file() else None)


def get_image(candidate, token):
    if candidate["local_path"]:
        return ROOT / candidate["local_path"]
    path = DOWNLOADED / f"{candidate['image_id']}.jpg"
    if not path.is_file() and token:
        download(candidate, token, output=path, thumbnail="thumb_2048_url")
    return path if path.is_file() else None


def best_view(query, path):
    with Image.open(path) as source:
        pano = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
    if pano.shape[1] < 1024 or not 1.90 <= pano.shape[1] / pano.shape[0] <= 2.10:
        return None
    best = None
    for yaw, pitch, fov in VIEWS:
        crop = perspective(pano, yaw, pitch, fov)
        reference = local_features(Image.fromarray(crop))
        score = geometric_evidence(query, reference, include_weak=False, use_blas=True)
        if best is None or score[0] > best[0]:
            best = float(score[0]), yaw, pitch, fov
    return dict(score=best[0], yaw=best[1], pitch=best[2], fov=best[3],
                source=path.relative_to(ROOT).as_posix(), width=pano.shape[1])


def previews(results, name="review.jpg"):
    rows = [r for r in results if r["best"]]
    if not rows:
        return
    image = Image.new("RGB", (1100, 60 + len(rows) * 230), "white")
    pen = ImageDraw.Draw(image)
    pen.rectangle((0, 0, 1100, 43), fill="#153249")
    pen.text((17, 15), "Minsk | Validation query and the nearest panorama's best directional view", fill="white")
    for i, row in enumerate(rows):
        y = 55 + i * 230
        with Image.open(ROOT / row["query"]) as photo:
            left = ImageOps.contain(ImageOps.exif_transpose(photo).convert("RGB"), (490, 190))
        result = row["best"]
        with Image.open(ROOT / result["source"]) as photo:
            pano = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
        right = ImageOps.contain(Image.fromarray(perspective(pano, result["yaw"], result["pitch"], result["fov"])), (490, 190))
        image.paste(left, (20, y + 23))
        image.paste(right, (555, y + 23))
        pen.text((20, y), f"Query {row['query_id']}", fill="#153249")
        pen.text((555, y), f'{result["meters"]:.0f} m  |  Geometric score {result["score"]:.1f}', fill="#153249")
    image.save(OUTPUT / name, quality=92)


def control():
    plan = saved("val")
    fields = ("image_id", "sequence_id", "city", "latitude", "longitude", "is_pano")
    frame = pd.read_csv(DATASET / "metadata/images.csv", usecols=fields,
                        dtype={"image_id": str, "sequence_id": str})
    frame = frame.loc[(frame["city"] == "Minsk") & frame["is_pano"]].dropna(subset=list(fields))
    frame = frame.loc[[(EXISTING / f"{key}.jpg").is_file() for key in frame["image_id"]]].reset_index(drop=True)
    points = frame[["latitude", "longitude"]].to_numpy()
    options = []
    for i in np.flatnonzero(plan["city"] == "Minsk"):
        meters = distances(np.broadcast_to(plan["truth"][i], points.shape), points)
        usable = np.flatnonzero((meters <= 70) & (frame["sequence_id"].to_numpy() != plan["sequence_ids"][i]))
        if len(usable):
            first = usable[int(meters[usable].argmin())]
            options.append((float(meters[first]), i, first))
    selected, query_series, reference_series = [], set(), set()
    for distance, i, j in sorted(options):
        source = frame.iloc[j]
        query_id = str(plan["sequence_ids"][i])
        if query_id in query_series or source.sequence_id in reference_series:
            continue
        query_series.add(query_id)
        reference_series.add(source.sequence_id)
        selected.append((distance, i, j))
        if len(selected) == 10:
            break
    results = []
    for distance, i, j in selected:
        path = ROOT / plan["query_paths"][i]
        query = extract(path)
        source = frame.iloc[j]
        panorama = EXISTING / f"{source.image_id}.jpg"
        result = best_view(query, panorama)
        if result is None:
            continue
        full = geometric_evidence(query, extract(panorama), include_weak=False, use_blas=True)[0]
        results.append(dict(query_id=str(plan["image_ids"][i]), image_id=str(source.image_id), query=str(plan["query_paths"][i]),
                            flat_projection_score=float(full), best=dict(**result, meters=distance)))
    output = dict(nearby_queries=len(options), tested=len(results),
                  confirmed_projected=sum(row["best"]["score"] >= MATCH_THRESHOLD for row in results),
                  confirmed_unprojected=sum(row["flat_projection_score"] >= MATCH_THRESHOLD for row in results),
                  observations=results)
    save("control.json", output)
    control_matches = [row for row in results if row["best"]["score"] >= MATCH_THRESHOLD]
    if control_matches:
        previews(control_matches, name="control_review.jpg")
    print({k: v for k, v in output.items() if k != "observations"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Build a plan without downloading or scoring")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Check nearby Mapillary tiles for additional panoramas")
    parser.add_argument("--control", action="store_true", help="Compare projection on separate validation views")
    parser.add_argument("--flat", action="store_true", help="Audit previously unused flat views in the live catalog")
    parser.add_argument("--radius", type=int, default=MAX_DISTANCE, help="Maximum panorama distance in metres")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    OUTPUT.mkdir(exist_ok=True)
    if args.control:
        control()
        return
    suffix = "" if args.radius == MAX_DISTANCE else f"_{args.radius}m"
    plan_path = OUTPUT / f"plan{suffix}.json"
    reviewed = json.loads((PAIRWISE / "review_decisions.json").read_text(encoding="utf-8"))
    anchors = reviewed["rejected_anchors"]
    token = dotenv_values(ROOT / ".env").get("MAPILLARY_ACCESS_TOKEN") if args.download or args.refresh else None
    if (args.download or args.refresh) and not token:
        raise RuntimeError("The Mapillary token is unavailable")
    if args.refresh:
        refresh(saved("val"), anchors, token)
    if args.flat:
        flat_audit(saved("val"), anchors, token, score_images=not args.plan)
        return
    if plan_path.is_file() and not args.refresh:
        candidates = json.loads(plan_path.read_text(encoding="utf-8"))
    else:
        candidates = inventory(saved("val"), anchors, args.radius)
        save(plan_path.name, candidates)
    print(f"Nearby panoramas at {sum(bool(r['nearby']) for r in candidates)}/{len(candidates)} locations; "
          f"{sum(not p['local_path'] for r in candidates for p in r['nearby'])} planned downloads", flush=True)
    if args.plan:
        return
    DOWNLOADED.mkdir(parents=True, exist_ok=True)
    reports = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for row in candidates:
            near = row["nearby"]
            query = extract(ROOT / row["query"])
            paths = tuple(pool.map(lambda p: get_image(p, token if args.download else None), near))
            measured = []
            for candidate, path in zip(near, paths, strict=True):
                result = best_view(query, path) if path else None
                if result:
                    measured.append(dict(**result, image_id=candidate["image_id"], meters=candidate["meters"]))
            remote = row["distant"]
            rival = best_view(query, ROOT / remote["local_path"]) if remote and measured else None
            winner = max(measured, key=lambda x: x["score"], default=None)
            verified = bool(winner and winner["score"] >= MATCH_THRESHOLD and
                            (not rival or winner["score"] >= rival["score"] + 4))
            reports.append(dict(query_id=row["query_id"], query=row["query"], best=winner, distant=rival,
                                verified=verified, nearby=measured))
            print(f"{len(reports)}/{len(candidates)}: {len(measured)} usable panoramas, confirmed={verified}", flush=True)
    previews(reports, name=f"review{suffix}.jpg")
    stats = dict(locations=len(reports), locations_with_panoramas=sum(bool(r["nearby"]) for r in reports),
                 usable_panoramas=sum(len(r["nearby"]) for r in reports),
                 unique_panoramas=len({p["image_id"] for r in reports for p in r["nearby"]}),
                 confirmed=sum(r["verified"] for r in reports), negatives_above_threshold=sum(
                     bool(r["distant"] and r["distant"]["score"] >= MATCH_THRESHOLD) for r in reports))
    save(f"test{suffix}.json", dict(summary=stats, maximum_distance_m=args.radius, locations=reports))
    print(stats, flush=True)


if __name__ == "__main__":
    with threadpool_limits(4):
        main()
