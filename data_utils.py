#helpers for Part A and Part B

import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).resolve().parent / "business-licences.geojson"
CLEANED_PATH = Path(__file__).resolve().parent / "cleaned_businesses.parquet"
AREA_PATH = Path(__file__).resolve().parent / "area_features.parquet"


def load_raw_business_licences(geojson_path=DATA_PATH):
    #load geojson into a flat table
    with open(geojson_path, "r", encoding="utf-8") as file_handle:
        raw_geojson = json.load(file_handle)
    property_rows = [feature["properties"] for feature in raw_geojson["features"]]
    business_frame = pd.DataFrame(property_rows)
    return business_frame


def extract_latitude_longitude(business_frame):
    #pull latitude and longitude from nested geo_point_2d
    latitude_values = []
    longitude_values = []
    for point_payload in business_frame["geo_point_2d"]:
        if isinstance(point_payload, dict):
            latitude_values.append(point_payload.get("lat"))
            longitude_values.append(point_payload.get("lon"))
        else:
            latitude_values.append(np.nan)
            longitude_values.append(np.nan)
    business_frame = business_frame.copy()
    business_frame["latitude"] = latitude_values
    business_frame["longitude"] = longitude_values
    return business_frame


def consolidate_business_types(business_frame, coverage_target=0.85):
    #keep frequent types and bucket the long tail as Other
    type_counts = business_frame["businesstype"].value_counts(normalize=True)
    cumulative_share = type_counts.cumsum()
    kept_type_names = cumulative_share[cumulative_share <= coverage_target].index.tolist()
    if len(kept_type_names) == 0:
        kept_type_names = [type_counts.index[0]]
    #always keep one more type if still under the coverage target after the cut
    if cumulative_share.loc[kept_type_names[-1]] < coverage_target:
        next_types = [name for name in type_counts.index if name not in kept_type_names]
        if next_types:
            kept_type_names.append(next_types[0])
    consolidated_types = business_frame["businesstype"].where(
        business_frame["businesstype"].isin(kept_type_names),
        other="Other",
    )
    return consolidated_types, kept_type_names


def clean_business_licences(business_frame):
    #apply justified cleaning decisions from A1
    frame = extract_latitude_longitude(business_frame)

    #drop rows without usable map coordinates
    frame = frame.dropna(subset=["latitude", "longitude"]).copy()

    #keep only currently issued licences
    frame = frame[frame["status"] == "Issued"].copy()

    #exclude out-of-town rows from neighborhood analysis
    frame = frame[frame["localarea"].notna()].copy()
    frame = frame[frame["localarea"] != "Out of Town"].copy()

    #fee paid is missing often; impute with median among issued rows that have a fee
    fee_median = frame["feepaid"].median()
    frame["feepaid"] = frame["feepaid"].fillna(fee_median)

    #employee counts of zero appear intentional for rentals and solo operators
    frame["numberofemployees"] = frame["numberofemployees"].fillna(0)

    consolidated_types, kept_type_names = consolidate_business_types(frame)
    frame["business_type_consolidated"] = consolidated_types

    #parse dates for licence lifecycle features
    frame["issued_date"] = pd.to_datetime(frame["issueddate"], errors="coerce", utc=True)
    frame["expired_date"] = pd.to_datetime(frame["expireddate"], errors="coerce", utc=True)
    frame["licence_duration_days"] = (
        frame["expired_date"] - frame["issued_date"]
    ).dt.total_seconds() / 86400.0
    duration_median = frame["licence_duration_days"].median()
    frame["licence_duration_days"] = frame["licence_duration_days"].fillna(duration_median)

    frame["issued_month"] = frame["issued_date"].dt.month.fillna(1).astype(int)
    frame["licence_revision_number"] = pd.to_numeric(
        frame["licencerevisionnumber"],
        errors="coerce",
    ).fillna(0)

    frame = frame.reset_index(drop=True)
    return frame, kept_type_names, fee_median


def build_area_composition(business_frame, minimum_business_count=200):
    #area-level business type percentage matrix for Part B
    area_counts = business_frame["localarea"].value_counts()
    eligible_areas = area_counts[area_counts >= minimum_business_count].index
    filtered_frame = business_frame[business_frame["localarea"].isin(eligible_areas)].copy()

    composition_matrix = (
        pd.crosstab(
            filtered_frame["localarea"],
            filtered_frame["business_type_consolidated"],
            normalize="index",
        )
        * 100.0
    )

    centroid_table = (
        filtered_frame.groupby("localarea")
        .agg(
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
            business_count=("localarea", "size"),
        )
        .reindex(composition_matrix.index)
    )

    area_frame = composition_matrix.copy()
    area_frame["latitude"] = centroid_table["latitude"]
    area_frame["longitude"] = centroid_table["longitude"]
    area_frame["business_count"] = centroid_table["business_count"]
    area_frame = area_frame.reset_index().rename(columns={"localarea": "area_name"})
    return area_frame, composition_matrix


def prepare_and_cache_files():
    #write parquet caches so the app and notebook load faster
    raw_frame = load_raw_business_licences()
    cleaned_frame, kept_type_names, fee_median = clean_business_licences(raw_frame)
    area_frame, composition_matrix = build_area_composition(cleaned_frame)

    cleaned_frame.to_parquet(CLEANED_PATH, index=False)
    area_frame.to_parquet(AREA_PATH, index=False)
    return cleaned_frame, area_frame, kept_type_names, fee_median, composition_matrix


if __name__ == "__main__":
    cleaned_frame, area_frame, kept_type_names, fee_median, composition_matrix = (
        prepare_and_cache_files()
    )
    print(f"cleaned rows: {len(cleaned_frame)}")
    print(f"areas: {len(area_frame)}")
    print(f"kept business types: {len(kept_type_names)}")
    print(f"fee median used for impute: {fee_median}")
