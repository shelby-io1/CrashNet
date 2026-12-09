"""Inspect STATS19 files and fit the collision-level feature pipeline."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
SEED = 42
CLASSES = {1: "Fatal", 2: "Serious", 3: "Slight"}
MISSING = ("", "-1", "-1.0", "unknown", "na", "n/a", "null", "nan",
           "data missing or out of range")
TARGETS = ("collision_severity", "accident_severity")
KEYS = ("collision_index", "accident_index", "collision_reference", "accident_reference")
CONTEXT = "Vehicle / Context"
ROAD = "Road & Speed"
WEATHER = "Weather & Lighting"
TIME = "Time & Junction"

# An explicit allowlist prevents new source fields from silently entering the model.
# Codes follow the DfT STATS19 data guide (2011 specification).
FIELDS = {
    "speed_limit": ("Speed limit", ROAD, None),
    "road_type": ("Road type", ROAD, {1: "Roundabout", 2: "One-way street",
        3: "Dual carriageway", 6: "Single carriageway", 7: "Slip road"}),
    "first_road_class": ("Road class", ROAD, {1: "Motorway", 2: "A(M) road",
        3: "A road", 4: "B road", 5: "C road", 6: "Unclassified"}),
    "weather_conditions": ("Weather", WEATHER, dict(enumerate([
        "Fine, no high winds", "Rain, no high winds", "Snow, no high winds",
        "Fine with high winds", "Rain with high winds", "Snow with high winds",
        "Fog or mist", "Other"], 1))),
    "light_conditions": ("Lighting", WEATHER, {1: "Daylight", 4: "Dark, lights lit",
        5: "Dark, lights unlit", 6: "Dark, no lighting"}),
    "road_surface_conditions": ("Road surface", WEATHER, {1: "Dry", 2: "Wet or damp",
        3: "Snow", 4: "Frost or ice", 5: "Flooded", 6: "Oil or diesel", 7: "Mud"}),
    "time": ("Time of day", TIME, None),
    "day_of_week": ("Day of week", TIME, dict(enumerate([
        "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"], 1))),
    "junction_detail": ("Junction layout", TIME, {0: "Away from junction", 1: "Roundabout",
        2: "Mini-roundabout", 3: "T or staggered junction", 5: "Slip road",
        6: "Crossroads", 7: "More than four arms", 8: "Private drive or entrance", 9: "Other"}),
    "junction_control": ("Junction control", TIME, {0: "Not at junction",
        1: "Authorised person", 2: "Traffic signals", 3: "Stop sign",
        4: "Give way or uncontrolled"}),
    "urban_or_rural_area": ("Area type", CONTEXT, {1: "Urban", 2: "Rural"}),
    "vehicle_type": ("Most common vehicle type involved", CONTEXT, {
        1: "Pedal cycle", 2: "Motorcycle 50cc or less", 3: "Motorcycle 125cc or less",
        4: "Motorcycle up to 500cc", 5: "Motorcycle over 500cc", 8: "Taxi",
        9: "Car", 10: "Minibus", 11: "Bus or coach", 16: "Ridden horse",
        17: "Agricultural vehicle", 18: "Tram", 19: "Van or light goods vehicle",
        20: "Goods vehicle 3.5–7.5 tonnes", 21: "Goods vehicle over 7.5 tonnes",
        22: "Mobility scooter", 23: "Electric motorcycle", 90: "Other vehicle",
        97: "Motorcycle, size unknown", 98: "Goods vehicle, weight unknown"}),
    "age_of_vehicle": ("Median vehicle age (years)", CONTEXT, None),
}
ALIASES = {"1st_road_class": "first_road_class", "junction_detail_historic": "junction_detail"}
CYCLES = {"time": (1440, 0), "day_of_week": (7, 1)}
OUTCOME_PATTERN = re.compile(
    r"severity|casual|fatal|injur|killed|police_officer|number_of_vehicles|impact|"
    r"skidd|overturn|damage|carriageway_hazards|leaving_carriageway|hit_object"
)


def write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def normalize_column(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def read_tables(data_dir):
    paths = sorted(set(data_dir.glob("*.csv")) | set((data_dir / "data").glob("*.csv")))
    if not paths:
        raise ValueError(f"No CSV files in {data_dir} or its data folder")
    tables, reports = [], []
    for path in paths:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        source_columns = frame.columns.tolist()
        frame.columns = [normalize_column(name) for name in source_columns]
        counts = {}
        for original, name in zip(source_columns, frame.columns):
            unknown = frame[name].str.strip().str.lower()
            codes = set(MISSING)
            if name in {"weather_conditions", "road_type"}:
                codes.add("9")
            if name == "light_conditions":
                codes.add("7")
            if name == "urban_or_rural_area":
                codes.add("3")
            counts[original] = {code or "(blank)": int(count) for code, count in
                                unknown[unknown.isin(codes)].value_counts().items()}
        report = {"file": path.name, "rows": len(frame), "columns": source_columns,
                  "normalized_columns": frame.columns.tolist(),
                  "missing_or_unknown": counts}
        target = next((name for name in (*TARGETS, "casualty_severity") if name in frame), None)
        if target:
            report["target"] = target
            report["target_counts_by_source_value"] = {
                str(code): int(count) for code, count in frame[target].value_counts().items()
            }
        reports.append(report)
        frame = frame.rename(columns={old: new for old, new in ALIASES.items() if new not in frame})
        tables.append((frame, target))
    return tables, reports


def class_counts(values):
    return {label: int((values == code).sum()) for code, label in CLASSES.items()}


def collision_key(frame):
    return next((key for key in KEYS if key in frame), None)


def usable_key(series):
    keys = series.str.strip()
    scientific = keys.str.fullmatch(r"[+-]?\d+(?:\.\d+)?[eE][+-]?\d+")
    return keys.mask(keys.str.lower().isin(MISSING) | scientific)


def numeric(series):
    return pd.to_numeric(series, errors="coerce").replace(-1, np.nan).replace(
        [np.inf, -np.inf], np.nan
    )


def add_related(frame, related):
    """Aggregate vehicle attributes and audit casualty coverage using validated IDs."""
    if not related:
        return frame, {}
    key = collision_key(frame)
    ids = usable_key(frame[key]) if key else pd.Series(np.nan, index=frame.index)
    if ids.dropna().duplicated().any():
        raise ValueError("Non-unique collision IDs prevent a safe join across tables.")
    audit = {"unusable_collision_ids": int(ids.isna().sum())}
    for kind, parts in related.items():
        linked = []
        for part in parts:
            other_key = collision_key(part)
            if other_key is None:
                raise ValueError(f"{kind} CSV requires a collision or accident ID")
            part = part.assign(_key=usable_key(part[other_key]))
            linked.append(part[part["_key"].isin(ids.dropna())])
        matches = pd.concat(linked, ignore_index=True).drop_duplicates()
        audit[f"{kind}_collisions_matched"] = int(matches["_key"].nunique())
        if len(matches) == 0:
            raise ValueError(f"No safe {kind} matches. Check for rounded IDs or a mismatched data release.")
        if kind == "vehicles":
            if "vehicle_type" in matches:
                valid = numeric(matches["vehicle_type"])
                matches["vehicle_type"] = valid.where(valid.isin(FIELDS["vehicle_type"][2]))
                modes = matches.groupby("_key")["vehicle_type"].agg(
                    lambda values: values.mode().iloc[0] if values.notna().any() else np.nan
                )
                frame = frame.assign(vehicle_type=ids.map(modes))
            if "age_of_vehicle" in matches:
                age = numeric(matches["age_of_vehicle"])
                medians = matches.assign(age_of_vehicle=age.where(age >= 0)).groupby(
                    "_key"
                )["age_of_vehicle"].median()
                frame = frame.assign(age_of_vehicle=ids.map(medians))
    return frame, audit


def load_collisions(data_dir):
    tables, reports = read_tables(data_dir)
    print(json.dumps(reports, indent=2, ensure_ascii=False), flush=True)
    primary = [frame.rename(columns={target: "_severity"})
               for frame, target in tables if target in TARGETS]
    if not primary:
        raise ValueError("Supply a collision/accident CSV with a collision-level severity target.")
    frame = pd.concat(primary, ignore_index=True)
    full_size = len(frame)
    source_targets = numeric(frame["_severity"])
    source_targets = source_targets.fillna(frame["_severity"].str.strip().str.lower().map(
        {label.lower(): code for code, label in CLASSES.items()}
    ))
    raw_counts = class_counts(source_targets)
    exact_duplicates = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()
    frame["_severity"] = source_targets.loc[frame.index]
    missing_targets = int((~frame["_severity"].isin(CLASSES)).sum())
    frame = frame[frame["_severity"].isin(CLASSES)].copy()
    # Valid identifiers must denote one collision. Scientific-notation IDs are lossy.
    key = collision_key(frame)
    ids = usable_key(frame[key]) if key else pd.Series(np.nan, index=frame.index)
    if ids.dropna().duplicated().any():
        raise ValueError("Conflicting records for a valid collision ID. Resolve them in the source CSV.")
    related = {}
    for table, target in tables:
        if target == "casualty_severity" or "casualty_reference" in table:
            related.setdefault("casualties", []).append(table)
        elif target not in TARGETS and ("vehicle_type" in table or "vehicle_reference" in table):
            related.setdefault("vehicles", []).append(table)
    frame, joins = add_related(frame, related)
    target = frame.pop("_severity").astype(int)
    candidates = frame.columns.tolist()
    features = {}
    for name, (_, _, codes) in FIELDS.items():
        if name not in frame:
            continue
        if name == "time":
            parts = frame[name].str.strip().str.extract(r"^([01]?\d|2[0-3]):([0-5]\d)$")
            values = numeric(parts[0]) * 60 + numeric(parts[1])
        else:
            values = numeric(frame[name])
            if name == "junction_control" and "junction_detail" in frame:
                # For an explicitly non-junction record, control is not applicable.
                values = values.mask(numeric(frame["junction_detail"]) == 0, 0)
            if codes:
                values = values.where(values.isin(codes))
            else:
                values = values.where(values >= 0)
        features[name] = values.astype(float)
    metadata = {
        "files": reports,
        "target": next(report["target"] for report in reports if report.get("target") in TARGETS),
        "source_rows": full_size,
        "source_class_distribution": raw_counts,
        "eligible_rows": len(frame),
        "eligible_class_distribution": class_counts(target),
        "exact_duplicates_removed": exact_duplicates,
        "invalid_targets_removed": missing_targets,
        "unusable_collision_ids": int(ids.isna().sum()),
        "related_table_join": joins,
        "excluded_outcome_features": [name for name in candidates
                                      if name not in features and OUTCOME_PATTERN.search(name)],
        "other_excluded_columns": [name for name in candidates if name not in features
                                   and not OUTCOME_PATTERN.search(name)],
    }
    return pd.DataFrame(features), target, metadata


def cyclical(values, period, offset):
    angles = (values[:, 0] - offset) * (2 * np.pi / period)
    return np.column_stack((np.sin(angles), np.cos(angles)))


def prepare(data_dir):
    X, y, metadata = load_collisions(data_dir)
    if any(count < 7 for count in class_counts(y).values()):
        raise ValueError("Provide at least seven valid collisions per severity for stratification.")
    if metadata["source_rows"] > 150_000 and len(X) > 120_000:
        X, _, y, _ = train_test_split(X, y, train_size=120_000, stratify=y, random_state=SEED)
    train, remainder, y_train, y_remainder = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    val, test, y_val, y_test = train_test_split(
        remainder, y_remainder, test_size=0.50, stratify=y_remainder, random_state=SEED
    )
    fields = []
    transformers = []
    for name in train:
        label, group, codes = FIELDS[name]
        values = train[name].dropna()
        if values.empty:
            continue
        field = {"name": name, "label": label, "group": group}
        if name in CYCLES:
            period, offset = CYCLES[name]
            pipeline = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(
                cyclical, kw_args={"period": period, "offset": offset}
            ), StandardScaler())
        elif codes:
            pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        else:
            pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        if codes:
            field.update(kind="select", default=int(values.mode().iloc[0]), options=[
                {"value": code, "label": text} for code, text in codes.items()
                if code in values.unique()
            ])
        elif name == "time":
            field.update(kind="time", min=0, max=1439, step=1, default=int(values.median()))
        else:
            step = 0.5 if name == "age_of_vehicle" else 1
            minimum = float(values.min())
            default = minimum + round((float(values.median()) - minimum) / step) * step
            field.update(kind="range", min=minimum, max=float(values.max()),
                         step=step, default=default,
                         unit="mph" if name == "speed_limit" else "years")
            if name == "speed_limit":
                field["allowed_values"] = sorted(values.unique().astype(int).tolist())
                field["default"] = min(field["allowed_values"], key=lambda value: abs(default - value))
        fields.append(field)
        transformers.append((name, pipeline, [name]))
    if not transformers:
        raise ValueError("No supported predictor fields have usable training data.")
    preprocessor = ColumnTransformer(transformers)
    preprocessor.fit(train)
    metadata.update({
        "modeled_rows": len(X), "sampling_cap_applied": len(X) < metadata["eligible_rows"],
        "seed": SEED, "splits": {
            name: {"rows": len(labels), "class_distribution": class_counts(labels)}
            for name, labels in (("train", y_train), ("validation", y_val), ("test", y_test))
        },
        "cycle_features": [name for name in CYCLES if name in train and train[name].notna().any()]
    })
    schema = {"features": fields, "classes": [
        {"code": code, "label": label} for code, label in CLASSES.items()
    ]}
    return preprocessor, schema, metadata, (train, val, test), (y_train, y_val, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--inspect", action="store_true", help="Print raw CSV profiles only")
    args = parser.parse_args()
    if args.inspect:
        print(json.dumps(read_tables(args.data_dir)[1], indent=2, ensure_ascii=False))
    else:
        pipeline, schema, metadata, partitions, _ = prepare(args.data_dir)
        print(json.dumps(metadata["splits"], indent=2))
        for partition in partitions:
            matrix = pipeline.transform(partition)
            assert np.isfinite(matrix).all()
            print(f"Finite feature matrix: {matrix.shape}")
