
import pandas as pd

from dataset_builder._paths import PROJECT_ROOT
PILOT_DIR = PROJECT_ROOT / "data" / "coverage" / "pilot_dataset"

FILES = [
    "images_minsk_pilot.csv",
    "images_grodno_pilot.csv",
    "images_minsk_panorama_supplement.csv",
    "images_grodno_panorama_supplement.csv",
]


def main():
    print("=" * 65)
    print("GELOCATE AI — PILOT DATASET INSPECTION")
    print("=" * 65)

    for filename in FILES:
        path = PILOT_DIR / filename

        print(f"\n{'-' * 65}")
        print(f"FILE: {filename}")

        if not path.exists():
            print("[ERROR] File not found")
            continue

        df = pd.read_csv(path)

        print(f"Rows: {len(df)}")
        print(f"Columns: {len(df.columns)}")
        print("\nColumn names:")
        for column in df.columns:
            print(f"  - {column}")

        print("\nFirst 3 records:")
        print(df.head(3).to_string(index=False))

        if "image_id" in df.columns:
            print(
                "\nUnique image IDs:",
                df["image_id"].nunique()
            )

            print(
                "Missing image IDs:",
                df["image_id"].isna().sum()
            )

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
