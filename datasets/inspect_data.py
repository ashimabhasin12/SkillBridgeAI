
from pathlib import Path
import pandas as pd
import zipfile

RAW_DIR = Path(__file__).parent / "raw"

print("=" * 60)
print("SKILLBRIDGE AI - DATASET INSPECTION")
print("=" * 60)

for file in sorted(RAW_DIR.iterdir()):
    if not file.is_file():
        continue

    print(f"\nDATASET: {file.name}")
    print("-" * 60)

    try:
        if file.suffix.lower() == ".xlsx":
            df = pd.read_excel(file)

            print("Total records:", len(df))
            print("Total columns:", len(df.columns))
            print("Columns:", df.columns.tolist())
            print("Missing values:")
            print(df.isnull().sum())

        elif file.suffix.lower() == ".csv":
            df = pd.read_csv(
                file,
                sep=None,
                engine="python",
                encoding="utf-8-sig"
            )

            print("Total records:", len(df))
            print("Total columns:", len(df.columns))
            print("Columns:", df.columns.tolist())

        elif file.suffix.lower() == ".zip":
            with zipfile.ZipFile(file, "r") as archive:
                names = archive.namelist()

                print("Total archive entries:", len(names))
                print("Dataset files:")

                for name in names:
                    if name.endswith(
                        (".csv", ".json", ".jsonl", ".xlsx", ".txt")
                    ):
                        print(name)

    except Exception as error:
        print("Error:", error)

print("\nDATASET INSPECTION COMPLETE")
