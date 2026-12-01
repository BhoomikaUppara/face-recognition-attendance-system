import csv
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.register_faces import load_known


def main():
    date_str = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")

    registered = sorted(load_known().keys())
    if not registered:
        raise SystemExit("No registered faces. Run: python src\\register_faces.py")

    present = {}
    if config.ATTENDANCE_FILE.exists():
        with open(config.ATTENDANCE_FILE, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["date"] == date_str:
                    present[row["name"]] = row["time"]

    absent = [n for n in registered if n not in present]

    print(f"\nAttendance report for {date_str}")
    print("=" * 40)
    print(f"Registered: {len(registered)} | Present: {len(present)} | Absent: {len(absent)}\n")

    print("PRESENT:")
    if present:
        for name, t in sorted(present.items()):
            print(f"  [P] {name}  ({t})")
    else:
        print("  (nobody)")

    print("\nABSENT:")
    if absent:
        for name in absent:
            print(f"  [A] {name}")
    else:
        print("  (nobody)")
    print()


if __name__ == "__main__":
    main()