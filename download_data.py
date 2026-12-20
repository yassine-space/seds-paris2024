"""Re-download the Kaggle Paris 2024 dataset into data/ (no account needed).
Source: https://www.kaggle.com/datasets/piterfm/paris-2024-olympic-summer-games
Credit the dataset author (piterfm) in your report.
"""
import io, urllib.request, zipfile
from pathlib import Path
URL = "https://www.kaggle.com/api/v1/datasets/download/piterfm/paris-2024-olympic-summer-games"
KEEP = {"athletes.csv","medals_total.csv","medallists.csv","medals.csv",
        "events.csv","schedules.csv","venues.csv","nocs.csv"}
data = Path(__file__).parent / "data"; data.mkdir(exist_ok=True)
blob = urllib.request.urlopen(URL).read()
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    for name in z.namelist():
        if Path(name).name in KEEP:
            (data / Path(name).name).write_bytes(z.read(name)); print("saved", Path(name).name)
print("Done: python train.py, then python app.py")
