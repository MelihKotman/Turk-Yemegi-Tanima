"""README için arayüz ekran görüntüleri (başsız): python -m tools.make_screenshots <koşu>"""
import io, os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from pathlib import Path
import pandas as pd
from PIL import Image
from PySide6.QtWidgets import QApplication

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.desktop_app import MainWindow, setup_app  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "cnn_s42"
out = ROOT / "docs"
out.mkdir(exist_ok=True)
df = pd.read_parquet(next((ROOT / "data/raw/data").glob("test-*.parquet")))
print(df.columns.tolist(), len(df))
imgcol = [c for c in df.columns if "image" in c.lower()][0]
cell = df.iloc[int(sys.argv[2]) if len(sys.argv) > 2 else 0][imgcol]
raw = cell["bytes"] if isinstance(cell, dict) else cell
img = Image.open(io.BytesIO(raw)).convert("RGB")

app = QApplication(sys.argv[:1])
setup_app(app)
w = MainWindow(run)
w.resize(1240, 820)
w.show()
app.processEvents()
w.predict_tab.set_image(img)
t0 = time.time()
while time.time() - t0 < 3.0:   # tahmin iş parçacığı + halka animasyonu bitsin
    app.processEvents()
    time.sleep(0.02)
names = ["tani", "nasil", "sonuc", "gunluk"]
for k, n in enumerate(names):
    w.goto(k)
    for _ in range(40):
        app.processEvents()
    w.grab().save(str(out / f"arayuz_{n}.png"))
    print("saved", n)
