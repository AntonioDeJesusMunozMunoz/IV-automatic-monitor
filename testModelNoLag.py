import time
import threading
import cv2
import tkinter as tk  # nadamas para elegir el archivo
from tkinter import filedialog
from ultralytics import YOLO


def elegirArchivo():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:
        return filedialog.askopenfilename(
            title="elegir modelo",
            filetypes=[("weights", "*.pt")],
            initialdir=".",
        )
    finally:
        root.destroy()


class LatestFrame:
    """Reads the stream continuously and keeps only the newest frame."""

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.frame = None
        self.ok = True
        self.lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.ok:
            ok, f = self.cap.read()
            if not ok:
                self.ok = False
                break
            with self.lock:
                self.frame = f

    def read(self):
        with self.lock:
            return None if self.frame is None else self.frame.copy()

    def release(self):
        self.ok = False
        self.cap.release()


# ================================vars============================
SOURCE = "http://192.168.100.219:8080/video"
TARGET_FPS = 10
interval = 1.0 / TARGET_FPS

weights = elegirArchivo()
if not weights:
    raise SystemExit("no se eligio modelo")
model = YOLO(weights)

# ==============================setup=============================
stream = LatestFrame(SOURCE)
last = 0.0
prev = time.perf_counter()

# ============================================loop principal=====================================================
while stream.ok:
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    if time.perf_counter() - last < interval:
        time.sleep(0.005)
        continue

    frame = stream.read()
    if frame is None:
        continue
    last = time.perf_counter()

    # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)  # uncomment if your training images were portrait

    r = model.track(
        frame,
        tracker="botsort.yaml",
        persist=True,
        conf=0.25,
        imgsz=640,
        device=0,
        verbose=False,
    )[0]
    out = r.plot()  # frame with masks, labels, confidences, track IDs drawn

    now = time.perf_counter()
    fps = 1.0 / (now - prev)
    prev = now
    cv2.putText(out, f"{fps:.1f} FPS", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("live", out)

# ============================================cleanup===============================================
stream.release()
cv2.destroyAllWindows()