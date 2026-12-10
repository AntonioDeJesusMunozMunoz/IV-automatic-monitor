import time
import cv2
import tkinter as tk #nadamas para elegir el archivo
from tkinter import filedialog
from ultralytics import YOLO

def elegirArchivo():
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    try:
        return filedialog.askopenfilename(
            title = "elegir modelo",
            filetypes=[("weights", "*.pt")],
            initialdir="."
        )
    finally:
        root.destroy()

#================================vars============================
SOURCE = "http://192.168.100.219:8080/video"

model = YOLO(elegirArchivo())



#==============================setup=============================
cap = cv2.VideoCapture(SOURCE)  # on Windows, try cv2.VideoCapture(0, cv2.CAP_DSHOW) if it is slow or black
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_FPS, 60)           # the camera may ignore this
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # reduce lag on streams (not always honored)

prev = time.perf_counter()

#============================================loop principal=====================================================
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)  # uncomment if your training images were portrait

    r = model.track(frame, tracker="botsort.yaml", conf=0.25, imgsz=640, device=0, verbose=False, )[0]
    out = r.plot()  # frame with masks, labels, confidences drawn

    now = time.perf_counter()
    fps = 1.0 / (now - prev)
    prev = now
    cv2.putText(out, f"{fps:.1f} FPS", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("live", out)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#============================================cleanup===============================================
cap.release()
cv2.destroyAllWindows()