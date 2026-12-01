#=================== imports ==================================
from ultralytics import YOLO

#================ explicacion de parametros de entrenamiento====
#imgz es el tamaño  de las imagenes con que se entrena
#   mas grande preserva mas detalles 
#   pero tambien hace que sea mas pesado al entrenar
#deterministic fuerza que sea determinista 
#   para mejorar reproducibilidad
#   puede que ralentice entrenamiento

#================ Entrenamiento ================================
#TODO de momento usamos nano para iterar rapido
def main():
    model = YOLO("yolov8n-seg.pt")
    model.train(
        data= "./data/proyIA_ver1-8020_2/data.yaml", 
        epochs = 100,
        patience = 40, 
        imgsz=640, 
        seed=67,
        deterministic=True,
        device = 0,
        name = "nanoTest"
        )

if __name__ == "__main__":
    main()