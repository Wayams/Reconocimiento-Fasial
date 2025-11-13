import cv2
import os
import imutils
import time

def seleccionar_camara():
    print("Buscando cámaras conectadas...")
    max_cams = 10  # Máximo 10 cámaras para escanear
    cams_disponibles = []
    for i in range(max_cams):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            print(f"Cámara {i} detectada.")
            cams_disponibles.append(i)
            cap.release()

    if not cams_disponibles:
        print("No se detectaron cámaras.")
        return None

    print("\nCámaras disponibles:")
    for cam in cams_disponibles:
        print(f"{cam} - Cámara {cam}")

    while True:
        try:
            eleccion = int(input("Selecciona la cámara que deseas usar (número): "))
            if eleccion in cams_disponibles:
                return eleccion
            else:
                print("Número inválido, intenta otra vez.")
        except ValueError:
            print("Por favor, ingresa un número válido.")

# Solicita el nombre y crea carpeta automáticamente
personName = input("¿Cuál es tu nombre?: ")
dataPath = 'D:/Reconocimiento Facial/Data'  # Cambiar si tu memoria USB tiene otra letra
personPath = os.path.join(dataPath, personName)

if not os.path.exists(personPath):
    print('Carpeta creada:', personPath)
    os.makedirs(personPath)

camara_id = seleccionar_camara()
if camara_id is None:
    print("No se seleccionó ninguna cámara. Saliendo...")
    exit()

# Inicia la cámara seleccionada
cap = cv2.VideoCapture(camara_id, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("No se pudo abrir la cámara seleccionada.")
    exit()

# Carga el clasificador Haar
faceClassif = cv2.CascadeClassifier('D:/Reconocimiento Facial/haarcascade_frontalface_default.xml')
if faceClassif.empty():
    print("Error al cargar el clasificador Haar.")
    exit()

count = 0
max_time = 10  # segundos
max_no_face_time = 5  # segundos sin ver rostros

start_time = time.time()
last_face_time = start_time

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=640)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = frame.copy()

    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        last_face_time = time.time()  # Actualiza la última vez que se vio un rostro

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        rostro = auxFrame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(os.path.join(personPath, f'rostro_{count}.jpg'), rostro)
        count += 1

    cv2.imshow('frame', frame)

    elapsed_time = time.time() - start_time
    no_face_duration = time.time() - last_face_time

    if elapsed_time >= max_time:
        print("Se alcanzaron los 10 segundos.")
        break
    if no_face_duration >= max_no_face_time:
        print("No se detectó ningún rostro.")
        break

    if cv2.waitKey(1) == 27:  # Tecla Esc para salir manualmente
        break

cap.release()
cv2.destroyAllWindows()