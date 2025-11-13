import cv2
import os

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

# --- Configuración y carga de modelo ---
dataPath = 'D:/Reconocimiento Facial/Data'
modelPath = 'D:/Reconocimiento Facial/modeloLBPHFace.xml'

if not os.path.exists(modelPath):
    print("No se encontró el modelo entrenado. Ejecuta primero el entrenamiento.")
    exit()

face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read(modelPath)

personNames = os.listdir(dataPath)
if not personNames:
    print("No se encontraron personas en la carpeta de datos.")
    exit()

faceClassif = cv2.CascadeClassifier('D:/Reconocimiento Facial/haarcascade_frontalface_default.xml')
if faceClassif.empty():
    print("Error al cargar el clasificador Haar.")
    exit()

camara_id = seleccionar_camara()
if camara_id is None:
    exit()

cap = cv2.VideoCapture(camara_id, cv2.CAP_DSHOW)
if not cap.isOpened():
    print(f"No se pudo abrir la cámara {camara_id}.")
    exit()

print("🔍 Reconocimiento iniciado. Presiona ESC para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error al leer imagen de la cámara.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    auxFrame = gray.copy()

    faces = faceClassif.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        rostro = auxFrame[y:y + h, x:x + w]
        rostro = cv2.resize(rostro, (150, 150), interpolation=cv2.INTER_CUBIC)

        label, confidence = face_recognizer.predict(rostro)

        # ✅ Lógica corregida:
        # Menor a 70 → reconocimiento positivo (confiable)
        # 70 o más → desconocido
        if confidence < 70:
            name = personNames[label]
            color = (0, 255, 0)
            text = f"{name} ({round(confidence, 2)}%)"
        else:
            name = "Desconocido"
            color = (0, 0, 255)
            text = name

        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    cv2.imshow('Reconocimiento facial', frame)

    if cv2.waitKey(1) == 27:  # ESC para salir
        break

cap.release()
cv2.destroyAllWindows()