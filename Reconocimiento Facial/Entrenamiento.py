import cv2
import os
import numpy as np

# Ruta donde están los datos
dataPath = 'D:/Reconocimiento Facial/Data'
modelPath = 'D:/Reconocimiento Facial/modeloLBPHFace.xml'
logPath = 'D:/Reconocimiento Facial/personas_entrenadas.txt'

# Leer nombres de carpetas existentes (personas)
personList = os.listdir(dataPath)

# Leer personas ya entrenadas, si existe el archivo
entrenadas = set()
if os.path.exists(logPath):
    with open(logPath, 'r') as f:
        entrenadas = set(line.strip() for line in f)

# Filtrar solo las personas nuevas
nuevas_personas = [p for p in personList if p not in entrenadas]

if not nuevas_personas:
    print("No hay nuevas personas por entrenar. El modelo está actualizado.")
    exit()

labels = []
facesData = []
label_count = 0

print(f"Procesando {len(nuevas_personas)} nueva(s) persona(s)...")

for personName in nuevas_personas:
    personPath = os.path.join(dataPath, personName)
    imageNames = os.listdir(personPath)

    print(f"\n➡ Procesando imágenes de: {personName} ({len(imageNames)} imágenes)")

    for idx, imageName in enumerate(imageNames):
        imagePath = os.path.join(personPath, imageName)
        image = cv2.imread(imagePath, cv2.IMREAD_GRAYSCALE)
        if image is None:
            print(f"  ⚠ Imagen no válida o dañada: {imagePath}")
            continue

        # Validación de tamaño
        if image.shape[0] < 50 or image.shape[1] < 50:
            print(f"  ⚠ Imagen muy pequeña: {imagePath}")
            continue

        facesData.append(image)
        labels.append(label_count)

        # Mostrar una imagen cada cierto número
        if idx % max(1, len(imageNames)//3) == 0:
            cv2.imshow(f'Ejemplo - {personName}', image)
            cv2.waitKey(500)

    label_count += 1
    cv2.destroyAllWindows()

# Crear reconocedor y entrenar
print("\n🧠 Entrenando modelo, por favor espera...")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.train(facesData, np.array(labels))

# Guardar el modelo entrenado
face_recognizer.save(modelPath)

# Registrar las nuevas personas como ya entrenadas
with open(logPath, 'a') as f:
    for p in nuevas_personas:
        f.write(p + '\n')

print("\n✅ Entrenamiento finalizado. El modelo ha sido guardado exitosamente.")