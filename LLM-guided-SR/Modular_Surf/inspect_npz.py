import numpy as np
import os

# Ruta al archivo .npz (usando raw string para evitar problemas con barras invertidas)
file_path = r"C:\Users\bobea\OneDrive\Desktop\Universidad\Semestre 12\Imperial\Codigos\ADOK+LLM\ADoK-S\Results\Synthv2\RunWithoutLLM1\It5\Global\synthetic_data_step1.npz"

# Verificar si el archivo existe
if not os.path.exists(file_path):
    print(f"Error: El archivo '{file_path}' no existe en el directorio actual.")
    print("Directorio actual:", os.getcwd())
    exit(1)

# Cargar datos
print(f"Cargando archivo: {file_path}")
data = np.load(file_path, allow_pickle=True)

print("\n" + "="*50)
print("INSPECCIÓN DEL ARCHIVO .NPZ")
print("="*50)
print(f"Claves disponibles: {data.files}")

# Mostrar detalles de cada clave
for key in data.files:
    array = data[key]
    print(f"\n{key}:")
    print(f"  Forma (shape): {array.shape}")
    print(f"  Tipo de datos: {array.dtype}")
    print(f"  Dimensiones: {array.ndim}")
    
    if array.size > 0:
        print(f"  Primeros 10 valores (aplanados): {array.flat[:10]}")
        if array.ndim == 2:
            print(f"  Primeras 3 filas:")
            print(array[:3])
    else:
        print("  Array vacío")

print("\n" + "="*50)
print("Inspección completada.")
print("Para más detalles, puedes acceder a data['clave'] en un entorno interactivo.")