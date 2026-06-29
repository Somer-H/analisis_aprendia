import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

# Configuración inicial
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
fake = Faker('es_MX')

NUM_ESTUDIANTES = 5000  # 5,000 estudiantes para generar 500,000 interacciones (~100 por estudiante)
NUM_INTERACCIONES = 500000
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))

print(f"Generando datos en: {OUTPUT_DIR}")

# ---------------------------------------------------------
# 1. GENERACIÓN DE ESTUDIANTES
# ---------------------------------------------------------
print("Generando tabla de estudiantes...")

estudiantes = []
perfiles_latentes = ['Aprendiz Rápido', 'Promedio', 'Requiere Refuerzo']
probabilidades_latentes = [0.30, 0.50, 0.20]

perfiles_audiologicos = ['Sordo', 'Sordo', 'Sordo', 'Hipoacusia', 'Oyente'] # Mayoría sordos
rangos_edad = ['Niño (6-12)', 'Adolescente (13-17)', 'Adulto (18-35)', 'Adulto Mayor (36+)']

for i in range(1, NUM_ESTUDIANTES + 1):
    estudiante = {
        'estudiante_id': i,
        'nombre_usuario': fake.user_name() + str(random.randint(10, 99)),
        'nombre_real': fake.name(),
        'perfil_audiologico': random.choice(perfiles_audiologicos),
        'rango_edad': np.random.choice(rangos_edad, p=[0.45, 0.30, 0.20, 0.05]), # Inyectando realismo a las edades
        # Este es el valor "Real" u oculto que el K-Means deberá descubrir
        'perfil_latente_real': np.random.choice(perfiles_latentes, p=probabilidades_latentes)
    }
    estudiantes.append(estudiante)

df_estudiantes = pd.DataFrame(estudiantes)

# ---------------------------------------------------------
# 2. GENERACIÓN DE INTERACCIONES (REACTIVOS)
# ---------------------------------------------------------
print(f"Generando {NUM_INTERACCIONES} interacciones...")

interacciones = []
fechas_base = datetime(2025, 1, 1)

# Preparar listas para vectorización (mucho más rápido que iterar 500k veces)
estudiantes_ids = np.random.choice(df_estudiantes['estudiante_id'], size=NUM_INTERACCIONES)

# Unimos los ids con sus perfiles para asignarles el comportamiento correcto
perfiles_map = df_estudiantes.set_index('estudiante_id')['perfil_latente_real'].to_dict()
perfiles_asignados = np.array([perfiles_map[eid] for eid in estudiantes_ids])

# Matrices de datos vacíos
tiempos_ms = np.zeros(NUM_INTERACCIONES)
completados = np.zeros(NUM_INTERACCIONES)
intentos = np.zeros(NUM_INTERACCIONES)

# Lógica por perfil
mask_rapido = perfiles_asignados == 'Aprendiz Rápido'
mask_promedio = perfiles_asignados == 'Promedio'
mask_refuerzo = perfiles_asignados == 'Requiere Refuerzo'

# --- Aprendiz Rápido ---
n_rapido = mask_rapido.sum()
tiempos_ms[mask_rapido] = np.random.normal(loc=3500, scale=800, size=n_rapido) # Tiempos bajos
completados[mask_rapido] = np.random.binomial(n=1, p=0.90, size=n_rapido) # Alta precisión
intentos[mask_rapido] = np.random.poisson(lam=0.5, size=n_rapido) # Pocos intentos previos

# --- Promedio ---
n_prom = mask_promedio.sum()
tiempos_ms[mask_promedio] = np.random.normal(loc=6000, scale=1500, size=n_prom) 
completados[mask_promedio] = np.random.binomial(n=1, p=0.70, size=n_prom) 
intentos[mask_promedio] = np.random.poisson(lam=1.5, size=n_prom) 

# --- Requiere Refuerzo ---
n_ref = mask_refuerzo.sum()
tiempos_ms[mask_refuerzo] = np.random.normal(loc=12000, scale=4000, size=n_ref) # Lentos y muy variables
completados[mask_refuerzo] = np.random.binomial(n=1, p=0.40, size=n_ref) # Baja precisión
intentos[mask_refuerzo] = np.random.poisson(lam=3.5, size=n_ref) # Muchos intentos

# Limpiar tiempos negativos generados por la distribución normal
tiempos_ms = np.clip(tiempos_ms, a_min=500, a_max=None)
intentos = np.clip(intentos, a_min=0, a_max=None)

# Construir DataFrame de Interacciones
df_interacciones = pd.DataFrame({
    'interaccion_id': range(1, NUM_INTERACCIONES + 1),
    'estudiante_id': estudiantes_ids,
    'leccion_id': np.random.randint(1, 101, size=NUM_INTERACCIONES),
    'tema': np.random.choice(['Gramática', 'Vocabulario', 'Comprensión Lectora', 'Matemáticas Básicas'], p=[0.15, 0.40, 0.25, 0.20], size=NUM_INTERACCIONES),
    'dificultad_reactivo': np.random.choice([1, 2, 3, 4, 5], p=[0.40, 0.30, 0.15, 0.10, 0.05], size=NUM_INTERACCIONES),
    'intentos_fallidos_previos': intentos.astype(int),
    'tiempo_respuesta_ms': tiempos_ms,
    'completado': completados.astype(int)
})

# --- INYECCIÓN DE CORRELACIONES MATEMÁTICAS REALISTAS ---
print("Inyectando correlaciones matemáticas cruzadas (Dificultad, Demografía, Tiempo, etc)...")

# 1. Tema vs Aciertos (Gramática es difícil, Vocabulario es fácil)
mask_gramatica = df_interacciones['tema'] == 'Gramática'
flip_to_0 = np.random.binomial(n=1, p=0.45, size=mask_gramatica.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_gramatica].index[flip_to_0], 'completado'] = 0

mask_vocabulario = df_interacciones['tema'] == 'Vocabulario'
flip_to_1 = np.random.binomial(n=1, p=0.35, size=mask_vocabulario.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_vocabulario].index[flip_to_1], 'completado'] = 1

# 2. Dificultad vs Tiempo, Intentos y Aciertos
mask_dificil = df_interacciones['dificultad_reactivo'] >= 4
df_interacciones.loc[mask_dificil, 'tiempo_respuesta_ms'] += np.random.uniform(3000, 8000, size=mask_dificil.sum())
df_interacciones.loc[mask_dificil, 'intentos_fallidos_previos'] += np.random.randint(1, 4, size=mask_dificil.sum())
flip_dificil_to_0 = np.random.binomial(n=1, p=0.40, size=mask_dificil.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_dificil].index[flip_dificil_to_0], 'completado'] = 0

mask_facil = df_interacciones['dificultad_reactivo'] <= 2
df_interacciones.loc[mask_facil, 'tiempo_respuesta_ms'] -= np.random.uniform(1000, 3000, size=mask_facil.sum())
df_interacciones.loc[mask_facil, 'tiempo_respuesta_ms'] = np.clip(df_interacciones.loc[mask_facil, 'tiempo_respuesta_ms'], a_min=500, a_max=None)
flip_facil_to_1 = np.random.binomial(n=1, p=0.30, size=mask_facil.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_facil].index[flip_facil_to_1], 'completado'] = 1

# 3. Perfil Audiológico vs Rendimiento
perfil_audio_map = df_estudiantes.set_index('estudiante_id')['perfil_audiologico'].to_dict()
perfiles_audio_interacciones = df_interacciones['estudiante_id'].map(perfil_audio_map)

mask_hipoacusia = perfiles_audio_interacciones == 'Hipoacusia'
df_interacciones.loc[mask_hipoacusia, 'tiempo_respuesta_ms'] += np.random.uniform(1000, 4000, size=mask_hipoacusia.sum())
flip_hipo_to_0 = np.random.binomial(n=1, p=0.25, size=mask_hipoacusia.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_hipoacusia].index[flip_hipo_to_0], 'completado'] = 0

mask_sordo = perfiles_audio_interacciones == 'Sordo'
flip_sordo_to_1 = np.random.binomial(n=1, p=0.20, size=mask_sordo.sum()).astype(bool)
df_interacciones.loc[df_interacciones[mask_sordo].index[flip_sordo_to_1], 'completado'] = 1

# 4. Edad vs Tiempo e Intentos
edad_map = df_estudiantes.set_index('estudiante_id')['rango_edad'].to_dict()
edades_interacciones = df_interacciones['estudiante_id'].map(edad_map)

mask_adulto_mayor = edades_interacciones == 'Adulto Mayor (36+)'
df_interacciones.loc[mask_adulto_mayor, 'tiempo_respuesta_ms'] += np.random.uniform(2000, 6000, size=mask_adulto_mayor.sum())

mask_nino = edades_interacciones == 'Niño (6-12)'
df_interacciones.loc[mask_nino, 'tiempo_respuesta_ms'] -= np.random.uniform(500, 2000, size=mask_nino.sum())
df_interacciones.loc[mask_nino, 'tiempo_respuesta_ms'] = np.clip(df_interacciones.loc[mask_nino, 'tiempo_respuesta_ms'], a_min=500, a_max=None)
df_interacciones.loc[mask_nino, 'intentos_fallidos_previos'] += np.random.randint(0, 3, size=mask_nino.sum())

# Generar fechas simulando que jugaron a lo largo de 6 meses
df_interacciones['dias_offset'] = np.random.randint(0, 180, size=NUM_INTERACCIONES)
df_interacciones['fecha_interaccion'] = [fechas_base + timedelta(days=int(d)) for d in df_interacciones['dias_offset']]
df_interacciones.drop(columns=['dias_offset'], inplace=True)

# ---------------------------------------------------------
# 3. INYECCIÓN DE RUIDO Y ANOMALÍAS (Para el EDA)
# ---------------------------------------------------------
print("Inyectando anomalías y valores nulos para el ejercicio de limpieza...")

# 3.1 Valores Nulos (MCAR - Missing Completely At Random)
# Simulamos que en un 3% de los casos hubo fallos de red y no se capturó el tiempo de respuesta
idx_nulos = df_interacciones.sample(frac=0.03, random_state=SEED).index
df_interacciones.loc[idx_nulos, 'tiempo_respuesta_ms'] = np.nan

# 3.2 Anomalías Extremas (Outliers)
# Simulamos tiempos imposibles negativos y tiempos extremadamente altos (dejó el celular prendido)
idx_outliers = df_interacciones.sample(frac=0.01, random_state=SEED+1).index
mitad = len(idx_outliers) // 2

# Outliers negativos
df_interacciones.loc[idx_outliers[:mitad], 'tiempo_respuesta_ms'] = np.random.uniform(-5000, -100, size=mitad)
# Outliers altísimos (e.g. 5 horas)
df_interacciones.loc[idx_outliers[mitad:], 'tiempo_respuesta_ms'] = np.random.uniform(3600000, 18000000, size=len(idx_outliers) - mitad)

# 3.3 Valores Duplicados
# Seleccionar unas 500 filas y duplicarlas simulando un "doble click" en el frontend
df_duplicados = df_interacciones.sample(n=500, random_state=SEED+2)
df_interacciones = pd.concat([df_interacciones, df_duplicados], ignore_index=True)

# Desordenar el dataset para que parezca más realista
df_interacciones = df_interacciones.sample(frac=1, random_state=SEED).reset_index(drop=True)

# ---------------------------------------------------------
# 4. GUARDAR ARCHIVOS CSV
# ---------------------------------------------------------
file_estudiantes = os.path.join(OUTPUT_DIR, 'estudiantes.csv')
file_interacciones = os.path.join(OUTPUT_DIR, 'interacciones.csv')

df_estudiantes.to_csv(file_estudiantes, index=False, encoding='utf-8')
df_interacciones.to_csv(file_interacciones, index=False, encoding='utf-8')

print("¡Proceso Finalizado!")
print(f"Estudiantes generados: {len(df_estudiantes)}")
print(f"Interacciones generadas: {len(df_interacciones)} (incluye duplicados intencionales)")
print(f"Archivos guardados en: {OUTPUT_DIR}")
