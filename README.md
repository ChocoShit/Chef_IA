# 🍳 Chef IA — Sistema Inteligente de Recomendación Gastronómica

Aplicación web interactiva desarrollada en **Python** y **Streamlit** que recomienda y evalúa recetas internacionales combinando **Lógica Difusa** y una **Red Neuronal Artificial (MLP 9-10-1)**.

---

## 🧠 Arquitectura del Sistema

1. **Fusificación Nutricional (9 variables de entrada):**
   Cada receta se evalúa mediante funciones de pertenencia triangulares a partir de tres macronutrientes clave:
   - **Calorías (`kcal`):** Baja, Media, Alta
   - **Proteínas (`g`):** Baja, Media, Alta
   - **Grasas (`g`):** Baja, Media, Alta

2. **Modelo Neuroborroso (`MLP 9-10-1`):**
   - **Capa de entrada:** 9 grados de pertenencia difusa.
   - **Capa oculta:** 10 neuronas con activación no lineal.
   - **Capa de salida:** 1 neurona que estima la valoración nutricional/gastronómica en escala de `1.0` a `5.0`.

3. **Interfaz y Traducción Dinámica:**
   - Filtrado por tipo de comida (*desayuno, almuerzo, cena, postre, sopa, aperitivo*), país de origen y palabras clave.
   - Traducción en bloque con caché (`@st.cache_data`) y respaldo automático para presentar títulos, ingredientes y pasos de preparación en español.

---

## 📁 Estructura del Proyecto

```text
Program_FuzzyLogic/
├── .streamlit/
│   └── config.toml                        # Configuración de tema de Streamlit
├── app/
│   ├── app.py                             # Aplicación principal Streamlit
│   ├── model_9_10_1.py                    # Arquitectura de la red neuronal MLP (9-10-1)
│   ├── modelo.pkl                         # Pesos entrenados del modelo
│   └── recipes_internacional_es_final.csv # Dataset procesado de recetas internacionales
├── processing/
│   ├── backup_recipes_final.csv           # Respaldo del dataset
│   └── traducir_dataset.py                # Script de preprocesamiento y traducción
├── reports/
│   ├── memoria_trabajo.tex                # Memoria técnica en LaTeX (USAL)
│   ├── presentacion.tex                   # Presentación académica en LaTeX
│   └── usal.jpeg                          # Logotipo institucional
├── .gitignore
├── README.md
└── requirements.txt