import ast
import json
import os
import urllib.parse
import urllib.request
import pandas as pd
import streamlit as st
from deep_translator import GoogleTranslator, MyMemoryTranslator
from model_9_10_1 import NeuralNetwork_9_10_1

RECETAS_POR_PAGINA = 6

st.set_page_config(
    page_title="Chef IA",
    page_icon="🍳",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
    .stApp {
        background: linear-gradient(rgba(15, 23, 18, 0.58), rgba(15, 23, 18, 0.68)),
                    url("https://images.unsplash.com/photo-1504674900247-0877df9cc836?auto=format&fit=crop&w=1920&q=80");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
    }
    [data-testid="stHeaderActionElements"],
    .stHeading a, button[aria-label="Link to this heading"] {
        display: none !important;
    }
    [data-testid="stMainBlockContainer"] {
        background-color: rgba(255, 255, 255, 0.96);
        border-radius: 22px;
        padding: 2rem 2rem 2.5rem 2rem !important;
        margin-top: 1.5rem;
        margin-bottom: 2rem;
        box-shadow: 0 18px 45px rgba(0, 0, 0, 0.35);
    }
    .hero-card {
        background: linear-gradient(135deg, #1b4332 0%, #2d6a4f 60%, #40916c 100%);
        color: #ffffff;
        padding: 1.8rem 2rem;
        border-radius: 18px;
        box-shadow: 0 10px 24px rgba(27, 67, 50, 0.22);
        margin-bottom: 1.4rem;
    }
    .hero-card h1 {
        margin: 0;
        font-size: 2.1rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        color: #ffffff;
    }
    .hero-card p {
        margin: 0.45rem 0 0 0;
        font-size: 1rem;
        color: #d8f3dc;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 6px;
    }
    .badge {
        background: #e9f5ee;
        color: #1b4332;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .badge-ia {
        background: #fff3cd;
        color: #856404;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #2d6a4f, #40916c);
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.2rem;
        font-weight: 700;
        box-shadow: 0 4px 12px rgba(45, 106, 79, 0.25);
    }
    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #1b4332, #2d6a4f);
    }
</style>
""", unsafe_allow_html=True)


def _agrupar_lineas(lineas, max_chars):
    grupos, actual, largo = [], [], 0
    for linea in lineas:
        if actual and largo + len(linea) + 1 > max_chars:
            grupos.append(actual)
            actual, largo = [linea], len(linea)
        else:
            actual.append(linea)
            largo += len(linea) + 1
    if actual:
        grupos.append(actual)
    return grupos


def _traducir_bloque_es(texto):
    try:
        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl=en&tl=es&dt=t&q={urllib.parse.quote(texto)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=6) as resp:
            datos = json.loads(resp.read().decode("utf-8"))
            res = "".join(p[0] for p in datos[0] if p and p[0])
            if res.strip():
                return res
    except Exception:
        pass

    for fn in (
        lambda t: MyMemoryTranslator(source="en-GB", target="es-ES").translate(t),
        lambda t: GoogleTranslator(source="en", target="es").translate(t),
    ):
        try:
            res = fn(texto)
            if res and str(res).strip():
                return str(res)
        except Exception:
            continue

    return texto


@st.cache_data(show_spinner=False)
def traducir_receta(nombre, ings, pasos):
    lineas = [nombre.replace("\n", " ").strip()]
    lineas.extend(x.replace("\n", " ").strip() for x in ings)
    lineas.extend(x.replace("\n", " ").strip() for x in pasos)

    traducidas = []
    for grupo in _agrupar_lineas(lineas, 260):
        bloque = "\n".join(grupo)
        res = _traducir_bloque_es(bloque)
        partes = [p.strip() for p in res.split("\n") if p.strip()]
        if len(partes) == len(grupo):
            traducidas.extend(partes)
        else:
            traducidas.extend(_traducir_bloque_es(item).strip() for item in grupo)

    n_ing = len(ings)
    nom_es = traducidas[0] if traducidas else nombre
    ing_es = traducidas[1:1 + n_ing]
    pas_es = traducidas[1 + n_ing:]
    return nom_es, ing_es, pas_es


def calcular_fuzzy(row):
    cal = float(row.get('calories', 200))
    prot = float(row.get('protein', 15))
    gras = float(row.get('fat', 10))

    return [
        1.0 if cal < 120 else (0.5 if cal < 250 else 0.0),
        0.6 if 120 <= cal <= 350 else (0.3 if cal < 500 else 0.0),
        1.0 if cal > 350 else (0.5 if cal > 250 else 0.0),
        1.0 if prot < 8 else (0.6 if prot < 18 else 0.0),
        0.6 if 8 <= prot <= 25 else (0.3 if prot < 35 else 0.0),
        1.0 if prot > 25 else (0.5 if prot > 15 else 0.0),
        1.0 if gras < 4 else (0.6 if gras < 12 else 0.0),
        0.6 if 4 <= gras <= 15 else (0.3 if gras < 22 else 0.0),
        1.0 if gras > 15 else (0.5 if gras > 8 else 0.0),
    ]


@st.cache_data
def cargar_datos():
    ruta = os.path.join(os.path.dirname(__file__), 'recipes_internacional_es_final.csv')
    df = pd.read_csv(ruta)
    df['cuisine'] = df['cuisine'].str.capitalize()
    return df


@st.cache_resource
def cargar_modelo():
    try:
        ruta = os.path.join(os.path.dirname(__file__), 'modelo.pkl')
        return NeuralNetwork_9_10_1(weights_path=ruta)
    except Exception:
        return None


def parse_lista(valor):
    items = []
    if isinstance(valor, list):
        items = valor
    else:
        try:
            res = ast.literal_eval(str(valor))
            items = res if isinstance(res, list) else []
        except Exception:
            txt = str(valor)
            if '[' in txt:
                items = [x.strip().strip("'\"") for x in txt.replace('[', '').replace(']', '').split(',')]
    return [str(x).strip() for x in items if str(x).strip() and not str(x).strip().isdigit()]


def estimar_rating(row, modelo):
    if modelo:
        try:
            return float(modelo.predict(calcular_fuzzy(row)))
        except Exception:
            pass
    cal = float(row.get('calories', 200))
    return min(5.0, max(1.0, 4.0 - (cal - 300) / 300))


df = cargar_datos()
modelo = cargar_modelo()
paises = ["Todos"] + sorted(df['cuisine'].unique().tolist())

if 'pagina_actual' not in st.session_state:
    st.session_state.pagina_actual = 1

st.markdown("""
<div class="hero-card">
    <h1>🍳 Chef IA</h1>
    <p>Descubre recetas internacionales adaptadas a tus gustos y objetivos nutricionales</p>
</div>
""", unsafe_allow_html=True)

with st.container(border=True):
    st.subheader("📌 Tipo de comida")
    c1, c2, c3 = st.columns(3)
    filtros_comida = {
        'desayuno': c1.checkbox("☕ Desayuno"),
        'almuerzo': c2.checkbox("🍽️ Almuerzo"),
        'cena': c3.checkbox("🌙 Cena"),
    }

    with st.expander("Más categorías"):
        c4, c5, c6 = st.columns(3)
        filtros_comida['postre'] = c4.checkbox("🍰 Postre")
        filtros_comida['sopa'] = c5.checkbox("🥣 Sopa")
        filtros_comida['aperitivo'] = c6.checkbox("🥗 Aperitivo")

    st.subheader("🔍 Búsqueda rápida")
    c1, c2 = st.columns(2)
    texto_busqueda = c1.text_input("Nombre de la receta", placeholder="Ej: pollo, pasta, sopa...")
    pais_elegido = c2.selectbox("País de origen", paises)

    buscar = st.button("✨ Generar recomendaciones", type="primary", use_container_width=True)

if buscar:
    df_filtrado = df
    if texto_busqueda.strip():
        df_filtrado = df_filtrado[df_filtrado['name'].str.contains(texto_busqueda, case=False, na=False)]
    if pais_elegido != "Todos":
        df_filtrado = df_filtrado[df_filtrado['cuisine'].str.lower() == pais_elegido.lower()]

    categorias = [k for k, activo in filtros_comida.items() if activo]
    if categorias:
        df_filtrado = df_filtrado[df_filtrado['meal_type'].isin(categorias)]

    st.session_state.pagina_actual = 1
    st.session_state.resultado_idx = df_filtrado.index.tolist()

indices = st.session_state.get('resultado_idx')
if indices is not None:
    total = len(indices)
    if total == 0:
        st.info("No hay recetas que coincidan con esos filtros.")
    else:
        total_paginas = (total + RECETAS_POR_PAGINA - 1) // RECETAS_POR_PAGINA
        pagina = min(max(st.session_state.pagina_actual, 1), total_paginas)
        st.session_state.pagina_actual = pagina

        inicio = (pagina - 1) * RECETAS_POR_PAGINA
        filas = df.iloc[indices[inicio:inicio + RECETAS_POR_PAGINA]]

        st.subheader(f"🍽️ {total} recetas encontradas")
        st.caption(f"Página {pagina} de {total_paginas}")

        for _, row in filas.iterrows():
            with st.container(border=True):
                rating = estimar_rating(row, modelo)
                ing_raw = tuple(parse_lista(row.get('ingredients', '[]')))
                pasos_raw = tuple(parse_lista(row.get('steps', '[]')))
                nombre_es, ingredientes, pasos = traducir_receta(str(row.get('name', 'Receta')), ing_raw, pasos_raw)

                st.markdown(f"""
                <div class="badge-row">
                    <span class="badge">📍 {row.get('cuisine', 'Internacional')}</span>
                    <span class="badge">🍴 {str(row.get('meal_type', 'comida')).capitalize()}</span>
                    <span class="badge-ia">⭐ {rating:.1f} Valoración</span>
                </div>
                """, unsafe_allow_html=True)

                st.subheader(nombre_es.capitalize())

                m1, m2, m3 = st.columns(3)
                m1.metric("🔥 Calorías", f"{int(float(row.get('calories', 0)))} kcal")
                m2.metric("🥩 Proteína", f"{int(float(row.get('protein', 0)))} g")
                m3.metric("🥑 Grasas", f"{int(float(row.get('fat', 0)))} g")

                if ingredientes:
                    with st.expander(f"🥘 Ingredientes ({len(ingredientes)})"):
                        st.markdown("\n".join(f"- {i.capitalize()}" for i in ingredientes))

                if pasos:
                    with st.expander(f"👨‍🍳 Preparación ({len(pasos)} pasos)"):
                        st.markdown("\n".join(f"{n}. {p.capitalize()}" for n, p in enumerate(pasos, 1)))

        if total_paginas > 1:
            st.divider()
            p1, p2, p3 = st.columns([1, 2, 1])
            if p1.button("← Anterior", use_container_width=True, disabled=pagina <= 1):
                st.session_state.pagina_actual = pagina - 1
                st.rerun()
            p2.markdown(f"<div style='text-align:center;padding-top:8px;font-weight:600'>Página {pagina} de {total_paginas}</div>", unsafe_allow_html=True)
            if p3.button("Siguiente →", use_container_width=True, disabled=pagina >= total_paginas):
                st.session_state.pagina_actual = pagina + 1
                st.rerun()