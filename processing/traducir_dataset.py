import ast
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pandas as pd
from deep_translator import GoogleTranslator  # type: ignore
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MASTER_DIR = r"C:\Users\rodri\OneDrive\Documentos\MASTER USAL\02_Computacion Neuroborrosa"

FUZZY_EN_CSV = os.path.join(MASTER_DIR, "scrips", "recetas_fuzzy_internacional.csv")
RAW_EN_CSV = os.path.join(MASTER_DIR, "fuzzy", "RAW_recipes.csv")
CURRENT_APP_CSV = os.path.join(BASE_DIR, "..", "app", "recipes_internacional_es_final.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "..", "app", "recipes_internacional_es_final.csv")
CHECKPOINT_CSV = os.path.join(BASE_DIR, "progreso_traduccion.csv")
SEP = " ||| "


def traducir_bloque_masivo(textos: list[str]) -> list[str]:
    """Empaqueta múltiples textos en llamadas de ~4200 caracteres."""
    resultados = list(textos)
    grupos: list[tuple[list[int], str]] = []
    idx_actual: list[int] = []
    buf: list[str] = []
    largo = 0

    for idx, t in enumerate(textos):
        limpio = t.replace("|||", "-").strip()
        if not limpio:
            continue
        if largo + len(limpio) + len(SEP) > 4200 and idx_actual:
            grupos.append((idx_actual, SEP.join(buf)))
            idx_actual, buf, largo = [], [], 0
        idx_actual.append(idx)
        buf.append(limpio)
        largo += len(limpio) + len(SEP)

    if idx_actual:
        grupos.append((idx_actual, SEP.join(buf)))

    def traducir_grupo(grupo: tuple[list[int], str]) -> tuple[list[int], list[str]]:
        indices, payload = grupo
        for intento in range(3):
            try:
                res: str = GoogleTranslator(source="en", target="es").translate(payload)  # type: ignore
                partes = [p.strip() for p in res.split("|||")]
                if len(partes) == len(indices):
                    return indices, partes
            except Exception:
                time.sleep(1.0 * (intento + 1))

        fallback: list[str] = []
        for i in indices:
            try:
                fallback.append(str(GoogleTranslator(source="en", target="es").translate(textos[i])))  # type: ignore
            except Exception:
                fallback.append(textos[i])
        return indices, fallback

    with ThreadPoolExecutor(max_workers=4) as ex:
        for indices, partes in ex.map(traducir_grupo, grupos):
            for idx, texto_es in zip(indices, partes):
                resultados[idx] = texto_es

    return resultados


def extraer_lista(valor: Any) -> list[str]:
    if not isinstance(valor, str) or not valor.strip():
        return []
    try:
        raw = ast.literal_eval(valor)
        if isinstance(raw, list):
            return [str(x).strip() for x in cast(list[Any], raw) if str(x).strip()]
    except Exception:
        pass
    return []


def reconstruir_base_ingles() -> pd.DataFrame:
    """Combina el dataset con 20 columnas con el inglés original limpio de RAW_recipes."""
    df_base = pd.read_csv(CURRENT_APP_CSV)
    df_fuzzy_en = pd.read_csv(FUZZY_EN_CSV, usecols=["name"])
    df_raw = pd.read_csv(RAW_EN_CSV, usecols=["name", "ingredients", "steps"]).drop_duplicates(subset=["name"])

    # Restaurar los nombres originales en inglés si coinciden en longitud
    if len(df_base) == len(df_fuzzy_en):
        df_base["name_en"] = df_fuzzy_en["name"].astype(str)
    else:
        df_base["name_en"] = df_base["name"].astype(str)

    df_base["key_merge"] = df_base["name_en"].str.lower().str.strip()
    df_raw["key_merge"] = df_raw["name"].astype(str).str.lower().str.strip()
    df_raw = df_raw.drop_duplicates(subset=["key_merge"])

    mapa_ing = dict(zip(df_raw["key_merge"], df_raw["ingredients"]))
    mapa_steps = dict(zip(df_raw["key_merge"], df_raw["steps"]))

    df_base["name"] = df_base["name_en"]
    df_base["ingredients"] = df_base["key_merge"].map(mapa_ing).fillna(df_base["ingredients"])
    df_base["steps"] = df_base["key_merge"].map(mapa_steps).fillna(df_base["steps"])

    return df_base.drop(columns=["name_en", "key_merge"])


if __name__ == "__main__":
    print("Reconstruyendo dataset base limpio en inglés...")
    df = reconstruir_base_ingles()
    print(f"Total de recetas a traducir: {len(df)}")

    inicio = 0
    if os.path.exists(CHECKPOINT_CSV):
        os.remove(CHECKPOINT_CSV)

    batch_size = 200
    for i in tqdm(range(inicio, len(df), batch_size)):
        sub = df.iloc[i : i + batch_size].copy()

        nombres = [str(x) for x in sub["name"].fillna("")]
        ing_listas = [extraer_lista(x) for x in sub["ingredients"]]
        pasos_listas = [extraer_lista(x) for x in sub["steps"]]

        ing_bloques = ["\n".join(lst) for lst in ing_listas]
        pasos_bloques = ["\n".join(lst) for lst in pasos_listas]

        sub["name"] = traducir_bloque_masivo(nombres)
        ing_es = traducir_bloque_masivo(ing_bloques)
        pasos_es = traducir_bloque_masivo(pasos_bloques)

        sub["ingredients"] = [
            repr([l.strip() for l in b.split("\n") if l.strip()]) if b else "[]"
            for b in ing_es
        ]
        sub["steps"] = [
            repr([l.strip() for l in b.split("\n") if l.strip()]) if b else "[]"
            for b in pasos_es
        ]

        sub.to_csv(
            CHECKPOINT_CSV,
            mode="a",
            header=not os.path.exists(CHECKPOINT_CSV),
            index=False,
        )

    os.replace(CHECKPOINT_CSV, OUTPUT_CSV)
    print(f"¡Traducción 100% completada y guardada en {OUTPUT_CSV}!")