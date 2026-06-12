import os
import tempfile

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from pydub import AudioSegment
from scipy.spatial.distance import euclidean


# =========================
# RUTAS
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RUTA_REFERENCIA = os.path.join(BASE_DIR, "referencia")
RUTA_IMAGENES = os.path.join(BASE_DIR, "imagenes")


# =========================
# VOCABULARIO
# =========================

categorias = {
    "Animales": {
        "neko": {"jp": "ねこ", "romaji": "neko", "es": "gato", "imagen": "animales/neko.jpg"},
        "inu": {"jp": "いぬ", "romaji": "inu", "es": "perro", "imagen": "animales/inu.jpg"},
        "tori": {"jp": "とり", "romaji": "tori", "es": "pájaro", "imagen": "animales/tori.jpg"},
        "uma": {"jp": "うま", "romaji": "uma", "es": "caballo", "imagen": "animales/uma.jpg"},
        "sakana": {"jp": "さかな", "romaji": "sakana", "es": "pez", "imagen": "animales/sakana.jpg"},
        "usagi": {"jp": "うさぎ", "romaji": "usagi", "es": "conejo", "imagen": "animales/usagi.jpg"},
        "kuma": {"jp": "くま", "romaji": "kuma", "es": "oso", "imagen": "animales/kuma.jpg"},
        "zou": {"jp": "ぞう", "romaji": "zou", "es": "elefante", "imagen": "animales/zou.jpg"},
        "kitsune": {"jp": "きつね", "romaji": "kitsune", "es": "zorro", "imagen": "animales/kitsune.jpg"},
        "panda": {"jp": "パンダ", "romaji": "panda", "es": "panda", "imagen": "animales/panda.jpg"},
    },
    "Comidas": {
        "sushi": {"jp": "すし", "romaji": "sushi", "es": "sushi", "imagen": "comidas/sushi.jpg"},
        "raamen": {"jp": "ラーメン", "romaji": "raamen", "es": "ramen", "imagen": "comidas/raamen.jpg"},
        "mizu": {"jp": "みず", "romaji": "mizu", "es": "agua", "imagen": "comidas/mizu.jpg"},
        "gohan": {"jp": "ごはん", "romaji": "gohan", "es": "arroz / comida", "imagen": "comidas/gohan.jpg"},
        "niku": {"jp": "にく", "romaji": "niku", "es": "carne", "imagen": "comidas/niku.jpg"},
        "yasai": {"jp": "やさい", "romaji": "yasai", "es": "verduras", "imagen": "comidas/yasai.jpg"},
        "kudamono": {"jp": "くだもの", "romaji": "kudamono", "es": "fruta", "imagen": "comidas/kudamono.jpg"},
        "ocha": {"jp": "おちゃ", "romaji": "ocha", "es": "té", "imagen": "comidas/ocha.jpg"},
        "koohii": {"jp": "コーヒー", "romaji": "koohii", "es": "café", "imagen": "comidas/koohii.jpg"},
    },
    "Frases": {
        "konnichiwa": {"jp": "こんにちは", "romaji": "konnichiwa", "es": "hola", "imagen": "frases/konnichiwa.jpg"},
        "ohayou": {"jp": "おはよう", "romaji": "ohayou", "es": "buen día", "imagen": "frases/ohayou.jpg"},
        "ohayou_gozaimasu": {"jp": "おはようございます", "romaji": "ohayou gozaimasu", "es": "buenos días", "imagen": "frases/ohayou_gozaimasu.jpg"},
        "arigatou": {"jp": "ありがとう", "romaji": "arigatou", "es": "gracias", "imagen": "frases/arigatou.jpg"},
        "arigatou_gozaimasu": {"jp": "ありがとうございます", "romaji": "arigatou gozaimasu", "es": "muchas gracias", "imagen": "frases/arigatou_gozaimasu.jpg"},
        "sumimasen": {"jp": "すみません", "romaji": "sumimasen", "es": "disculpe", "imagen": "frases/sumimasen.jpg"},
        "sayounara": {"jp": "さようなら", "romaji": "sayounara", "es": "adiós", "imagen": "frases/sayounara.jpg"},
        "watashi_wa_emi_desu": {"jp": "わたしはエミです", "romaji": "watashi wa Emi desu", "es": "soy Emi", "imagen": "frases/watashi_wa_emi_desu.jpg"},
        "raamen_ga_suki_desu": {"jp": "ラーメンが好きです", "romaji": "raamen ga suki desu", "es": "me gusta el ramen", "imagen": "frases/raamen_ga_suki_desu.jpg"},
        "sumimasen_eki_wa_doko_desu_ka": {"jp": "すみません 駅はどこですか", "romaji": "sumimasen eki wa doko desu ka", "es": "disculpe, ¿dónde está la estación?", "imagen": "frases/sumimasen_eki_wa_doko_desu_ka.jpg"},
    },
}


# =========================
# FUNCIONES DE AUDIO
# =========================

def cargar_audio(ruta_audio, sr=16000):
    extension = os.path.splitext(ruta_audio)[1].lower()

    if extension in [".mp4", ".m4a"]:
        audio = AudioSegment.from_file(ruta_audio)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_wav:
            temp_path = temp_wav.name

        audio.export(temp_path, format="wav")
        y, sr = librosa.load(temp_path, sr=sr, mono=True)

        os.remove(temp_path)
        return y, sr

    y, sr = librosa.load(ruta_audio, sr=sr, mono=True)
    return y, sr


def vector_mfcc_promedio(ruta_audio, sr=16000):
    y, sr = cargar_audio(ruta_audio, sr)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc, axis=1)


def calcular_similitud(ruta_referencia, ruta_usuario):
    vec_ref = vector_mfcc_promedio(ruta_referencia)
    vec_user = vector_mfcc_promedio(ruta_usuario)

    distancia = euclidean(vec_ref, vec_user)
    score = 100 / (1 + distancia / 100)

    return round(score, 2), round(distancia, 2)


def clasificar_pronunciacion(score):
    if score >= 85:
        return "Excelente"
    elif score >= 70:
        return "Buena"
    elif score >= 55:
        return "Regular"
    else:
        return "Necesita mejorar"


def graficar_forma_onda(ruta_audio, titulo):
    y, sr = cargar_audio(ruta_audio)

    fig, ax = plt.subplots(figsize=(9, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title(titulo)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Amplitud")

    return fig


# =========================
# CONFIGURACIÓN STREAMLIT
# =========================

st.set_page_config(
    page_title="PronuncIA",
    page_icon="🎙️",
    layout="centered",
)

st.title("🎙️ PronuncIA")
st.subheader("Practicá japonés con análisis de pronunciación")

st.write(
    "Elegí una categoría, escuchá la pronunciación de referencia y luego "
    "subí un audio o grabá tu voz directamente desde la aplicación. "
    "El sistema comparará tu pronunciación utilizando características acústicas MFCC."
)


# =========================
# MÉTRICAS DEL PROTOTIPO
# =========================

total_palabras = sum(len(items) for items in categorias.values())

col_m1, col_m2 = st.columns(2)
with col_m1:
    st.metric("Categorías", len(categorias))
with col_m2:
    st.metric("Palabras y frases", total_palabras)


# =========================
# SELECCIÓN DE CATEGORÍA Y PALABRA
# =========================

categoria = st.selectbox(
    "Seleccioná una categoría de práctica:",
    list(categorias.keys()),
)

opcion = st.selectbox(
    "Seleccioná qué querés pronunciar:",
    list(categorias[categoria].keys()),
    format_func=lambda key: f"{categorias[categoria][key]['jp']} ({categorias[categoria][key]['romaji']})",
)

item = categorias[categoria][opcion]

ruta_ref = os.path.join(RUTA_REFERENCIA, f"{opcion}_ref.mp3")
ruta_img = os.path.join(RUTA_IMAGENES, item["imagen"])


# =========================
# TARJETA DE PALABRA
# =========================

st.markdown("### Palabra seleccionada")

col_img, col_info = st.columns([1, 2])

with col_img:
    if os.path.exists(ruta_img):
        st.image(ruta_img, width=180)
    else:
        st.info("Imagen no disponible")

with col_info:
    st.markdown(f"## {item['jp']}")
    st.markdown(f"**Romaji:** {item['romaji']}")
    st.markdown(f"**Español:** {item['es']}")

st.markdown("### Pronunciación de referencia")

if os.path.exists(ruta_ref):
    st.audio(ruta_ref)
else:
    st.error(
        f"No se encontró el audio de referencia para '{opcion}'. "
        f"Se esperaba el archivo: {opcion}_ref.mp3"
    )


# =========================
# AUDIO DEL USUARIO
# =========================

st.markdown("### Tu pronunciación")

modo_audio = st.radio(
    "Elegí cómo querés ingresar tu pronunciación:",
    ["Subir archivo", "Grabar ahora"],
    horizontal=True,
)

archivo_usuario = None

if modo_audio == "Subir archivo":
    archivo_usuario = st.file_uploader(
        "Subí tu pronunciación",
        type=["wav", "mp3", "m4a", "mp4"],
    )

elif modo_audio == "Grabar ahora":
    archivo_usuario = st.audio_input(
        "Grabá tu pronunciación desde el navegador"
    )


# =========================
# ANÁLISIS DEL AUDIO
# =========================

if archivo_usuario is not None:
    extension = ".wav"

    if hasattr(archivo_usuario, "name") and archivo_usuario.name:
        extension_detectada = os.path.splitext(archivo_usuario.name)[1]
        if extension_detectada:
            extension = extension_detectada

    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
        tmp.write(archivo_usuario.read())
        ruta_usuario = tmp.name

    st.audio(ruta_usuario)

    if os.path.exists(ruta_ref):
        score, distancia = calcular_similitud(ruta_ref, ruta_usuario)
        resultado = clasificar_pronunciacion(score)

        st.markdown("### Resultado")

        col_r1, col_r2 = st.columns(2)

        with col_r1:
            st.metric("Score de similitud", f"{score}/100")
            st.progress(int(score))

        with col_r2:
            st.metric("Distancia MFCC", distancia)

        if resultado == "Excelente":
            st.success(f"Clasificación: {resultado}")
        elif resultado == "Buena":
            st.info(f"Clasificación: {resultado}")
        elif resultado == "Regular":
            st.warning(f"Clasificación: {resultado}")
        else:
            st.error(f"Clasificación: {resultado}")

        st.caption(
            "El score se calcula comparando los vectores promedio de MFCC "
            "entre la pronunciación de referencia y la pronunciación subida o grabada por el usuario."
        )

        st.markdown("### Comparación visual")

        fig_ref = graficar_forma_onda(
            ruta_ref,
            f"Forma de onda - Referencia: {item['romaji']}",
        )
        st.pyplot(fig_ref)

        fig_user = graficar_forma_onda(
            ruta_usuario,
            "Forma de onda - Usuario",
        )
        st.pyplot(fig_user)

    os.remove(ruta_usuario)