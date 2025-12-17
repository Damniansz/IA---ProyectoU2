import streamlit as st
import pandas as pd
import joblib

# ============================
# Cargar modelo, encoder y scaler
# ============================
modelo = joblib.load("modelo_cancer.pkl")
le = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")

# Columnas usadas en el modelo
FEATURES = [
    "radius_mean",
    "texture_mean",
    "perimeter_mean",
    "area_mean",
    "smoothness_mean",
    "compactness_mean",
    "symmetry_mean",
    "fractal_dimension",
]

# ============================
# Interfaz
# ============================
st.set_page_config(
    page_title="Detección de tumores benignos o malignos de cáncer de mama",
    layout="centered"
)

st.title("Detección de tumores benignos o malignos de cáncer de mama")
st.write("Ingrese los valores obtenidos del análisis clínico del tumor:")

# ============================
# Inputs del usuario
# ============================
radius = st.number_input("Radius Mean", 0.0, 50.0, 14.0)
texture = st.number_input("Texture Mean", 0.0, 50.0, 20.0)
perimeter = st.number_input("Perimeter Mean", 0.0, 200.0, 90.0)
area = st.number_input("Area Mean", 0.0, 10000.0, 700.0)
smoothness = st.number_input("Smoothness Mean", 0.0, 1.0, 0.12)
compactness = st.number_input("Compactness Mean", 0.0, 1.0, 0.25)
symmetry = st.number_input("Symmetry Mean", 0.0, 1.0, 0.18)
fractal = st.number_input("Fractal Dimension", 0.0, 1.0, 0.06)

# Crear DataFrame
input_data = pd.DataFrame([[
    radius,
    texture,
    perimeter,
    area,
    smoothness,
    compactness,
    symmetry,
    fractal
]], columns=FEATURES)

# ============================
# Botón de predicción
# ============================
if st.button(" Predecir diagnóstico"):

    #  ESCALADO CORRECTO
    input_scaled = scaler.transform(input_data.values)

    # Predicción
    pred = modelo.predict(input_scaled)[0]
    proba = modelo.predict_proba(input_scaled)[0]
    prob_maligno = proba[1]

    st.subheader(" Resultado del Diagnóstico")

    # ============================
    # Clasificación de riesgo
    # ============================
    if prob_maligno >= 0.75:
        riesgo = "🔴 ALTO"
    elif prob_maligno >= 0.40:
        riesgo = "🟡 MEDIO"
    else:
        riesgo = "🟢 BAJO"

    # ============================
    # Resultado + recomendación clínica
    # ============================
    if pred == 1:
        st.error(f"""
        **Diagnóstico estimado: MALIGNO**  
        **Probabilidad de malignidad:** {prob_maligno*100:.2f}%  
        **Nivel de riesgo:** {riesgo}

         **Recomendaciones clínicas:**
        - Consulta inmediata con un oncólogo
        - Realizar biopsia
        - Seguimiento médico especializado
        """)
    else:
        st.success(f"""
        **Diagnóstico estimado: BENIGNO**  
        **Probabilidad de malignidad:** {prob_maligno*100:.2f}%  
        **Nivel de riesgo:** {riesgo}

         **Recomendaciones clínicas:**
        - Controles médicos periódicos
        - Seguimiento anual
        - Mantener hábitos saludables
        """)

    # ============================
    # Visualización del riesgo
    # ============================
    st.subheader(" Representación visual del riesgo")

    riesgo_df = pd.DataFrame({
        "Diagnóstico": ["Benigno", "Maligno"],
        "Probabilidad": [1 - prob_maligno, prob_maligno]
    })

    st.bar_chart(riesgo_df.set_index("Diagnóstico"))

    # ============================
    # Explicación del modelo
    # ============================
    st.subheader(" ¿Por qué dio este resultado?")

    st.write("""
    La decisión se basa en la **relación conjunta** entre tamaño, forma, textura y complejidad del tumor.
    """)
    
    st.write(" **Valores ingresados por el usuario:**")
    
    # Visualización de valores ingresados
    valores_df = pd.DataFrame({
        "Característica": FEATURES,
        "Valor": input_data.values[0]
    })
    
    st.bar_chart(valores_df.set_index("Característica"))

    # ============================
    # Explicación de variables
    # ============================
    st.subheader(" Explicación de las variables utilizadas")

    explicaciones = {
        "radius_mean": " **Radio promedio**: tamaño del tumor. Tumores malignos suelen ser más grandes.",
        "texture_mean": " **Textura promedio**: irregularidad de la superficie del tumor.",
        "perimeter_mean": " **Perímetro promedio**: longitud del borde del tumor.",
        "area_mean": " **Área promedio**: espacio total ocupado por el tumor.",
        "smoothness_mean": " **Suavidad promedio**: qué tan liso o irregular es el borde.",
        "compactness_mean": " **Compacidad promedio**: qué tan densa o deformada es la forma.",
        "symmetry_mean": " **Simetría promedio**: tumores benignos suelen ser más simétricos.",
        "fractal_dimension": " **Dimensión fractal**: complejidad del borde del tumor."
    }

    for var in FEATURES:
        st.markdown(f"- {explicaciones[var]}")
