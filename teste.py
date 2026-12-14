import streamlit as st
import cv2
import numpy as np
import time

from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from av import VideoFrame
from collections import Counter
from threading import Lock

# =====================================
# CONFIGURAÇÃO DA PÁGINA
# =====================================

st.set_page_config(
    page_title="Análise Facial com IA",
    page_icon="😊",
    layout="wide"
)

# =====================================
# MENSAGENS DAS EXPRESSÕES
# =====================================

mensagens = {
    "happy": "😊 Que bom! Continue espalhando energia positiva!",
    "sad": "💙 Está tudo bem não estar bem. Cuide de você!",
    "angry": "🧘 Vamos com calma!",
    "surprise": "😲 Parece que algo inesperado aconteceu!",
    "fear": "💪 Um passo de cada vez!",
    "disgust": "🤔 Parece que algo não agradou!",
    "neutral": "😐 Expressão classificada como neutra."
}

# =====================================
# PROCESSAMENTO DA WEBCAM
# =====================================

class AnalisadorFacial(VideoProcessorBase):

    def __init__(self):
        self.contador_frames = 0
        self.intervalo_frames = 15

        self.emocao = "Aguardando rosto..."
        self.confianca = 0.0
        self.regiao = None

        self.historico = []
        self.lock = Lock()

    def recv(self, frame):

        # Converter quadro da webcam
        imagem = frame.to_ndarray(format="bgr24")

        self.contador_frames += 1

        # Analisar a cada 15 quadros
        if self.contador_frames % self.intervalo_frames == 0:

            try:
                # Converter BGR para RGB
                imagem_rgb = cv2.cvtColor(
                    imagem,
                    cv2.COLOR_BGR2RGB
                )

                resultado = DeepFace.analyze(
                    img_path=imagem_rgb,
                    actions=["emotion"],
                    enforce_detection=True,
                    detector_backend="opencv",
                    silent=True
                )

                if isinstance(resultado, list):
                    resultado = resultado[0]

                emocao = resultado["dominant_emotion"]

                confianca = resultado["emotion"][emocao]

                regiao = resultado.get("region", {})

                with self.lock:
                    self.emocao = emocao
                    self.confianca = confianca
                    self.regiao = regiao

                    self.historico.append(emocao)

                    # Limitar histórico para evitar crescimento excessivo
                    self.historico = self.historico[-300:]

            except Exception:

                with self.lock:
                    self.emocao = "Rosto não identificado"
                    self.confianca = 0.0
                    self.regiao = None

        # Recuperar os resultados
        with self.lock:
            emocao_atual = self.emocao
            confianca_atual = self.confianca
            regiao_atual = self.regiao

        # Desenhar retângulo no rosto
        if isinstance(regiao_atual, dict) and regiao_atual:

            x = regiao_atual.get("x", 0)
            y = regiao_atual.get("y", 0)
            w = regiao_atual.get("w", 0)
            h = regiao_atual.get("h", 0)

            if w > 0 and h > 0:
                cv2.rectangle(
                    imagem,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

        # Exibir expressão na imagem
        texto = emocao_atual.upper()

        cv2.putText(
            imagem,
            texto,
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            imagem,
            f"Confianca: {confianca_atual:.1f}%",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        return VideoFrame.from_ndarray(
            imagem,
            format="bgr24"
        )

# =====================================
# INTERFACE STREAMLIT
# =====================================

st.title("😊 Análise de Expressões Faciais")

st.subheader(
    "Inteligência Artificial e Visão Computacional"
)

st.write(
    "Utilize sua webcam para realizar uma análise "
    "experimental de expressões faciais em tempo real."
)

st.info(
    "A análise é uma estimativa computacional baseada "
    "na imagem, não uma confirmação do sentimento real da pessoa."
)

# =====================================
# WEBCAM
# =====================================

st.subheader("📷 Câmera em tempo real")

webrtc_ctx = webrtc_streamer(
    key="analise-facial",
    video_processor_factory=AnalisadorFacial,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    video_html_attrs={
        "width": 480,
        "height":360,
        "controls":True,

    },
    async_processing=True
)

# =====================================
# RESULTADOS
# =====================================

@st.fragment(run_every=1)
def mostrar_resultados():
    if webrtc_ctx.state.playing:
        processador = webrtc_ctx.video_processor

        if processador is None:
            return

        with processador.lock:
            emocao = processador.emocao
            confianca = processador.confianca
            historico = processador.historico.copy()

        st.success("Webcam ativada!")
        st.subheader("Expressão identificada")

        if emocao in mensagens:
            st.metric(
                "Expressão predominante",
                emocao.upper(),
                f"{confianca:.1f}% de confiança"
            )

            # Exibir frase correspondente
            st.info(mensagens[emocao])

        # Histórico das expressões
        if historico:
            st.subheader("Distribuição das expressões")
            contagem = Counter(historico)
            st.bar_chart(contagem)

    else:
        st.warning("Aguardando identificação de um rosto...")
        st.info("Clique em START para ativar a webcam.")


mostrar_resultados()
