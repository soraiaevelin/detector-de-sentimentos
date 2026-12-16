
import streamlit as st
import cv2
import numpy as np

from deepface import DeepFace
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
from av import VideoFrame
from collections import Counter
from threading import Lock

# =====================================
# CONFIGURAÇÃO
# =====================================

st.set_page_config(
    page_title="Análise Facial com IA",
    page_icon="😊",
    layout="wide"
)

# =====================================
# MENSAGENS
# =====================================

mensagens = {
    "happy": "😊 Existem momentos tão bonitos que tudo o que podemos fazer é agradecer por estar vivendo!",
    "sad": "💙 Está tudo bem não estar bem todos os dias. Até o coração precisa de tempo para se recuperar!",
    "angry": "🧘 Vamos com calma!",
    "surprise": "😲 Parece que algo inesperado aconteceu!",
    "fear": "💪 O futuro pode assustar, mas você não precisa enfrentar todos os seus amanhãs hoje!",
    "disgust": "🤔 Parece que algo não agradou!",
    "neutral": "😐 A vida não precisa ser uma sucessão de grandes acontecimentos. Às vezes, um dia tranquilo já é uma bênção."
}

# =====================================
# PROCESSAMENTO FACIAL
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

        imagem = frame.to_ndarray(format="bgr24")

        self.contador_frames += 1

        if self.contador_frames % self.intervalo_frames == 0:

            try:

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
                    self.historico = self.historico[-300:]

            except Exception:

                with self.lock:

                    self.emocao = "Rosto não identificado"
                    self.confianca = 0.0
                    self.regiao = None

        # Recuperar informações
        with self.lock:

            emocao_atual = self.emocao
            confianca_atual = self.confianca
            regiao_atual = self.regiao

        # Desenhar rosto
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

        # Mostrar expressão
        cv2.putText(
            imagem,
            emocao_atual.upper(),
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
# CABEÇALHO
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
# CRIAR AS TRÊS COLUNAS
# =====================================

col_camera, col_mensagem, col_grafico = st.columns(
    [1.2, 1, 1],
    gap="medium"
)


# =====================================
# COLUNA 1 - CÂMERA
# =====================================

with col_camera:

    st.subheader("📷 Câmera em tempo real")

    # Webcam criada uma única vez fora do fragmento
    webrtc_ctx = webrtc_streamer(
        key="analise-facial",

        video_processor_factory=AnalisadorFacial,

        media_stream_constraints={
            "video": True,
            "audio": False
        },

        # Preservada a configuração original
        video_html_attrs={
            "width": 480,
            "height": 360,
            "controls": True
        },

        async_processing=True
    )


# =====================================
# ESPAÇOS PARA OS RESULTADOS
# =====================================

with col_mensagem:
    mensagem_area = st.empty()

with col_grafico:
    grafico_area = st.empty()


# =====================================
# ATUALIZAÇÃO DOS RESULTADOS
# =====================================

@st.fragment(run_every=1)
def atualizar_resultados():

    processador = webrtc_ctx.video_processor

    emocao = "Aguardando rosto..."
    confianca = 0.0
    historico = []

    if webrtc_ctx.state.playing and processador is not None:

        with processador.lock:

            emocao = processador.emocao
            confianca = processador.confianca
            historico = processador.historico.copy()

    # =================================
    # COLUNA 2 - MENSAGEM
    # =================================

    with mensagem_area.container():

        st.subheader("💬 Mensagem")

        if webrtc_ctx.state.playing:

            if emocao in mensagens:

                st.metric(
                    "Expressão predominante",
                    emocao.upper(),
                    f"{confianca:.1f}% de confiança"
                )

                st.info(mensagens[emocao])

            else:

                st.warning(emocao)

        else:

            st.warning(
                "Aguardando identificação de um rosto..."
            )

            st.info(
                "Clique em START para ativar a webcam."
            )

    # =================================
    # COLUNA 3 - GRÁFICO
    # =================================

    with grafico_area.container():

        st.subheader("📊 Gráfico de expressões")

        if webrtc_ctx.state.playing:

            if historico:

                contagem = Counter(historico)

                dados = {
                    expressao: contagem.get(expressao, 0)
                    for expressao in mensagens
                }

                st.bar_chart(
                    dados,
                    height=350
                )

                st.caption(
                    f"Total de análises: {len(historico)}"
                )

            else:

                st.info(
                    "Aguardando dados para gerar o gráfico."
                )

        else:

            st.info(
                "O gráfico será exibido após ativar a câmera."
            )


# =====================================
# EXECUTAR ATUALIZAÇÃO
# =====================================

atualizar_resultados()
