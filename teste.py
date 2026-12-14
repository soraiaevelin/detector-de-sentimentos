
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os

from deepface import DeepFace

# Configuração da página
st.set_page_config(
    page_title="Análise Facial com IA",
    page_icon="😊",
    layout="wide"
)

# Mensagens associadas às expressões
mensagens = {
    "happy": "😊 Que bom! Continue espalhando energia positiva!",
    "sad": "💙 Está tudo bem não estar bem. Cuide de você!",
    "angry": "🧘 Respire fundo. Vamos com calma!",
    "surprise": "😲 Parece que algo inesperado aconteceu!",
    "fear": "💪 Um passo de cada vez!",
    "disgust": "🤔 Parece que algo não agradou muito!",
    "neutral": "😐 Olá! Que bom ter você por aqui!"
}

# Interface
st.title("😊 Análise de Expressões Faciais")
st.subheader("Inteligência Artificial e Visão Computacional")

st.write(
    "Envie um vídeo para identificar expressões faciais "
    "utilizando Inteligência Artificial."
)

# Upload do vídeo
arquivo = st.file_uploader(
    "Selecione um vídeo",
    type=["mp4", "avi", "mov", "mkv"]
)

# Intervalo entre análises
intervalo = st.slider(
    "Intervalo entre análises (segundos)",
    min_value=1,
    max_value=10,
    value=2
)

# Botão de análise
if arquivo is not None:

    st.video(arquivo)

    if st.button("Iniciar análise facial"):

        caminho_temporario = None
        captura = None

        try:
            # Salvar vídeo temporariamente
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as arquivo_temp:

                arquivo_temp.write(arquivo.getbuffer())
                caminho_temporario = arquivo_temp.name

            captura = cv2.VideoCapture(caminho_temporario)

            fps = captura.get(cv2.CAP_PROP_FPS)
            total_frames = int(
                captura.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if not fps or fps <= 0 or total_frames <= 0:
                st.error("Não foi possível ler o vídeo.")
                st.stop()

            duracao = total_frames / fps

            st.info(
                f"Duração do vídeo: {duracao:.1f} segundos"
            )

            # Quantidade de frames entre análises
            passo = max(1, int(fps * intervalo))

            resultados = []

            total_analises = min(
                (total_frames + passo - 1) // passo,
                300
            )

            progresso = st.progress(0)
            status = st.empty()

            frame_atual = 0
            analisados = 0

            while captura.isOpened():

                sucesso, frame = captura.read()

                if not sucesso:
                    break

                if frame_atual % passo == 0:

                    if analisados >= 300:
                        break

                    # Converter BGR para RGB
                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    try:
                        resultado = DeepFace.analyze(
                            img_path=frame_rgb,
                            actions=["emotion"],
                            enforce_detection=True,
                            detector_backend="opencv",
                            silent=True
                        )

                        if isinstance(resultado, list):
                            resultado = resultado[0]

                        emocao = resultado["dominant_emotion"]

                        confianca = resultado["emotion"][emocao]

                        resultados.append({
                            "tempo": round(frame_atual / fps, 2),
                            "expressao": emocao,
                            "confianca": round(confianca, 2)
                        })

                    except Exception:
                        # Nenhum rosto detectado neste quadro
                        pass

                    analisados += 1

                    progresso.progress(
                        min(analisados / total_analises, 1.0)
                    )

                    status.write(
                        f"Analisando quadro {analisados} "
                        f"de aproximadamente {total_analises}"
                    )

                frame_atual += 1

            captura.release()
            captura = None

            progresso.empty()
            status.empty()

            # Apresentação dos resultados
            if resultados:

                df = pd.DataFrame(resultados)

                st.success("Análise concluída!")

                st.subheader("Resultados encontrados")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                # Expressão mais frequente
                contagem = df["expressao"].value_counts()

                principal = contagem.index[0]

                st.subheader("Expressão mais frequente")

                st.metric(
                    "Expressão predominante",
                    principal.upper()
                )

                st.info(mensagens.get(principal, ""))

                # Gráfico
                st.subheader("Distribuição das expressões")

                st.bar_chart(contagem)

                # Histórico temporal
                st.subheader("Expressões ao longo do vídeo")

                st.line_chart(
                    df.set_index("tempo")["confianca"]
                )

                # Download do relatório
                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Baixar relatório CSV",
                    data=csv,
                    file_name="analise_facial.csv",
                    mime="text/csv"
                )

            else:
                st.warning(
                    "Nenhum rosto foi identificado nos quadros analisados."
                )

        except Exception as erro:
            st.error(f"Erro durante a análise: {erro}")

        finally:
            if captura is not None:
                captura.release()

import streamlit as st
import cv2
import numpy as np
import pandas as pd
import tempfile
import os

from deepface import DeepFace

# Configuração da página
st.set_page_config(
    page_title="Análise Facial com IA",
    page_icon="😊",
    layout="wide"
)

# Mensagens associadas às expressões
mensagens = {
    "happy": "😊 Que bom! Continue espalhando energia positiva!",
    "sad": "💙 Está tudo bem não estar bem. Cuide de você!",
    "angry": "🧘 Respire fundo. Vamos com calma!",
    "surprise": "😲 Parece que algo inesperado aconteceu!",
    "fear": "💪 Um passo de cada vez!",
    "disgust": "🤔 Parece que algo não agradou muito!",
    "neutral": "😐 Olá! Que bom ter você por aqui!"
}

# Interface
st.title("😊 Análise de Expressões Faciais")
st.subheader("Inteligência Artificial e Visão Computacional")

st.write(
    "Envie um vídeo para identificar expressões faciais "
    "utilizando Inteligência Artificial."
)

# Upload do vídeo
arquivo = st.file_uploader(
    "Selecione um vídeo",
    type=["mp4", "avi", "mov", "mkv"]
)

# Intervalo entre análises
intervalo = st.slider(
    "Intervalo entre análises (segundos)",
    min_value=1,
    max_value=10,
    value=2
)

# Botão de análise
if arquivo is not None:

    st.video(arquivo)

    if st.button("Iniciar análise facial"):

        caminho_temporario = None
        captura = None

        try:
            # Salvar vídeo temporariamente
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as arquivo_temp:

                arquivo_temp.write(arquivo.getbuffer())
                caminho_temporario = arquivo_temp.name

            captura = cv2.VideoCapture(caminho_temporario)

            fps = captura.get(cv2.CAP_PROP_FPS)
            total_frames = int(
                captura.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if not fps or fps <= 0 or total_frames <= 0:
                st.error("Não foi possível ler o vídeo.")
                st.stop()

            duracao = total_frames / fps

            st.info(
                f"Duração do vídeo: {duracao:.1f} segundos"
            )

            # Quantidade de frames entre análises
            passo = max(1, int(fps * intervalo))

            resultados = []

            total_analises = min(
                (total_frames + passo - 1) // passo,
                300
            )

            progresso = st.progress(0)
            status = st.empty()

            frame_atual = 0
            analisados = 0

            while captura.isOpened():

                sucesso, frame = captura.read()

                if not sucesso:
                    break

                if frame_atual % passo == 0:

                    if analisados >= 300:
                        break

                    # Converter BGR para RGB
                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    try:
                        resultado = DeepFace.analyze(
                            img_path=frame_rgb,
                            actions=["emotion"],
                            enforce_detection=True,
                            detector_backend="opencv",
                            silent=True
                        )

                        if isinstance(resultado, list):
                            resultado = resultado[0]

                        emocao = resultado["dominant_emotion"]

                        confianca = resultado["emotion"][emocao]

                        resultados.append({
                            "tempo": round(frame_atual / fps, 2),
                            "expressao": emocao,
                            "confianca": round(confianca, 2)
                        })

                    except Exception:
                        # Nenhum rosto detectado neste quadro
                        pass

                    analisados += 1

                    progresso.progress(
                        min(analisados / total_analises, 1.0)
                    )

                    status.write(
                        f"Analisando quadro {analisados} "
                        f"de aproximadamente {total_analises}"
                    )

                frame_atual += 1

            captura.release()
            captura = None

            progresso.empty()
            status.empty()

            # Apresentação dos resultados
            if resultados:

                df = pd.DataFrame(resultados)

                st.success("Análise concluída!")

                st.subheader("Resultados encontrados")

                st.dataframe(
                    df,
                    use_container_width=True
                )

                # Expressão mais frequente
                contagem = df["expressao"].value_counts()

                principal = contagem.index[0]

                st.subheader("Expressão mais frequente")

                st.metric(
                    "Expressão predominante",
                    principal.upper()
                )

                st.info(mensagens.get(principal, ""))

                # Gráfico
                st.subheader("Distribuição das expressões")

                st.bar_chart(contagem)

                # Histórico temporal
                st.subheader("Expressões ao longo do vídeo")

                st.line_chart(
                    df.set_index("tempo")["confianca"]
                )

                # Download do relatório
                csv = df.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Baixar relatório CSV",
                    data=csv,
                    file_name="analise_facial.csv",
                    mime="text/csv"
                )

            else:
                st.warning(
                    "Nenhum rosto foi identificado nos quadros analisados."
                )

        except Exception as erro:
            st.error(f"Erro durante a análise: {erro}")

        finally:
            if captura is not None:
                captura.release()

            if caminho_temporario and os.path.exists(
                caminho_temporario
            ):
                os.remove(caminho_temporario)

else:
    st.info("Aguardando o envio de um vídeo.")

            if caminho_temporario and os.path.exists(
                caminho_temporario
            ):
                os.remove(caminho_temporario)

else:
    st.info("Aguardando o envio de um vídeo.")
