import time
import threading
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import tkinter as tk
from tkinter import ttk

# ================= CONFIG =================

CAPTURE_INTERVAL = 15  # segundos
CSV_FILE = "historico_roleta.csv"

ROULETTE_URL = "https://csgoempire.com/roulette"

# Seletor do elemento da roleta (ajustar conforme o site alvo)
ROULETTE_SELECTOR = "canvas"

# Seletor do histórico (ajustar conforme o site alvo)
HISTORY_ITEM_SELECTOR = ".roulette-history-item"

LAG_FEATURES = 8
MIN_SAMPLES = 60


@dataclass
class Stats:
    acertos: int = 0
    erros: int = 0

    @property
    def total(self) -> int:
        return self.acertos + self.erros

    @property
    def precisao(self) -> float:
        if self.total == 0:
            return 0.0
        return (self.acertos / self.total) * 100


running = False
paused = False

stats = Stats()
modelo = RandomForestClassifier(n_estimators=200, random_state=42)


# ================= SELENIUM =================


def iniciar_driver() -> webdriver.Chrome:
    options = webdriver.ChromeOptions()
    options.add_argument("--disable-infobars")
    options.add_argument("--start-maximized")
    return webdriver.Chrome(options=options)


def aguardar_elemento(driver: webdriver.Chrome, selector: str):
    return WebDriverWait(driver, 30).until(
        EC.visibility_of_element_located((By.CSS_SELECTOR, selector))
    )


# ================= CAPTURA =================


def capturar_elemento(driver: webdriver.Chrome, selector: str) -> np.ndarray:
    elemento = aguardar_elemento(driver, selector)
    png = elemento.screenshot_as_png
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)


# ================= SCRAPING =================


def extrair_numero(texto: str) -> int | None:
    texto = texto.strip()
    if not texto:
        return None
    try:
        return int(texto)
    except ValueError:
        return None


def obter_historico(driver: webdriver.Chrome, selector: str) -> list[int]:
    elementos = driver.find_elements(By.CSS_SELECTOR, selector)
    historico = []
    for elemento in elementos:
        numero = extrair_numero(elemento.text)
        if numero is not None:
            historico.append(numero)
    return historico


# ================= ML =================


def construir_dataset(historico: list[int]) -> pd.DataFrame:
    linhas = []
    for i in range(LAG_FEATURES, len(historico)):
        janela = historico[i - LAG_FEATURES:i]
        alvo = historico[i] % 3
        linha = {f"lag_{idx}": valor for idx, valor in enumerate(janela, start=1)}
        linha["resultado"] = alvo
        linhas.append(linha)
    return pd.DataFrame(linhas)


def treinar_modelo(df: pd.DataFrame) -> tuple[RandomForestClassifier, float] | None:
    if len(df) < MIN_SAMPLES:
        return None

    X = df.drop(columns=["resultado"])
    y = df["resultado"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    modelo.fit(X_train, y_train)
    previsoes = modelo.predict(X_test)
    acuracia = accuracy_score(y_test, previsoes)
    return modelo, acuracia


def prever_proximo(historico: list[int]) -> int | None:
    if len(historico) < LAG_FEATURES:
        return None
    janela = historico[-LAG_FEATURES:]
    features = np.array(janela, dtype=float).reshape(1, -1)
    return int(modelo.predict(features)[0])


# ================= LOOP PRINCIPAL =================


def loop(driver: webdriver.Chrome):
    global running, paused

    while running:
        if paused:
            time.sleep(1)
            continue

        try:
            _ = capturar_elemento(driver, ROULETTE_SELECTOR)
            historico = obter_historico(driver, HISTORY_ITEM_SELECTOR)
        except Exception:
            time.sleep(CAPTURE_INTERVAL)
            continue

        if len(historico) < LAG_FEATURES + 1:
            time.sleep(CAPTURE_INTERVAL)
            continue

        df = construir_dataset(historico)
        treino = treinar_modelo(df)
        if treino is not None:
            _, acuracia = treino
            lbl_modelo.config(text=f"Modelo: treinado (acc {acuracia:.2%})")
        else:
            lbl_modelo.config(text="Modelo: aguardando dados")

        previsao = prever_proximo(historico)
        resultado_real = historico[-1] % 3

        if previsao is not None:
            if previsao == resultado_real:
                stats.acertos += 1
            else:
                stats.erros += 1

        pd.DataFrame(historico, columns=["numero"]).to_csv(CSV_FILE, index=False)
        atualizar_ui()
        time.sleep(CAPTURE_INTERVAL)


# ================= UI =================

root = tk.Tk()
root.title("AI Roleta - Monitor")

lbl_status = ttk.Label(root, text="Status: Parado")
lbl_status.pack()

lbl_stats = ttk.Label(root, text="Acertos: 0 | Erros: 0 | Precisão: 0%")
lbl_stats.pack()

lbl_modelo = ttk.Label(root, text="Modelo: aguardando dados")
lbl_modelo.pack()


def iniciar():
    global running
    if running:
        return
    running = True
    lbl_status.config(text="Status: Rodando")
    threading.Thread(target=loop, args=(driver,), daemon=True).start()


def pausar():
    global paused
    paused = not paused
    lbl_status.config(text="Status: Pausado" if paused else "Status: Rodando")


def parar():
    global running
    running = False
    lbl_status.config(text="Status: Parado")


def atualizar_ui():
    lbl_stats.config(
        text=(
            f"Acertos: {stats.acertos} | Erros: {stats.erros} | "
            f"Precisão: {stats.precisao:.2f}%"
        )
    )


ttk.Button(root, text="▶ Iniciar", command=iniciar).pack()
ttk.Button(root, text="⏸ Pausar", command=pausar).pack()
ttk.Button(root, text="⏹ Parar", command=parar).pack()


# ================= MAIN =================

driver = iniciar_driver()
driver.get(ROULETTE_URL)

root.mainloop()
