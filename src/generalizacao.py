"""Generalização do detector de f0 (notebook 12).

1. Compensação das condições experimentais: um Ridge, treinado só com saudáveis,
   estima o log da f0 esperada a partir do SP, da tensão da bateria sob carga e/ou
   da variável C; a entrada do detector é o resíduo relativo f0 / f0_esperada - 1.
   Resíduos dos saudáveis usados no ajuste do detector são out-of-fold por registro.
2. Adaptação few-shot entre sessões: um deslocamento do resíduo estimado com 1 ou 2
   registros saudáveis da sessão de destino.
3. Detecção unilateral: só desvios num sentido contam como anomalia.
Mais: tensões e segmento estacionário de cada registro (BatteryVolt e IMUData) e
bootstrap por registro para a variabilidade entre registros.
"""
import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.anomalias import LIMITE_Z, DetectorPorSP, _escala_robusta
from src.io_utils import DATA_DIR


# ------------------------------------------------------------------ bateria e IMU
def segmento_estacionario(imu, margem=2.0, passo=0.25, frac=0.3):
    """Início e fim do motor ligado, pela energia do IMU (3 eixos) em blocos de `passo` s.

    Ligado = energia acima de `frac` x a mediana da metade mais energética dos blocos.
    O segmento estacionário exclui `margem` s depois da partida e antes da parada.
    Retorna (t_on, t_off, máscara estacionária, máscara de repouso antes da partida).
    """
    v = imu.Vib_Data - np.median(imu.Vib_Data[:, :500], axis=1, keepdims=True)
    k = np.floor(imu.t / passo).astype(int)
    n = k.max() + 1
    env = np.sqrt(np.bincount(k, (v ** 2).sum(0), n) / np.maximum(np.bincount(k, None, n), 1))
    lim = frac * np.median(env[env > np.percentile(env, 50)])
    on = np.where(env > lim)[0]
    t_on, t_off = on[0] * passo, (on[-1] + 1) * passo
    estac = (imu.t > t_on + margem) & (imu.t < t_off - margem)
    repouso = imu.t < t_on - passo
    return t_on, t_off, estac, repouso


def condicoes_registros(arquivos):
    """Uma linha por registro: tensão da bateria (em repouso e sob carga), qualidade do
    sinal de tensão e intensidade do IMU no segmento estacionário."""
    linhas = []
    for arq in arquivos:
        d = sio.loadmat(DATA_DIR / arq, squeeze_me=True, struct_as_record=False)
        imu, bat = d["IMUData"], np.asarray(d["BatteryVolt"], float)
        t_on, t_off, estac, repouso = segmento_estacionario(imu)
        b = bat[estac]
        degraus = np.diff(np.unique(bat))
        # picos isolados: amostras a mais de 0,3 V da mediana móvel de 1 s
        med = pd.Series(bat).rolling(1001, center=True, min_periods=1).median().to_numpy()
        z = imu.Vib_Data[:, estac] - imu.Vib_Data[:, estac].mean(axis=1, keepdims=True)
        linhas.append({
            "arquivo": arq, "data": d["AccData"].DATE, "dur_acc": len(d["AccData"].t) / 1e4,
            "t_on": t_on, "t_off": t_off, "dur_motor": t_off - t_on,
            "v_repouso": np.median(bat[repouso]) if repouso.sum() > 100 else np.nan,
            "v_carga": np.median(b), "v_carga_ini": np.median(b[:2000]), "v_carga_fim": np.median(b[-2000:]),
            "v_nan": int(np.isnan(bat).sum()), "v_degrau": np.median(degraus) if len(degraus) else np.nan,
            "v_frac_picos": float((np.abs(bat - med) > 0.3).mean()),
            **{f"imu_rms_{e}": float(np.sqrt((z[i] ** 2).mean())) for i, e in enumerate("xyz")},
        })
    out = pd.DataFrame(linhas)
    out["queda_carga"] = out["v_repouso"] - out["v_carga"]
    return out


# ------------------------------------------------------------------ compensação
CONFIGS = {
    "SP": ["SP"],
    "SP + tensão": ["SP", "tensao"],
    "SP + C": ["SP", "C"],
    "SP + C + tensão": ["SP", "C", "tensao"],
}
# exploratória (não pedida no protocolo): f0 proporcional à tensão, inclinação fixa em 1.
# O Ridge estima só o nível de log(f0 / V) por SP. Motivada pela proporcionalidade
# observada nos registros, inclusive defeituosos, neste notebook.
CONFIGS_EXPLORATORIAS = {"SP + tensão (inclinação 1)": ["SP", "tensao_fixa"],
                         "SP + C + tensão (inclinação 1)": ["SP", "C", "tensao_fixa"]}
TODAS = {**CONFIGS, **CONFIGS_EXPLORATORIAS}
ALPHA = 1.0   # Ridge sobre atributos padronizados; fixo, sem busca


def atributos_ridge(tab, config):
    """Matriz do Ridge. SP e C em one-hot; tensão = log da tensão sob carga do registro.

    C2 não tem saudável próprio (os C2 saudáveis eram cópias dos C1 e foram removidos),
    então, nas configurações com C, as janelas C2 ficam sem estimativa (NaN): não se
    presume a que nível de C elas equivalem.
    """
    partes = {}
    if "SP" in TODAS[config]:
        for k in (1, 2, 3):
            partes[f"SP{k}"] = (tab["SP"] == k).astype(float)
    if "C" in TODAS[config]:
        partes["C3"] = (tab["C"] == 3).astype(float)
    if "tensao" in TODAS[config]:
        partes["log_v"] = np.log(tab["v_carga"])
    X = pd.DataFrame(partes, index=tab.index)
    if "C" in TODAS[config]:
        X.loc[tab["C"] == 2, :] = np.nan
    return X


def novo_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA))


def residuo_oof(tab, config, mascara, f0):
    """Resíduo relativo f0 / f0_esperada - 1 de todas as janelas.

    O Ridge é ajustado nas janelas de `mascara` (saudáveis de treino). Janelas de
    `mascara` recebem o resíduo out-of-fold por registro (Ridge ajustado sem o
    próprio registro), para o detector não ser treinado com resíduos artificialmente
    baixos; as demais recebem o resíduo do Ridge ajustado com todos.
    f0: fundamental de cada janela (calculada com a referência dos mesmos saudáveis).
    Retorna (resíduo, Ridge com todos).
    """
    X = atributos_ridge(tab, config).to_numpy(float)
    yl = np.log(np.asarray(f0, float))
    if "tensao_fixa" in TODAS[config]:
        yl = yl - np.log(tab["v_carga"].to_numpy(float))   # alvo: log(f0 / V)
    ids = tab["id"].to_numpy()
    ok = np.isfinite(X).all(axis=1)
    res = np.full(len(tab), np.nan)
    todos = novo_ridge().fit(X[mascara], yl[mascara])
    fora = ~mascara & ok
    res[fora] = np.exp(yl[fora] - todos.predict(X[fora])) - 1
    for r in np.unique(ids[mascara]):
        m = mascara & (ids == r)
        mod = novo_ridge().fit(X[mascara & ~m], yl[mascara & ~m])
        res[m] = np.exp(yl[m] - mod.predict(X[m])) - 1
    return res, todos


def fazer_residuo(tab, config, f0_de):
    """Função para `anomalias.avaliar`: entrada do detector = resíduo out-of-fold.
    f0_de(mascara) devolve a f0 de todas as janelas com a referência dos saudáveis de `mascara`."""
    return lambda mascara: residuo_oof(tab, config, mascara, f0_de(mascara))[0][:, None]


def inclinacao(ridge, config):
    """d log f0 / d log V do Ridge (desfaz a padronização); NaN se a tensão não entra."""
    if "tensao_fixa" in TODAS[config]:
        return 1.0
    if "tensao" not in TODAS[config]:
        return np.nan
    esc, mod = ridge[0], ridge[1]
    return mod.coef_[-1] / esc.scale_[-1]


# ------------------------------------------------------------------ detector com acesso ao modelo
def ajustar_final(fazer_X, tab, treino):
    """Detector final de uma divisão (como em anomalias.avaliar) e a matriz de entrada."""
    y, sp = tab["y"].to_numpy(), tab["SP"].to_numpy()
    saud = treino & (y == 0)
    X = fazer_X(saud)
    return DetectorPorSP("One-Class SVM").fit(X[saud], sp[saud]), X, saud


# ------------------------------------------------------------------ adaptação few-shot
def few_shot(finais, tab, divs, limiares_div, calib, destino):
    """Adaptação com registros saudáveis da sessão de destino (few-shot).

    Em cada divisão, o detector é o mesmo do zero-shot (treinado só com os saudáveis
    da origem) e o limiar também. A única mudança: o resíduo das janelas da sessão de
    destino é deslocado por d = mediana(resíduo dos registros de calibração) -
    mediana(resíduo out-of-fold dos saudáveis de treino). Os registros de calibração
    saem do teste.
    finais: [ajustar_final(fazer_X, tab, treino) para cada divisão] (não dependem da calibração).
    limiares_div: limiar de cada divisão (Series indexada pela divisão).
    calib, destino: máscaras de janelas (registros de calibração; sessão de destino).
    Retorna (escore descontado zero-shot, escore descontado adaptado, deslocamento médio),
    ambos NaN fora do teste e nas janelas de calibração.
    """
    sp = tab["SP"].to_numpy()
    zero, adapt, desl = (np.full(len(tab), np.nan) for _ in range(3))
    for k, ((treino, teste), (det, X, saud)) in enumerate(zip(divs, finais)):
        m = teste & ~calib & np.isfinite(X).all(axis=1)
        d = np.median(X[calib, 0]) - np.median(X[saud, 0])
        Xa = X.copy()
        Xa[destino] -= d
        zero[m] = det.escore(X[m], sp[m]) - limiares_div[k]
        adapt[m] = det.escore(Xa[m], sp[m]) - limiares_div[k]
        desl[m] = d
    return zero, adapt, np.nanmean(desl)


# ------------------------------------------------------------------ unilateral
class DetectorUnilateral:
    """Limiar estatístico unilateral: escore = z robusto por SP no sentido da hipótese.

    sentido = "baixo": quanto mais abaixo da mediana dos saudáveis do mesmo SP, mais anômalo.
    Mediana e escala (1,4826 x MAD) vêm só dos saudáveis de treino; o limiar sai da mesma
    calibração deixando um registro saudável de fora.
    """

    def __init__(self, sentido="baixo"):
        self.sinal = -1.0 if sentido == "baixo" else 1.0

    def fit(self, X, sp):
        self.stats = {k: _escala_robusta(X[sp == k, 0]) for k in (1, 2, 3)}
        return self

    def escore(self, X, sp):
        z = np.empty(len(X))
        for k, (med, esc) in self.stats.items():
            m = sp == k
            z[m] = (X[m, 0] - med) / esc
        return self.sinal * np.clip(z, -LIMITE_Z, LIMITE_Z)


def truncar(fazer_X, tab, sentido="baixo"):
    """Entrada do One-Class SVM com escore unilateral.

    O detector é treinado com o resíduo original dos saudáveis (janelas de `mascara`); nas
    janelas pontuadas (validação e teste), o resíduo é truncado na mediana dos saudáveis
    de treino do mesmo SP. Desvios no sentido oposto à hipótese recebem o escore da mediana,
    ou seja, contam como normais. Truncar também o treino colapsaria a escala (MAD = 0).
    """
    sp = tab["SP"].to_numpy()

    def f(mascara):
        X = fazer_X(mascara).copy()
        for k in (1, 2, 3):
            med = np.median(X[mascara & (sp == k), 0])
            m = (sp == k) & ~mascara
            X[m, 0] = np.minimum(X[m, 0], med) if sentido == "baixo" else np.maximum(X[m, 0], med)
        return X
    return f


def aumentar(x, tipo, rng, snr_db=20.0, ganho=(0.8, 1.25)):
    """Uma versão aumentada da janela x que não desloca a fundamental.

    ruido      ruído branco gaussiano com SNR de `snr_db` dB
    amplitude  ganho log-uniforme em `ganho`
    fase       fases do espectro sorteadas, magnitudes mantidas
    """
    if tipo == "ruido":
        return x + rng.normal(0, x.std() * 10 ** (-snr_db / 20), len(x))
    if tipo == "amplitude":
        return x * np.exp(rng.uniform(np.log(ganho[0]), np.log(ganho[1])))
    if tipo == "fase":
        X = np.fft.rfft(x - x.mean())
        fase = rng.uniform(0, 2 * np.pi, len(X))
        fase[0] = 0.0
        return np.fft.irfft(np.abs(X) * np.exp(1j * fase), n=len(x)) + x.mean()
    raise ValueError(tipo)


# ------------------------------------------------------------------ variabilidade entre registros
def bootstrap_registros(tab, score, limiar=0.0, n=1000, seed=0):
    """Intervalo de 95% por bootstrap de registros (reamostra registros dentro de cada classe).

    Mede a variabilidade entre registros: todas as janelas de um registro entram ou saem juntas.
    Retorna dict com média, p2.5 e p97.5 da acurácia balanceada e da AUROC por janela.
    """
    score = np.asarray(score, float)
    ok = ~np.isnan(score)
    ids, y, s = tab["id"].to_numpy()[ok], tab["y"].to_numpy()[ok], score[ok]
    por_reg = {r: s[ids == r] for r in np.unique(ids)}
    regs = {c: np.unique(ids[y == c]) for c in (0, 1)}
    rng = np.random.default_rng(seed)
    acc, auc = [], []
    for _ in range(n):
        esc = {c: np.concatenate([por_reg[r] for r in rng.choice(regs[c], len(regs[c]))]) for c in (0, 1)}
        acc.append(((esc[1] >= limiar).mean() + (esc[0] < limiar).mean()) / 2)
        yy = np.r_[np.zeros(len(esc[0])), np.ones(len(esc[1]))]
        auc.append(roc_auc_score(yy, np.r_[esc[0], esc[1]]))
    q = lambda v: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5))
    (a, a_lo, a_hi), (u, u_lo, u_hi) = q(acc), q(auc)
    return {"acc_bal_boot": a, "acc_bal_ic_inf": a_lo, "acc_bal_ic_sup": a_hi,
            "auroc_boot": u, "auroc_ic_inf": u_lo, "auroc_ic_sup": u_hi}
