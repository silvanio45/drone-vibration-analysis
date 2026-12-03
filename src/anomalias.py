"""Detecção de anomalias: modelos treinados só com janelas saudáveis (notebook 9).

O detector aprende como é uma janela saudável e marca como anomalia (defeituosa)
o que foge disso. Nenhum registro defeituoso é usado no treino, na normalização,
nem na escolha do limiar.

Etapas, todas ajustadas só nos saudáveis de treino de cada divisão:
  1. normalização por SP: z = (x - mediana do SP) / escala do SP (MAD robusto),
     para o detector comparar cada janela com os saudáveis do mesmo nível de velocidade;
  2. entrada = atributos normalizados, limitados a +-10 escalas, + SP one-hot.
     O limite existe por causa dos saltos do f_base: nos saudáveis de treino, até 13%
     das janelas de um SP têm o f_base no dobro ou na metade do pico (|z| de 50 ou mais), o que
     domina a variância e alarga o kernel do One-Class SVM a ponto de ele não ver
     desvios de poucos hertz. O diagnóstico usa só os saudáveis de treino;
  3. limiar calibrado por validação "deixa um registro saudável de fora": cada
     registro saudável de treino é pontuado por um detector treinado sem ele, e o
     limiar é o quantil (1 - alvo) desses escores. Assim, o alvo de falso alarme
     vale para registros saudáveis novos, e não para janelas já vistas.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

from src.ml_pipeline import FREQ, matriz

DETECTORES = {
    "One-Class SVM": {
        "colunas": ["f_base"],
        "parametros": {"kernel": "rbf", "gamma": "scale", "nu": 0.05},
    },
    "Isolation Forest": {
        "colunas": FREQ,
        "parametros": {"n_estimators": 300, "max_samples": "auto"},
    },
}
ALVO_FALSO_ALARME = 0.10   # fração de janelas saudáveis novas marcadas como anomalia
LIMITE_Z = 10.0            # |z| máximo depois da normalização por SP


def _escala_robusta(Xk):
    """Mediana e escala (1,4826 x MAD) de cada coluna, com piso de 1% da mediana
    (evita dividir por ~0 quando o atributo quase não varia)."""
    med = np.median(Xk, axis=0)
    mad = 1.4826 * np.median(np.abs(Xk - med), axis=0)
    return med, np.maximum(mad, 0.01 * np.abs(med) + 1e-9)


class DetectorPorSP:
    """Normalização robusta por SP + One-Class SVM ou Isolation Forest."""

    def __init__(self, nome, seed=0):
        self.nome = nome
        p = DETECTORES[nome]["parametros"]
        self.modelo = OneClassSVM(**p) if nome == "One-Class SVM" else IsolationForest(**p, random_state=seed)

    def _entrada(self, X, sp):
        Z = np.empty_like(X)
        for k, (med, esc) in self.stats.items():
            m = sp == k
            Z[m] = (X[m] - med) / esc
        return np.hstack([np.clip(Z, -LIMITE_Z, LIMITE_Z), np.eye(3)[sp - 1]])

    def fit(self, X, sp):
        assert set(np.unique(sp)) == {1, 2, 3}, "faltam saudáveis de algum SP no treino"
        self.stats = {k: _escala_robusta(X[sp == k]) for k in (1, 2, 3)}
        self.modelo.fit(self._entrada(X, sp))
        return self

    def escore(self, X, sp):
        """Escore de anomalia: quanto maior, mais diferente dos saudáveis de treino."""
        return -self.modelo.score_samples(self._entrada(X, sp))


def detectar(nome, tab, divs, alvo=ALVO_FALSO_ALARME, seed=0):
    """Treina o detector em cada divisão, só com os saudáveis do treino.

    Retorna (escore por janela, já descontado o limiar da divisão: > 0 = anomalia,
    NaN fora do teste; tabela de calibração por divisão).
    """
    X = matriz(tab, colunas=DETECTORES[nome]["colunas"]).drop(columns=["SP1", "SP2", "SP3"]).to_numpy(float)
    sp = tab["SP"].to_numpy()
    y = tab["y"].to_numpy()
    ids = tab["id"].to_numpy()
    escore = np.full(len(tab), np.nan)
    calib = []
    for k, (treino, teste) in enumerate(divs):
        saud = treino & (y == 0)
        # validação deixando um registro saudável de fora
        val = np.full(len(tab), np.nan)
        for r in np.unique(ids[saud]):
            fora = saud & (ids == r)
            dentro = saud & ~fora
            det = DetectorPorSP(nome, seed).fit(X[dentro], sp[dentro])
            val[fora] = det.escore(X[fora], sp[fora])
        limiar = np.quantile(val[saud], 1 - alvo)

        det = DetectorPorSP(nome, seed).fit(X[saud], sp[saud])
        escore[teste] = det.escore(X[teste], sp[teste]) - limiar
        calib.append({"divisao": k, "registros_saud_treino": len(np.unique(ids[saud])),
                      "janelas_saud_treino": int(saud.sum()), "limiar": limiar,
                      "falso_alarme_treino": float((det.escore(X[saud], sp[saud]) > limiar).mean()),
                      "falso_alarme_validacao": float((val[saud] > limiar).mean())})
    return escore, calib


# ------------------------------------------------------------------ investigações (notebook 11)
class DetectorSeparadoPorSP:
    """Um One-Class SVM por SP, cada um treinado só com os saudáveis daquele SP.

    Mesma normalização e mesmo limite de z do DetectorPorSP, sem o one-hot (cada
    modelo só vê um SP). Os escores de modelos diferentes não estão na mesma escala,
    então o limiar natural aqui é um por SP.
    """

    def __init__(self, parametros=None):
        self.parametros = parametros or DETECTORES["One-Class SVM"]["parametros"]

    def fit(self, X, sp):
        assert set(np.unique(sp)) == {1, 2, 3}, "faltam saudáveis de algum SP no treino"
        self.modelos = {}
        for k in (1, 2, 3):
            med, esc = _escala_robusta(X[sp == k])
            z = np.clip((X[sp == k] - med) / esc, -LIMITE_Z, LIMITE_Z)
            self.modelos[k] = (med, esc, OneClassSVM(**self.parametros).fit(z))
        return self

    def escore(self, X, sp):
        out = np.empty(len(X))
        for k, (med, esc, modelo) in self.modelos.items():
            m = sp == k
            if m.any():
                out[m] = -modelo.score_samples(np.clip((X[m] - med) / esc, -LIMITE_Z, LIMITE_Z))
        return out


def avaliar(fazer_X, tab, divs, separado=False, fabrica=None):
    """One-Class SVM treinado só com saudáveis, com escores de validação guardados para
    escolher o limiar depois (global ou por SP, com qualquer alvo de falso alarme).

    fazer_X(mascara) devolve a matriz de entrada de todas as janelas usando como referência
    só as janelas de `mascara` (os saudáveis usados no ajuste). Assim, atributos que dependem
    do treino, como a fundamental harmônica, são recalculados também a cada registro
    deixado de fora na validação, sem usar o registro de validação.

    fabrica: detector alternativo (objeto com fit(X, sp) e escore(X, sp)); padrão: One-Class SVM.

    Retorna dict com:
      escore     escore bruto de anomalia (NaN fora do teste)
      divisao    divisão em que cada janela foi testada (-1 fora do teste)
      validacao  DataFrame (divisao, id, SP, escore) dos saudáveis de validação
    """
    y, sp, ids = tab["y"].to_numpy(), tab["SP"].to_numpy(), tab["id"].to_numpy()
    novo = fabrica or (DetectorSeparadoPorSP if separado else (lambda: DetectorPorSP("One-Class SVM")))
    escore, divisao = np.full(len(tab), np.nan), np.full(len(tab), -1)
    val = []
    for k, (treino, teste) in enumerate(divs):
        saud = treino & (y == 0)
        for r in np.unique(ids[saud]):
            fora = saud & (ids == r)
            dentro = saud & ~fora
            X = fazer_X(dentro)
            det = novo().fit(X[dentro], sp[dentro])
            val.append(pd.DataFrame({"divisao": k, "id": r, "SP": sp[fora], "escore": det.escore(X[fora], sp[fora])}))
        X = fazer_X(saud)
        det = novo().fit(X[saud], sp[saud])
        teste = teste & np.isfinite(X).all(axis=1)   # janelas sem entrada definida ficam fora do teste
        escore[teste] = det.escore(X[teste], sp[teste])
        divisao[teste] = k
    return {"escore": escore, "divisao": divisao, "validacao": pd.concat(val, ignore_index=True)}


def limiares(validacao, alvo=ALVO_FALSO_ALARME, por_sp=False):
    """Limiar = quantil (1 - alvo) dos escores de validação, por divisão (e por SP)."""
    chave = ["divisao", "SP"] if por_sp else ["divisao"]
    return validacao.groupby(chave)["escore"].quantile(1 - alvo)


def descontar(av, tab, alvo=ALVO_FALSO_ALARME, por_sp=False):
    """Escore menos o limiar da divisão (e do SP) de cada janela: > 0 = anomalia; NaN fora do teste."""
    lim = limiares(av["validacao"], alvo, por_sp)
    teste = av["divisao"] >= 0
    chaves = (pd.MultiIndex.from_arrays([av["divisao"][teste], tab["SP"].to_numpy()[teste]]) if por_sp
              else pd.Index(av["divisao"][teste]))
    out = np.full(len(tab), np.nan)
    out[teste] = av["escore"][teste] - lim.reindex(chaves).to_numpy()
    return out


def deslocamento_otimo(y, escore_desc):
    """Melhor deslocamento c do limiar calibrado (decisão: escore - limiar > c), escolhido OLHANDO O TESTE.

    Não é um resultado válido: é o teto do que um limiar melhor poderia dar com os mesmos
    escores, para medir quanto da distância entre a AUROC e a acurácia balanceada é do limiar.
    Retorna (c, acurácia balanceada, recall da defeituosa, recall dos saudáveis).
    """
    ok = ~np.isnan(escore_desc)
    y, s = np.asarray(y)[ok], escore_desc[ok]
    melhor = (np.nan, -1, np.nan, np.nan)
    for c in np.unique(s):
        rec, rec0 = (s[y == 1] >= c).mean(), (s[y == 0] < c).mean()
        if (rec + rec0) / 2 > melhor[1]:
            melhor = (c, (rec + rec0) / 2, rec, rec0)
    return melhor
