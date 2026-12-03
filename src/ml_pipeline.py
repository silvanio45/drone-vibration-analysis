"""Classificação saudável x defeituosa (seção 3.5).

Partes comuns a todos os experimentos (Random Forest, MLP, CNN e detectores de
anomalia): tabela de características por janela, divisões treino/teste por
registro (validação cruzada e entre meses), métricas e gráficos.
Classe positiva: defeituosa (y = 1).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from src.freq_features import FS, espectro, pico_de_base
from src.io_utils import ROOT, ler_acc

PROC = ROOT / "data" / "processed"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"
TREINO = ROOT / "results" / "treino"   # dados brutos do treino: probabilidades, históricos, curvas
TREINO.mkdir(parents=True, exist_ok=True)

# Conjuntos definidos na comparação entre domínios (relatório parcial, seção 5):
# no tempo, RMS resume desvio/potência/picos e o fator de crista descreve a forma;
# na frequência, as oito espectrais, com f_base no lugar de f_dom (notebook 6).
# A média fica de fora por acompanhar a data de gravação.
TEMPO = ["rms", "crista"]
FREQ = ["f_base", "mag_pico", "pot_10_45", "pot_45_150", "pot_150_600",
        "pot_600_5000", "centroide", "entropia"]
CONJUNTOS = {"A": TEMPO, "B": FREQ, "C": TEMPO + FREQ}
NOMES = {"A": "A: tempo", "B": "B: frequência", "C": "C: combinado"}

# medidas de intensidade variam em ordens de grandeza entre SP: entram em log10
LOG = ["rms", "mag_pico", "pot_10_45", "pot_45_150", "pot_150_600", "pot_600_5000"]
# o SP (condição de operação) entra nos três conjuntos, em codificação one-hot
COLS_SP = ["SP1", "SP2", "SP3"]

# cenários de avaliação (notebooks 9 e 10)
CENARIOS = {
    "cv": "Validação cruzada (saudáveis dos dois meses no treino e no teste)",
    "nov_set": "Saudáveis de novembro no treino, de setembro no teste",
    "set_nov": "Saudáveis de setembro no treino, de novembro no teste",
}


# ------------------------------------------------------------------ tabela
def f_base_por_janela(janelas):
    """f_base de cada janela, na ordem de janelas.csv (relê os .mat).

    Só depende do espectro da própria janela, com parâmetros fixos
    (faixa de 30 a 200 Hz, limiar de 30%, tolerância de 2 Hz).
    """
    assert janelas.index.equals(pd.RangeIndex(len(janelas)))
    out = np.empty(len(janelas))
    for arquivo, g in janelas.groupby("arquivo", sort=False):
        x = ler_acc(arquivo).astype(float)
        W = np.array([x[i:j] for i, j in zip(g["ini"], g["fim"])])
        f, mag = espectro(W, FS)
        faixa = (f >= 20) & (f <= 450)  # mesma faixa guardada no notebook 6
        out[g.index] = pico_de_base(f[faixa], mag[:, faixa])[1]
    return out


def atribuir_folds(tab, n_folds=5, seed=0):
    """Fold de teste de cada janela, sorteado por registro (id).

    Todas as janelas de um registro caem no mesmo fold, então nunca há janelas
    do mesmo registro no treino e no teste. O sorteio é estratificado por
    condição e SP, para cada fold ter saudáveis dos três SP.
    """
    reg = tab.groupby("id")[["y", "SP"]].first()
    estrato = reg["y"] * 10 + reg["SP"]
    fold = pd.Series(-1, index=reg.index)
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=seed)
    for k, (_, teste) in enumerate(skf.split(reg, estrato)):
        fold.iloc[teste] = k
    return tab["id"].map(fold).to_numpy()


def montar_tabela(n_folds=5, seed=0):
    """Tabela da seção 3.5.1: uma linha por janela, características, rótulo e id."""
    janelas = pd.read_csv(PROC / "janelas.csv")
    tempo = pd.read_csv(PROC / "features_tempo.csv")
    freq = pd.read_csv(PROC / "features_freq.csv")
    chave = ["arquivo", "jan"]
    assert (tempo[chave].values == freq[chave].values).all()
    assert (tempo[chave].values == janelas[chave].values).all()

    tab = tempo.copy()
    for c in freq.columns:
        if c not in tab.columns:
            tab[c] = freq[c]
    tab["f_base"] = f_base_por_janela(janelas)
    tab["y"] = (tab["rotulo"] == "defeituoso").astype(int)
    # mês de gravação (AccData.DATE), calculado no notebook 6
    mes = pd.read_csv(TAB / "picos_sp_registros.csv").set_index("arquivo")["mes"]
    tab["mes"] = tab["arquivo"].map(mes)
    assert tab["mes"].notna().all()
    tab["fold"] = atribuir_folds(tab, n_folds, seed)
    return tab


def matriz(tab, conjunto=None, colunas=None):
    """Matriz de atributos do conjunto A, B ou C, ou de uma lista de colunas
    (log10 nas intensidades + SP one-hot)."""
    X = tab[colunas if colunas is not None else CONJUNTOS[conjunto]].copy()
    for c in X.columns.intersection(LOG):
        X[c] = np.log10(X[c])
    for k in (1, 2, 3):
        X[f"SP{k}"] = (tab["SP"] == k).astype(float)
    return X


# ------------------------------------------------------------------ divisões
def divisoes(tab, cenario="cv"):
    """Lista de (treino, teste), máscaras booleanas por janela, uma por fold.

    cv       treino = registros fora do fold k; teste = registros do fold k.
    nov_set  treino = defeituosos fora do fold k + TODOS os saudáveis de novembro;
             teste  = defeituosos do fold k + saudáveis de setembro do fold k.
    set_nov  o mesmo, trocando os meses.

    Todos os defeituosos são de setembro, então os cenários entre meses mudam só a
    sessão dos saudáveis. Os defeituosos continuam divididos pelos mesmos folds,
    e nenhum registro aparece no treino e no teste da mesma divisão.
    """
    folds = tab["fold"].to_numpy()
    saud = (tab["y"] == 0).to_numpy()
    mes = tab["mes"].to_numpy()
    out = []
    for k in np.unique(folds):
        no_k = folds == k
        if cenario == "cv":
            treino, teste = ~no_k, no_k
        else:
            m_tr, m_te = {"nov_set": ("novembro", "setembro"), "set_nov": ("setembro", "novembro")}[cenario]
            treino = (~no_k & ~saud) | (saud & (mes == m_tr))
            teste = no_k & (~saud | (mes == m_te))
        assert not (treino & teste).any()
        out.append((treino, teste))
    return out


def _como_divisoes(folds):
    if isinstance(folds, list):
        return folds
    folds = np.asarray(folds)
    return [(folds != k, folds == k) for k in np.unique(folds)]


def cobertura(tab, cenario):
    """Registros (e janelas) de cada classe, mês e SP no treino e no teste do cenário,
    somando os folds (no teste cada registro aparece uma vez)."""
    linhas = []
    for k, (treino, teste) in enumerate(divisoes(tab, cenario)):
        for papel, m in (("treino", treino), ("teste", teste)):
            g = tab[m].groupby(["rotulo", "mes", "SP"])
            for (rot, mes, sp), sub in g:
                linhas.append({"fold": k, "papel": papel, "rotulo": rot, "mes": mes, "SP": sp,
                               "registros": sub["id"].nunique(), "janelas": len(sub)})
    return pd.DataFrame(linhas)


# ------------------------------------------------------------------ treino e avaliação
def selecionar_atributos(tab, treino, candidatos, k=1):
    """Ordena atributos usando só os registros de treino.

    Para cada atributo e cada SP, calcula a AUC sobre a mediana de cada registro de
    treino (saudável x defeituoso). Nota = menor |AUC - 0,5| x 2 entre os três SP,
    e zero se o sentido da diferença muda entre SP. Premia atributos que separam
    as condições no mesmo sentido em todos os níveis de velocidade.
    Retorna (os k melhores, tabela com as notas).
    """
    reg = tab[treino].groupby("id").agg({**{c: "median" for c in candidatos}, "y": "first", "SP": "first"})
    linhas = []
    for c in candidatos:
        aucs = [roc_auc_score(g["y"], g[c]) for _, g in reg.groupby("SP")]
        mesmo_sentido = all(a > 0.5 for a in aucs) or all(a < 0.5 for a in aucs)
        linhas.append({"atributo": c, **{f"auc_SP{i + 1}": a for i, a in enumerate(aucs)},
                       "nota": 2 * min(abs(a - 0.5) for a in aucs) if mesmo_sentido else 0.0})
    notas = pd.DataFrame(linhas).sort_values("nota", ascending=False).reset_index(drop=True)
    return notas["atributo"].head(k).tolist(), notas


def pesos_balanceados(y):
    """Peso n / (2 n_classe): as duas classes pesam o mesmo no treino."""
    n = np.bincount(y, minlength=2)
    return (len(y) / (2 * n))[y]


def validacao_cruzada(fabrica, X, y, folds, chave_peso="sample_weight"):
    """Treina um modelo novo por divisão e prevê o teste dela.

    folds: vetor de folds (validação cruzada) ou lista de (treino, teste) de `divisoes`.
    Retorna a probabilidade de 'defeituosa' de cada janela (NaN nas janelas que
    não estão em nenhum teste) e a lista de modelos treinados (um por divisão).
    Padronizações dentro do modelo (Pipeline) são ajustadas só no treino.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    proba = np.full(len(y), np.nan)
    modelos = []
    for treino, teste in _como_divisoes(folds):
        modelo = fabrica()
        modelo.fit(X[treino], y[treino], **{chave_peso: pesos_balanceados(y[treino])})
        proba[teste] = modelo.predict_proba(X[teste])[:, 1]
        modelos.append(modelo)
    return proba, modelos


def metricas(y, yhat):
    """Métricas exigidas (classe positiva = defeituosa) e as da classe saudável."""
    return {
        "acuracia": accuracy_score(y, yhat),
        "precisao": precision_score(y, yhat, pos_label=1, zero_division=0),
        "recall": recall_score(y, yhat, pos_label=1, zero_division=0),
        "f1": f1_score(y, yhat, pos_label=1, zero_division=0),
        "recall_saudavel": recall_score(y, yhat, pos_label=0, zero_division=0) if (y == 0).any() else np.nan,
        "acuracia_balanceada": balanced_accuracy_score(y, yhat) if len(np.unique(y)) == 2 else np.nan,
    }


def _auc(y, s, fun):
    return fun(y, s) if len(np.unique(y)) == 2 else np.nan


def resumo(tab, score, limiar=0.5):
    """Métricas por janela (folds somados) e verificações complementares.

    score: probabilidade de 'defeituosa' (limiar 0,5) ou escore de anomalia
    (limiar 0). Janelas com score NaN (fora do teste) são ignoradas.

    auroc, auprc            área sob as curvas ROC e precisão-recall (positiva = defeituosa)
    acc_bal_dp_folds        desvio padrão da acurácia balanceada entre os folds
    acc_bal_registro        por registro (voto da maioria das janelas)
    auroc_registro          por registro (mediana do score das janelas)
    acc_bal_setembro        só registros gravados em setembro (todos os defeituosos e 6 saudáveis)
    recall_saudavel_set/nov recall da classe saudável separado pelo mês de gravação
    """
    score = np.asarray(score, dtype=float)
    ok = ~np.isnan(score)
    t, s = tab[ok], score[ok]
    y = t["y"].to_numpy()
    yhat = (s >= limiar).astype(int)
    r = metricas(y, yhat)
    r["auroc"] = _auc(y, s, roc_auc_score)
    r["auprc"] = _auc(y, s, average_precision_score)

    folds = t["fold"].to_numpy()
    accs = [balanced_accuracy_score(y[folds == k], yhat[folds == k])
            for k in np.unique(folds) if len(np.unique(y[folds == k])) == 2]
    r["acc_bal_dp_folds"] = np.std(accs) if accs else np.nan

    reg = pd.DataFrame({"id": t["id"].to_numpy(), "y": y, "yhat": yhat, "s": s}).groupby("id")
    reg = reg.agg(y=("y", "first"), voto=("yhat", "mean"), s=("s", "median"))
    r["acc_bal_registro"] = (balanced_accuracy_score(reg["y"], (reg["voto"] > 0.5).astype(int))
                             if reg["y"].nunique() == 2 else np.nan)
    r["auroc_registro"] = _auc(reg["y"], reg["s"], roc_auc_score)

    setembro = (t["mes"] == "setembro").to_numpy()
    saudavel = y == 0
    r["acc_bal_setembro"] = (balanced_accuracy_score(y[setembro], yhat[setembro])
                             if len(np.unique(y[setembro])) == 2 else np.nan)
    r["recall_saudavel_set"] = (yhat[saudavel & setembro] == 0).mean() if (saudavel & setembro).any() else np.nan
    r["recall_saudavel_nov"] = (yhat[saudavel & ~setembro] == 0).mean() if (saudavel & ~setembro).any() else np.nan
    r["janelas_teste"] = int(ok.sum())
    r["saudaveis_teste"] = int(saudavel.sum())
    return r


def por_grupo(tab, score, col, limiar=0.5):
    """Métricas separadas por uma coluna (SP, mes, fold, C...), só nas janelas testadas."""
    score = np.asarray(score, dtype=float)
    ok = ~np.isnan(score)
    linhas = []
    for valor, idx in tab[ok].groupby(col).groups.items():
        pos = tab.index.get_indexer(idx)
        y = tab["y"].to_numpy()[pos]
        s = score[pos]
        yhat = (s >= limiar).astype(int)
        linhas.append({col: valor, "janelas_saud": int((y == 0).sum()), "janelas_def": int((y == 1).sum()),
                       "registros": tab.loc[idx, "id"].nunique(),
                       **metricas(y, yhat), "auroc": _auc(y, s, roc_auc_score)})
    return pd.DataFrame(linhas).set_index(col)


def por_registro(tab, score, limiar=0.5):
    """Uma linha por registro testado: fração de janelas previstas como defeituosas,
    score mediano e a decisão por voto da maioria."""
    score = np.asarray(score, dtype=float)
    ok = ~np.isnan(score)
    t = tab[ok].assign(score=score[ok], prev=(score[ok] >= limiar).astype(int))
    reg = t.groupby("arquivo").agg(rotulo=("rotulo", "first"), F=("F", "first"), SV=("SV", "first"),
                                   SP=("SP", "first"), C=("C", "first"), mes=("mes", "first"),
                                   fold=("fold", "first"), janelas=("y", "size"),
                                   frac_prevista_defeituosa=("prev", "mean"), score_mediano=("score", "median"))
    reg["previsto"] = np.where(reg["frac_prevista_defeituosa"] > 0.5, "defeituoso", "saudavel")
    reg["acerto"] = reg["previsto"] == reg["rotulo"]
    return reg


# ------------------------------------------------------------------ gráficos
# escala sequencial de um só tom (azul), do quase branco ao escuro
AZUIS = LinearSegmentedColormap.from_list(
    "azuis", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"]
)
CATEGORICAS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
CORES_CONJ = {"A": CATEGORICAS[0], "B": CATEGORICAS[1], "C": CATEGORICAS[2]}
TEXTO, TEXTO_2 = "#191919", "#666666"


def _limpar(ax, grade="y"):
    ax.tick_params(length=0)
    if grade:
        ax.grid(axis=grade, alpha=0.25)
        ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_matrizes(tab, probas, titulo, caminho=None, limiar=0.5):
    """Uma matriz de confusão por modelo.

    Cor = porcentagem da linha (classe real), para a classe saudável, minoritária,
    ficar visível; texto = contagem de janelas e porcentagem.
    """
    y_all = tab["y"].to_numpy()
    fig, eixos = plt.subplots(1, len(probas), figsize=(4.0 * len(probas), 3.8), layout="constrained")
    for ax, (nome, proba) in zip(np.atleast_1d(eixos), probas.items()):
        proba = np.asarray(proba, dtype=float)
        ok = ~np.isnan(proba)
        cm = confusion_matrix(y_all[ok], (proba[ok] >= limiar).astype(int), labels=[0, 1])
        pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(pct, cmap=AZUIS, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n{100 * pct[i, j]:.1f}%", ha="center", va="center",
                        fontsize=11, color="white" if pct[i, j] > 0.55 else TEXTO)
        rot = ["saudável", "defeituosa"]
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=rot, yticklabels=rot,
               xlabel="Classe prevista", ylabel="Classe real", title=NOMES.get(nome, nome))
        ax.set_xticks([0.5], minor=True)
        ax.set_yticks([0.5], minor=True)
        ax.grid(which="minor", color="white", linewidth=3)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(titulo)
    if caminho is not None:
        fig.savefig(caminho, dpi=150)
    return fig


def tabela_confusao(tab, probas, limiar=0.5):
    """Matrizes de confusão em formato de tabela (para salvar em CSV)."""
    y_all = tab["y"].to_numpy()
    linhas = []
    for nome, proba in probas.items():
        proba = np.asarray(proba, dtype=float)
        ok = ~np.isnan(proba)
        (vn, fp), (fn, vp) = confusion_matrix(y_all[ok], (proba[ok] >= limiar).astype(int), labels=[0, 1])
        linhas.append({"modelo": nome, "saud_prev_saud": vn, "saud_prev_def": fp,
                       "def_prev_saud": fn, "def_prev_def": vp})
    return pd.DataFrame(linhas)


def plot_comparacao(df, metricas_plot, caminho=None):
    """Barras agrupadas: um painel por métrica, grupos = algoritmo, cor = conjunto (A, B, C).

    df: uma linha por modelo, com colunas 'algoritmo', 'conjunto' e as métricas.
    """
    algoritmos = list(dict.fromkeys(df["algoritmo"]))
    fig, eixos = plt.subplots(1, len(metricas_plot), figsize=(4.6 * len(metricas_plot), 3.6),
                              sharey=True, layout="constrained")
    larg = 0.26
    for ax, (col, rotulo) in zip(np.atleast_1d(eixos), metricas_plot.items()):
        for d, conj in enumerate("ABC"):
            sub = df[df["conjunto"] == conj].set_index("algoritmo").reindex(algoritmos)
            x = np.arange(len(algoritmos)) + (d - 1) * (larg + 0.02)
            barras = ax.bar(x, sub[col], width=larg, color=CORES_CONJ[conj], label=NOMES[conj])
            ax.bar_label(barras, fmt="%.2f", fontsize=8, color=TEXTO, padding=2)
        ax.axhline(0.5, color=TEXTO_2, lw=0.8, ls="--")
        ax.set(xticks=np.arange(len(algoritmos)), xticklabels=algoritmos, title=rotulo, ylim=(0, 1.08))
        _limpar(ax)
    np.atleast_1d(eixos)[0].legend(loc="lower left", fontsize=8, frameon=False)
    if caminho is not None:
        fig.savefig(caminho, dpi=150)
    return fig


def plot_roc_pr(tab, scores, titulo, caminho=None):
    """Curvas ROC e precisão-recall (positiva = defeituosa), até 3 modelos por gráfico."""
    assert len(scores) <= 3
    y_all = tab["y"].to_numpy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for cor, (nome, s) in zip(CATEGORICAS, scores.items()):
        s = np.asarray(s, dtype=float)
        ok = ~np.isnan(s)
        y, s = y_all[ok], s[ok]
        fpr, tpr, _ = roc_curve(y, s)
        prec, rec, _ = precision_recall_curve(y, s)
        ax1.plot(fpr, tpr, color=cor, lw=2, label=f"{nome} (AUROC {roc_auc_score(y, s):.2f})")
        ax2.plot(rec, prec, color=cor, lw=2, label=f"{nome} (AUPRC {average_precision_score(y, s):.2f})")
    ax1.plot([0, 1], [0, 1], color=TEXTO_2, lw=0.8, ls="--")
    ax2.axhline(y.mean(), color=TEXTO_2, lw=0.8, ls="--")
    ax1.set(xlabel="Taxa de falso positivo (1 − recall dos saudáveis)", ylabel="Recall da defeituosa",
            title="ROC (tracejado: acaso)", xlim=(0, 1), ylim=(0, 1.01))
    ax2.set(xlabel="Recall da defeituosa", ylabel="Precisão", title="Precisão-recall (tracejado: acaso)",
            xlim=(0, 1), ylim=(0, 1.01))
    for ax in (ax1, ax2):
        _limpar(ax, "both")
        ax.legend(loc="lower right" if ax is ax1 else "lower left", fontsize=8, frameon=False)
    fig.suptitle(titulo)
    if caminho is not None:
        fig.savefig(caminho, dpi=150)
    return fig
