"""CNN 1D sobre os sinais (experimento 3 da classificação).

Em vez de características calculadas à mão, a rede recebe a janela inteira:
  A (tempo)       forma de onda da janela de 2 s (20000 amostras);
  B (frequência)  log10 do espectro de magnitude da janela (10001 bins, 0 a 5 kHz);
  C (combinado)   os dois ramos acima, concatenados antes da camada de decisão.
O SP entra nos três (one-hot), como nos experimentos com características.
"""
import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.freq_features import FMIN, FS, espectro
from src.io_utils import ler_acc


# ------------------------------------------------------------------ dados
def carregar_sinais(janelas):
    """Forma de onda de cada janela (n_janelas, N), float32, na ordem de janelas.csv.

    A média de cada janela é subtraída: ela acompanha a data de gravação
    (relatório parcial, seção 5) e foi excluída também dos conjuntos de características.
    """
    assert janelas.index.equals(pd.RangeIndex(len(janelas)))
    tamanhos = (janelas["fim"] - janelas["ini"]).unique()
    assert len(tamanhos) == 1
    X = np.empty((len(janelas), tamanhos[0]), dtype=np.float32)
    for arquivo, g in janelas.groupby("arquivo", sort=False):
        x = ler_acc(arquivo)
        for i, ini, fim in zip(g.index, g["ini"], g["fim"]):
            X[i] = x[ini:fim]
    X -= X.mean(axis=1, keepdims=True)
    return X


def log_espectro(X, lote=256, eps=1e-7, normalizar=False):
    """log10 da magnitude normalizada de cada janela (mesma FFT do notebook 3: média removida, Hann).

    normalizar=True divide a magnitude de cada janela pela raiz da sua potência total
    (soma de |X|^2 a partir de FMIN = 10 Hz). O espectro passa a ter potência 1:
    fica só a forma (onde a energia está), sem o nível, que muda com a sessão.
    """
    partes = []
    for i in range(0, len(X), lote):
        f, mag = espectro(X[i:i + lote], FS)
        if normalizar:
            mag = mag / np.sqrt((mag[:, f >= FMIN] ** 2).sum(axis=1, keepdims=True))
        partes.append(np.log10(mag + (eps if not normalizar else eps * 1e-2)).astype(np.float32))
    return f, np.vstack(partes)


# ------------------------------------------------------------------ modelo
def bloco(c_in, c_out, k, passo=1, pool=4):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, stride=passo, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
        nn.MaxPool1d(pool) if pool > 1 else nn.Identity(),
    )


class RamoTempo(nn.Module):
    """Forma de onda -> vetor de 64 valores. Arquitetura no estilo da M5 (Dai et al., 2017),
    CNN para áudio bruto: 1º filtro longo (80 amostras = 8 ms) com passo 4, depois filtros curtos.
    Termina com média global no tempo, porque o padrão pode aparecer em qualquer ponto da janela."""

    def __init__(self, c=32):
        super().__init__()
        self.rede = nn.Sequential(
            bloco(1, c, 80, passo=4), bloco(c, c, 3), bloco(c, 2 * c, 3), bloco(2 * c, 2 * c, 3, pool=1),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.saida = 2 * c

    def forward(self, x):
        return self.rede(x.unsqueeze(1))


class RamoFreq(nn.Module):
    """log-espectro -> vetor de 64 valores. Convoluções ao longo do eixo de frequência.
    Ao contrário do tempo, a posição importa (é a frequência), então não há média global:
    o eixo é reduzido a 32 faixas e uma camada densa combina as faixas."""

    def __init__(self, c=16, faixas=32):
        super().__init__()
        self.rede = nn.Sequential(
            bloco(1, c, 7), bloco(c, 2 * c, 5), bloco(2 * c, 2 * c, 5),
            nn.AdaptiveAvgPool1d(faixas), nn.Flatten(),
            nn.Linear(2 * c * faixas, 64), nn.ReLU(),
        )
        self.saida = 64

    def forward(self, x):
        return self.rede(x.unsqueeze(1))


class CNN(nn.Module):
    def __init__(self, conjunto):
        super().__init__()
        self.tempo = RamoTempo() if conjunto in ("A", "C") else None
        self.freq = RamoFreq() if conjunto in ("B", "C") else None
        d = 3 + sum(r.saida for r in (self.tempo, self.freq) if r is not None)
        self.cabeca = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, onda, espec, sp):
        partes = []
        if self.tempo is not None:
            partes.append(self.tempo(onda))
        if self.freq is not None:
            partes.append(self.freq(espec))
        partes.append(sp)
        return self.cabeca(torch.cat(partes, dim=1))


def n_parametros(conjunto):
    return sum(p.numel() for p in CNN(conjunto).parameters())


# ------------------------------------------------------------------ treino
HIPER = {"epocas": 30, "lote": 32, "lr": 1e-3, "weight_decay": 1e-2}


def _acc_bal(y, yhat):
    rec = [(yhat[y == c] == c).mean() for c in (0, 1) if (y == c).any()]
    return float(np.mean(rec))


def validacao_cruzada_cnn(conjunto, onda, espec, sp, y, folds, seed=0, hiper=HIPER, device=None):
    """Mesmo protocolo dos outros experimentos: um modelo novo por divisão, treinado
    no treino dela e avaliado no teste. Retorna (probabilidade de 'defeituosa' por
    janela, NaN fora do teste; histórico de treino por época).

    folds: vetor de folds (validação cruzada) ou lista de (treino, teste) de
    ml_pipeline.divisoes (cenários entre meses).

    Sem parada antecipada: o número de épocas é fixo, para o teste não influenciar
    o treino. O histórico registra, ao fim de cada época, a perda e a acurácia
    balanceada no treino e no teste, só para visualização (nenhuma decisão usa o teste).
    A normalização das entradas (um desvio padrão para a forma de onda; média e
    desvio para o log-espectro) usa só o treino.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if not isinstance(folds, list):
        folds = np.asarray(folds)
        folds = [(folds != k, folds == k) for k in np.unique(folds)]

    onda_t = torch.from_numpy(onda).to(device)
    espec_t = torch.from_numpy(espec).to(device)
    sp_t = torch.from_numpy(np.eye(3, dtype=np.float32)[np.asarray(sp) - 1]).to(device)
    y = np.array(y, dtype=np.int64)
    y_t = torch.from_numpy(y).to(device)
    proba = np.full(len(y), np.nan)
    historico = []

    for k, (m_treino, m_teste) in enumerate(folds):
        treino = np.flatnonzero(m_treino)
        teste = np.flatnonzero(m_teste)
        torch.manual_seed(1000 * seed + k)
        gerador = np.random.default_rng(1000 * seed + k)

        idx_tr = torch.from_numpy(treino).to(device)
        s_onda = onda_t[idx_tr].std()
        m_esp, s_esp = espec_t[idx_tr].mean(), espec_t[idx_tr].std()

        def entradas(b):
            return (onda_t[b] / s_onda, (espec_t[b] - m_esp) / s_esp, sp_t[b])

        modelo = CNN(conjunto).to(device)
        n = np.bincount(y[treino], minlength=2)
        perda = nn.CrossEntropyLoss(weight=torch.tensor(len(treino) / (2 * n), dtype=torch.float32, device=device))
        otim = torch.optim.AdamW(modelo.parameters(), lr=hiper["lr"], weight_decay=hiper["weight_decay"])
        passos = hiper["epocas"] * math.ceil(len(treino) / hiper["lote"])
        agenda = torch.optim.lr_scheduler.OneCycleLR(otim, max_lr=hiper["lr"], total_steps=passos)

        def avaliar(idx):
            """Perda (mesmos pesos do treino) e probabilidades, com o modelo em modo de avaliação."""
            modelo.eval()
            soma, p = 0.0, np.empty(len(idx))
            with torch.no_grad():
                for i in range(0, len(idx), 256):
                    b = torch.from_numpy(idx[i:i + 256]).to(device)
                    logits = modelo(*entradas(b))
                    soma += perda(logits, y_t[b]).item() * len(b)
                    p[i:i + 256] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            modelo.train()
            return soma / len(idx), p

        modelo.train()
        for epoca in range(hiper["epocas"]):
            ordem = gerador.permutation(treino)
            perdas_lote = []
            for i in range(0, len(ordem), hiper["lote"]):
                b = torch.from_numpy(ordem[i:i + hiper["lote"]]).to(device)
                if len(b) > 1:  # BatchNorm precisa de ao menos 2 exemplos
                    otim.zero_grad()
                    l = perda(modelo(*entradas(b)), y_t[b])
                    l.backward()
                    otim.step()
                    perdas_lote.append(l.item())
                agenda.step()
            perda_tr, p_tr = avaliar(treino)
            perda_te, p_te = avaliar(teste)
            historico.append({
                "fold": k, "epoca": epoca + 1, "lr": agenda.get_last_lr()[0],
                "perda_lotes": float(np.mean(perdas_lote)),
                "perda_treino": perda_tr, "perda_teste": perda_te,
                "acc_bal_treino": _acc_bal(y[treino], (p_tr >= 0.5).astype(int)),
                "acc_bal_teste": _acc_bal(y[teste], (p_te >= 0.5).astype(int)),
            })

        proba[teste] = p_te
    return proba, pd.DataFrame(historico)
