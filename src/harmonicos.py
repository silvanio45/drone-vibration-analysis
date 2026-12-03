"""Série harmônica do espectro: fundamental robusta a saltos e relações entre picos (notebook 11).

O espectro de cada janela tem uma série de picos em múltiplos de uma fundamental
(em SP1, por exemplo, ~56, 112, 168, 224 Hz). O f_base do notebook 6 pega o maior pico
de 30 a 200 Hz (ou o da metade dele) e, quando outro harmônico domina, salta para o dobro,
a metade ou 1,5x da fundamental. Aqui a fundamental é estimada pela soma dos harmônicos:

    S(f0) = soma, de k = 1 a K, do maior valor do espectro a +-tol de k * f0

e f0 é o máximo de S numa faixa de +-20% em torno de uma referência por SP. A referência
é a mediana do f_base dos saudáveis de treino do mesmo SP; ela só limita a busca, para
o máximo não cair num múltiplo ou submúltiplo da fundamental. Parâmetros fixados antes
de qualquer avaliação: K = 6, tol = 1 Hz, faixa de +-20%, grade de 0,05 Hz.
"""
import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from src.freq_features import FS, espectro
from src.io_utils import ler_acc

K_HARM = 6        # harmônicos somados
TOL = 1.0         # Hz de tolerância em torno de cada k * f0
MARGEM = 0.20     # busca em [1 - MARGEM, 1 + MARGEM] x referência
GRADE = np.round(np.arange(30, 200.001, 0.05), 2)   # candidatos a f0 (Hz)
FAIXA = (20, 1000)  # faixa do espectro guardada (Hz); 6 x 160 Hz < 1000 Hz
RELACOES = [f"logp{k}" for k in range(1, K_HARM + 1)] + ["harmonicidade"]


def carregar_espectros(janelas, faixa=FAIXA):
    """Magnitude do espectro de cada janela de `faixa[0]` a `faixa[1]` Hz (mesma FFT do notebook 3).

    Retorna (F, M), M com forma (n_janelas, n_bins), na ordem de janelas.csv.
    """
    assert janelas.index.equals(pd.RangeIndex(len(janelas)))
    M = F = None
    for arquivo, g in janelas.groupby("arquivo", sort=False):
        x = ler_acc(arquivo).astype(float)
        f, mag = espectro(np.array([x[i:j] for i, j in zip(g["ini"], g["fim"])]), FS)
        dentro = (f >= faixa[0]) & (f <= faixa[1])
        if M is None:
            F, M = f[dentro], np.empty((len(janelas), dentro.sum()), dtype=np.float32)
        M[g.index] = mag[:, dentro]
    return F, M


class SerieHarmonica:
    """Pré-calcula S(f0) para todas as janelas; f0 e relações saem depois, por referência."""

    def __init__(self, F, M, k=K_HARM, tol=TOL, grade=GRADE):
        self.F, self.df, self.k, self.grade = F, F[1] - F[0], k, grade
        # maior valor a +-tol de cada bin: tolera o pico cair entre bins ou levemente fora de k * f0
        self.Mx = maximum_filter1d(M, size=int(round(2 * tol / self.df)) + 1, axis=1)
        self.potencia = (M.astype(float) ** 2).sum(axis=1)
        self.S = np.zeros((len(M), len(grade)), dtype=np.float32)
        for h in range(1, k + 1):
            idx, ok = self._indices(h * grade)
            self.S[:, ok] += self.Mx[:, idx[ok]]

    def _indices(self, freqs):
        idx = np.rint((freqs - self.F[0]) / self.df).astype(int)
        return idx, (idx >= 0) & (idx < len(self.F))

    def f0(self, ref_por_janela, margem=MARGEM):
        """Fundamental de cada janela, buscada em [1 - margem, 1 + margem] x a referência da janela."""
        r = np.asarray(ref_por_janela, dtype=float)[:, None]
        dentro = (self.grade >= (1 - margem) * r) & (self.grade <= (1 + margem) * r)
        return self.grade[np.where(dentro, self.S, -np.inf).argmax(axis=1)]

    def relacoes(self, f0):
        """Relações entre os picos da série, a partir da fundamental f0 de cada janela.

        logp1..logp6   log10 da fração de cada harmônico na soma dos 6 (como a energia
                       se distribui entre os picos da série; não depende do nível total)
        harmonicidade  log10 da fração da potência do espectro (20 a 1000 Hz) que está
                       nos picos da série
        """
        h = np.empty((len(f0), self.k))
        linhas = np.arange(len(f0))
        for k in range(1, self.k + 1):
            idx, ok = self._indices(k * np.asarray(f0))
            h[:, k - 1] = np.where(ok, self.Mx[linhas, np.clip(idx, 0, len(self.F) - 1)], np.nan)
        out = {f"logp{k}": np.log10(h[:, k - 1] / h.sum(axis=1)) for k in range(1, self.k + 1)}
        out["harmonicidade"] = np.log10((h ** 2).sum(axis=1) / self.potencia)
        return pd.DataFrame(out)


def referencia_por_sp(tab, mascara):
    """Mediana do f_base por SP nas janelas de `mascara` (saudáveis de treino), uma por janela da tabela."""
    ref = tab[mascara].groupby("SP")["f_base"].median()
    assert set(ref.index) == {1, 2, 3}, "faltam saudáveis de algum SP para a referência"
    return tab["SP"].map(ref).to_numpy()
