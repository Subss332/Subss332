"""Cérebro de cada ser.

- Genoma: vetor de pesos + traços de personalidade. É o que a EVOLUÇÃO modifica.
- Cerebro: uma rede neural recorrente (tem memória de curto prazo) criada a partir
  do genoma. Durante a vida ela continua APRENDENDO sozinha (ator-crítico):
  ações que aumentaram o bem-estar ficam mais prováveis, as que pioraram, menos.

Nenhuma regra do tipo "se fome < x então comer" existe: tudo sai dos pesos.
"""
import numpy as np
from .config import (N_ENTRADAS, N_OCULTOS, N_SAIDAS, N_ACOES, N_ITENS, N_RECEITAS,
                     N_ENT_AVAL, N_OC_AVAL, TRACOS)

H = N_OCULTOS
SL_ACOES = slice(0, N_ACOES)
SL_DAR = slice(N_ACOES, N_ACOES + N_ITENS)
SL_QUERER = slice(N_ACOES + N_ITENS, N_ACOES + 2 * N_ITENS)
SL_RECEITA = slice(N_ACOES + 2 * N_ITENS, N_ACOES + 2 * N_ITENS + N_RECEITAS)
SL_PESSOA = slice(SL_RECEITA.stop, SL_RECEITA.stop + 3)
IV = N_SAIDAS - 1

FORMAS = [
    ("Wi", (H, N_ENTRADAS)), ("Wr", (H, H)), ("bh", (H,)),
    ("Wo", (N_SAIDAS, H)), ("bo", (N_SAIDAS,)),
    # rede de AVALIAÇÃO: decide se aceita propostas (troca, casamento)
    ("E1", (N_OC_AVAL, N_ENT_AVAL)), ("e1", (N_OC_AVAL,)), ("E2", (N_OC_AVAL,)), ("e2", (1,)),
]
TAMANHO = int(sum(np.prod(f) for _, f in FORMAS))


class Genoma:
    def __init__(self, vetor, tracos):
        self.vetor = np.asarray(vetor, np.float64)
        self.tracos = np.clip(np.asarray(tracos, np.float64), 0, 1)

    @classmethod
    def aleatorio(cls, rng):
        partes = []
        for nome, forma in FORMAS:
            if len(forma) == 2:
                esc = 1 / np.sqrt(forma[1]) * (0.5 if nome == "Wr" else 1.0)
            else:
                esc = 0.1
            partes.append(rng.normal(0, esc, size=forma).ravel())
        return cls(np.concatenate(partes), rng.random(len(TRACOS)))

    def partes(self):
        d, i = {}, 0
        for nome, forma in FORMAS:
            n = int(np.prod(forma))
            d[nome] = self.vetor[i:i + n].reshape(forma)
            i += n
        return d

    def copia(self):
        return Genoma(self.vetor.copy(), self.tracos.copy())

    def mutar(self, rng, sigma):
        v = self.vetor + rng.normal(0, sigma, TAMANHO)
        salto = rng.random(TAMANHO) < 0.01                  # mutações raras e grandes
        v[salto] += rng.normal(0, 0.5, salto.sum())
        t = self.tracos + rng.normal(0, 0.05, len(self.tracos))
        return Genoma(v, t)

    def cruzar(self, outro, rng):
        """Cada bloco (matriz) vem inteiro de um dos pais."""
        filho, i = self.vetor.copy(), 0
        for _, forma in FORMAS:
            n = int(np.prod(forma))
            if rng.random() < 0.5:
                filho[i:i + n] = outro.vetor[i:i + n]
            i += n
        m = rng.random(len(self.tracos)) < 0.5
        return Genoma(filho, np.where(m, self.tracos, outro.tracos))


def softmax_mascarado(logits, mascara, temperatura=1.0):
    l = np.where(mascara, logits / temperatura, -np.inf)
    l = l - l.max()
    p = np.exp(l)
    return p / p.sum()


class Cerebro:
    def __init__(self, genoma, aprender=True):
        p = genoma.partes()
        for k, v in p.items():
            setattr(self, k, v.copy())        # cópia própria: o que aprende na vida é dele
        self.h = np.zeros(H)
        self.o = np.zeros(N_SAIDAS)
        self.aprender = aprender
        self.lr, self.lr_v, self.gama = 0.01, 0.02, 0.95
        self.memoria = None                    # (h, ação, probabilidades, V)
        self.recompensa = 0.0

    def pensar(self, x):
        self.h = np.tanh(self.Wi @ x + self.Wr @ self.h + self.bh)
        self.o = self.Wo @ self.h + self.bo
        if self.aprender and self.memoria is not None:
            self._aprender(self.o[IV])
        return self.o

    def _aprender(self, v_agora):
        h, a, p, v_antes = self.memoria
        delta = float(np.clip(self.recompensa + self.gama * v_agora - v_antes, -1, 1))
        g = -p
        g[a] += 1
        self.Wo[SL_ACOES] += self.lr * delta * np.outer(g, h)
        self.bo[SL_ACOES] += self.lr * delta * g
        self.Wo[IV] += self.lr_v * delta * h
        self.bo[IV] += self.lr_v * delta
        self.memoria = None

    def escolher(self, mascara, temperatura, rng):
        p = softmax_mascarado(self.o[SL_ACOES], mascara, temperatura)
        a = int(np.searchsorted(np.cumsum(p), rng.random() * 0.999999))
        a = min(a, N_ACOES - 1)
        if not mascara[a]:
            a = int(np.argmax(p))
        self.memoria = (self.h.copy(), a, p, float(self.o[IV]))
        return a

    def escolher_cabeca(self, fatia, mascara, rng):
        """Escolhe item / receita a partir de uma 'cabeça' extra da rede."""
        if not mascara.any():
            return None
        p = softmax_mascarado(self.o[fatia], mascara)
        return int(rng.choice(len(p), p=p))

    def avaliar(self, v):
        z = np.tanh(self.E1 @ v + self.e1)
        return 1 / (1 + np.exp(-(self.E2 @ z + self.e2[0])))
