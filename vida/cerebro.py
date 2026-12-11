"""Cérebro de cada ser.

- Genoma: vetor de pesos + traços de personalidade. É o que a EVOLUÇÃO modifica.
- Cerebro: uma rede neural recorrente (tem memória de curto prazo) criada a partir
  do genoma. Durante a vida ela continua APRENDENDO sozinha (ator-crítico):
  ações que aumentaram o bem-estar ficam mais prováveis, as que pioraram, menos.

Nenhuma regra do tipo "se fome < x então comer" existe: tudo sai dos pesos.
"""
import numpy as np
from .config import (N_ENTRADAS, N_OCULTOS, N_SAIDAS, N_ACOES, N_ITENS, N_RECEITAS,
                     N_ENT_AVAL, N_OC_AVAL, TRACOS, ACOES, ITENS, LISTA_RECEITAS)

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
    # rede de AVALIAÇÃO (o "juízo" dele): aceita ou não propostas, ideias, conclusões e dúvidas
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
        self.ultimo_delta = None               # erro de previsão (surpresa) do último passo

    def pensar(self, x):
        self.h = np.tanh(self.Wi @ x + self.Wr @ self.h + self.bh)
        self.o = self.Wo @ self.h + self.bo
        self.ultimo_delta = None
        if self.aprender and self.memoria is not None:
            self._aprender(self.o[IV])
        return self.o

    def _aprender(self, v_agora):
        h, a, p, v_antes = self.memoria
        bruto = float(self.recompensa + self.gama * v_agora - v_antes)
        self.ultimo_delta = bruto
        delta = float(np.clip(bruto, -1, 1))
        g = -p
        g[a] += 1
        self.Wo[SL_ACOES] += self.lr * delta * np.outer(g, h)
        self.bo[SL_ACOES] += self.lr * delta * g
        self.Wo[IV] += self.lr_v * delta * h
        self.bo[IV] += self.lr_v * delta
        self.memoria = None

    def revisar(self, episodios, lr=0.004):
        """Refletir: revisar memórias e reaprender com elas (sem viver de novo)."""
        base = np.mean([e[3] for e in episodios])
        for h, a, p, r, _ in episodios:
            g = -p.copy()
            g[a] += 1
            adv = float(np.clip(r - base, -1, 1))
            self.Wo[SL_ACOES] += lr * adv * np.outer(g, h)
            self.bo[SL_ACOES] += lr * adv * g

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
        """O quanto ele concorda/aceita (0..1). Sai dos pesos dele, não de uma fórmula."""
        z = np.tanh(self.E1 @ v + self.e1)
        return 1 / (1 + np.exp(-(self.E2 @ z + self.e2[0])))


# ===================== migração de cérebros entre versões =====================
# Quando o mundo ganha novas percepções/ações, os cérebros já evoluídos NÃO são jogados fora:
# os pesos antigos são transplantados e as partes novas nascem fracas, para a evolução moldar.

def layout_atual():
    return {"n_entradas": N_ENTRADAS, "acoes": list(ACOES), "itens": list(ITENS),
            "receitas": ["+".join(k) for k, _ in LISTA_RECEITAS], "n_ent_aval": N_ENT_AVAL, "n_ocultos": H}


def idx_ideia_aval(i):
    """Posição da ideia i na entrada do juízo (as 8 primeiras vêm antes do sinal de intimidade)."""
    return 28 + i if i < 8 else 37 + (i - 8)


LAYOUT_V1 = {"n_entradas": 54, "acoes": ACOES[:20], "itens": ITENS[:12],
             "receitas": ["+".join(k) for k, _ in LISTA_RECEITAS[:7]], "n_ent_aval": 12}


def _linhas_saida(lay):
    """Nome de cada linha da camada de saída para um layout."""
    nomes = [("acao", a) for a in lay["acoes"]]
    nomes += [("dar", i) for i in lay["itens"]] + [("querer", i) for i in lay["itens"]]
    nomes += [("receita", r) for r in lay["receitas"]]
    nomes += [("pessoa", 0), ("pessoa", 1), ("pessoa", 2), ("valor", 0)]
    return nomes


# ação nova que, para o cérebro, nasce parecida com uma que ele já conhece
# (a internet começa parecendo um livro; a vida dele decide se vale a pena)
PARENTE = {("acao", "pesquisar"): ("acao", "ler")}


def migrar(genoma, lay_antigo, rng):
    novo = layout_atual()
    if lay_antigo == novo:
        return genoma
    ni_v = lay_antigo["n_entradas"]
    hv = lay_antigo.get("n_ocultos", 24)
    formas_v = {"Wi": (hv, ni_v), "Wr": (hv, hv), "bh": (hv,),
                "Wo": (len(_linhas_saida(lay_antigo)), hv), "bo": (len(_linhas_saida(lay_antigo)),),
                "E1": (N_OC_AVAL, lay_antigo["n_ent_aval"]), "e1": (N_OC_AVAL,), "E2": (N_OC_AVAL,), "e2": (1,)}
    velho, i = {}, 0
    for nome, _ in FORMAS:
        n = int(np.prod(formas_v[nome]))
        velho[nome] = genoma.vetor[i:i + n].reshape(formas_v[nome])
        i += n
    p = {k: v.copy() for k, v in Genoma.aleatorio(rng).partes().items()}
    # entradas novas nascem com pesos pequenos e DIFERENTES em cada indivíduo:
    # cada um começa reagindo de um jeito à novidade, e a evolução escolhe
    p["Wi"][:] = rng.normal(0, 0.1, (H, N_ENTRADAS))
    p["Wi"][:hv, :ni_v] = velho["Wi"]
    p["Wr"][:] = rng.normal(0, 0.05, (H, H))               # neurônios novos nascem fracos e diferentes
    p["Wr"][:hv, :hv] = velho["Wr"]
    p["bh"][:] = 0
    p["bh"][:hv] = velho["bh"]
    p["Wo"] *= 0.3                                         # saídas novas: fracas e aleatórias
    p["bo"][:] = 0
    lin_v = {n: k for k, n in enumerate(_linhas_saida(lay_antigo))}
    media_bias = float(velho["bo"][:len(lay_antigo["acoes"])].mean())
    for k, n in enumerate(_linhas_saida(novo)):
        if n in lin_v:
            p["Wo"][k, :] = rng.normal(0, 0.05, H)
            p["Wo"][k, :hv] = velho["Wo"][lin_v[n]]
            p["bo"][k] = velho["bo"][lin_v[n]]
        elif n in PARENTE and PARENTE[n] in lin_v:     # novidade parecida com algo que ele já conhece
            j = lin_v[PARENTE[n]]
            p["Wo"][k, :] = rng.normal(0, 0.05, H)
            p["Wo"][k, :hv] = velho["Wo"][j] + rng.normal(0, 0.05, hv)
            p["bo"][k] = velho["bo"][j]
        elif n[0] == "acao":
            p["bo"][k] = media_bias
    ne = min(N_ENT_AVAL, lay_antigo["n_ent_aval"])
    p["E1"][:, ne:] = rng.normal(0, 0.3, (N_OC_AVAL, N_ENT_AVAL - ne))
    p["E1"][:, :ne] = velho["E1"][:, :ne]
    p["e1"], p["E2"], p["e2"] = velho["e1"], velho["E2"], velho["e2"]
    vetor = np.concatenate([p[nome].ravel() for nome, _ in FORMAS])
    return Genoma(vetor, genoma.tracos)
