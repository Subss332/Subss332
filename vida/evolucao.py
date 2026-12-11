"""Treino evolutivo (algoritmo genético / neuroevolução).

Uma população de genomas vive em muitos mundos paralelos, em grupos de 4.
A aptidão de cada um é simplesmente o QUANTO ELE FOI FELIZ (bem-estar médio)
durante a vida. Ninguém diz o que fazer: quem encontra jeitos melhores de viver
deixa mais "descendentes" para a próxima geração.
"""
import os
import time
from collections import Counter
from multiprocessing import Pool
import numpy as np

import json
from .cerebro import Genoma, TAMANHO, layout_atual, migrar, LAYOUT_V1
from .simulacao import Simulacao

import sys
ARQ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dados", "cerebros.npz")
if getattr(sys, "frozen", False):
    # no .exe: usa os cérebros salvos ao lado do .exe se existirem (treino novo), senão os embutidos
    _ao_lado = os.path.join(os.path.dirname(sys.executable), "dados", "cerebros.npz")
    ARQ = _ao_lado if os.path.exists(_ao_lado) else ARQ
    SALVAR_EM = _ao_lado
else:
    SALVAR_EM = ARQ


_NET = None


def internet_offline():
    """No treino a rede não é usada: o Caio só alcança páginas já baixadas (dados/internet_cache.json)."""
    global _NET
    if _NET is None:
        from .internet import Internet
        _NET = Internet(os.path.join(os.path.dirname(ARQ), "internet_cache.json"), online=False)
    return _NET


def _avaliar(args):
    vetores, tracos, semente, ticks = args
    gen = [Genoma(v, t) for v, t in zip(vetores, tracos)]
    sim = Simulacao(gen, semente=semente, aprender=True, modo_vida=False, registrar=False,
                    internet=internet_offline())
    sim.rodar(ticks)
    return sim.aptidao(ticks), dict(sim.stats)


def salvar(populacao, aptidoes, geracao, caminho=None):
    caminho = caminho or SALVAR_EM
    os.makedirs(os.path.dirname(caminho), exist_ok=True)
    ordem = np.argsort(aptidoes)[::-1]
    np.savez_compressed(
        caminho,
        vetores=np.array([populacao[i].vetor for i in ordem]),
        tracos=np.array([populacao[i].tracos for i in ordem]),
        aptidoes=np.array(aptidoes)[ordem],
        geracao=geracao,
        layout=json.dumps(layout_atual()),
    )


def carregar(caminho=ARQ):
    if not os.path.exists(caminho):
        return None
    d = np.load(caminho)
    lay = json.loads(str(d["layout"])) if "layout" in d.files else LAYOUT_V1
    rng = np.random.default_rng(123)
    pop = [migrar(Genoma(v, t), lay, rng) for v, t in zip(d["vetores"], d["tracos"])]
    return pop, d["aptidoes"], int(d["geracao"])


def treinar(geracoes=40, populacao=32, ticks=2400, rodadas=2, semente=0,
            continuar=False, processos=None, sigma=0.03, elite=4, mostrar=print):
    assert populacao % 4 == 0, "a população precisa ser múltiplo de 4"
    rng = np.random.default_rng(semente)
    ger0 = 0
    pop = None
    if continuar:
        dados = carregar()
        if dados is not None:
            pop, _, ger0 = dados
            mostrar(f"Continuando da geração {ger0} ({len(pop)} genomas)")
            while len(pop) < populacao:
                pop.append(pop[rng.integers(len(pop))].mutar(rng, sigma))
            pop = pop[:populacao]
    if pop is None:
        pop = [Genoma.aleatorio(rng) for _ in range(populacao)]

    mostrar(f"Genoma: {TAMANHO} pesos | população {populacao} | {ticks} ticks por vida | {rodadas} rodadas")
    with Pool(processos or os.cpu_count()) as pool:
        for g in range(ger0, ger0 + geracoes):
            t0 = time.time()
            soma = np.zeros(populacao)
            stats = Counter()
            tarefas, grupos = [], []
            for _ in range(rodadas):
                for grupo in rng.permutation(populacao).reshape(-1, 4):
                    grupos.append(grupo)
                    tarefas.append(([pop[i].vetor for i in grupo], [pop[i].tracos for i in grupo],
                                    int(rng.integers(1 << 31)), ticks))
            for grupo, (apt, st) in zip(grupos, pool.map(_avaliar, tarefas)):
                soma[grupo] += apt
                stats.update(st)
            apt = soma / rodadas
            n_mundos = len(tarefas)
            def m(k):
                return stats.get(k, 0) / n_mundos
            mostrar(f"Geração {g + 1:3d} | melhor {apt.max():.3f} média {apt.mean():.3f} | por mundo: "
                    f"mortes {m('morte'):.1f} casas {m('casa'):.1f} casamentos {m('casamento'):.1f} "
                    f"divórcios {m('divorcio'):.1f} descobertas {m('descoberta'):.1f} trocas {m('troca'):.1f} "
                    f"roubos {m('roubo'):.1f} | tristezas {m('tristeza'):.1f} perguntas {m('pergunta'):.1f} "
                    f"livros lidos {m('livro_lido'):.1f} escritos {m('escreveu'):.1f} | influência: "
                    f"aceitou {m('infl_aceitou'):.1f} parcial {m('infl_parcial'):.1f} rejeitou {m('infl_rejeitou'):.1f} "
                    f"conversões {m('converteu'):.1f} | nascimentos {m('nascimento'):.1f} | {time.time() - t0:.1f}s")
            salvar(pop, apt, g + 1)

            # ---- seleção natural ----
            ordem = np.argsort(apt)[::-1]
            nova = [pop[i].copia() for i in ordem[:elite]]
            def torneio():
                c = rng.choice(populacao, 3, replace=False)
                return pop[c[np.argmax(apt[c])]]
            while len(nova) < populacao:
                p1 = torneio()
                filho = p1.cruzar(torneio(), rng) if rng.random() < 0.5 else p1.copia()
                nova.append(filho.mutar(rng, sigma))
            pop = nova
    mostrar(f"Cérebros salvos em {SALVAR_EM}")
