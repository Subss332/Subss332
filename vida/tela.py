"""Mapa preto no terminal. Sem arte: só fundo preto, símbolos e os 4 seres.
(A parte gráfica de verdade vem depois; isto é só para observar.)"""
import os
import sys

from .config import LARGURA, ALTURA, ITENS, NECESSIDADES
from . import mundo as M

ESC = "\033["
RESET = ESC + "0m"
FUNDO = ESC + "40m"
COR_SER = [ESC + "1;96m", ESC + "1;94m", ESC + "1;95m", ESC + "1;91m"]
ABREV = {"comida": "com", "madeira": "mad", "pedra": "ped", "ouro": "our", "fibra": "fib",
         "tabua": "tab", "machado": "mach", "picareta": "pic", "cesta": "ces",
         "roupa": "rou", "joia": "joi", "refeicao": "ref", "papel": "pap"}


def preparar_terminal():
    if os.name == "nt":
        os.system("")                     # liga cores ANSI no Windows
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.stdout.write(ESC + "2J" + ESC + "?25l")


def restaurar_terminal():
    sys.stdout.write(RESET + ESC + "?25h\n")


def _simbolo(m, x, y, mostrar_terreno):
    ci = m.casa_em[y, x]
    if ci >= 0:
        c = m.casas[ci]
        return (ESC + "33m" + "H") if c.completa else (ESC + "90m" + "h")
    if (x, y) in m.livros:
        return ESC + "1;97m" + "B"
    if not mostrar_terreno:
        return " "
    t, q = m.tipo[y, x], m.qtd[y, x]
    if t == M.AGUA:
        return ESC + "34m~"
    if t == M.VAZIO or q <= 0:
        return ESC + "90m" + ("." if t != M.VAZIO else " ")
    return {M.ARVORE: ESC + "32mT", M.ROCHA: ESC + "37m^", M.ARBUSTO: ESC + "92m*",
            M.OURO: ESC + "93m$"}[t]


def _barra(v, n=5):
    k = int(round(v * n))
    return "█" * k + "·" * (n - k)


def desenhar(sim, mostrar_terreno=True):
    m = sim.mundo
    pos = {}
    for s in sim.seres:
        if s.vivo:
            pos[(s.x, s.y)] = s
    linhas = []
    periodo = "noite" if m.noite else "dia"
    linhas.append(f"{FUNDO}{ESC}97m VIDA — dia {m.dia}  hora {m.hora:3d}/240  ({periodo})"
                  f"   [Ctrl+C para sair e salvar]{ESC}K")
    for y in range(ALTURA):
        row = [FUNDO]
        for x in range(LARGURA):
            s = pos.get((x, y))
            row.append(COR_SER[s.id % len(COR_SER)] + s.nome[0] if s else _simbolo(m, x, y, mostrar_terreno))
        linhas.append("".join(row) + RESET)

    painel = []
    for s in sim.seres:
        cor = COR_SER[s.id % len(COR_SER)]
        conj = sim.seres[s.conjuge].nome if s.conjuge is not None else "solteiro(a)"
        casa = "casa pronta" if s.casa is not None and s.casa.completa else (
            f"obra {s.casa.progresso}/12" if s.casa is not None else "sem casa")
        painel.append(f"{cor}{s.nome} ({s.sexo}){RESET}  bem {s.bem:.2f}  saúde {s.saude:.2f}  {conj}  {casa}")
        painel.append("  " + " ".join(f"{n[:3]} {_barra(v)}" for n, v in zip(NECESSIDADES, s.nec)))
        inv = " ".join(f"{ABREV[ITENS[i]]}{q}" for i, q in enumerate(s.inv) if q)
        painel.append(f"  inv: {inv or '-'}   receitas: {len(s.receitas)}/7")
        afe = " ".join(f"{sim.seres[j].nome[0]}{r[0]:+.1f}" for j, r in s.rel.items())
        pers = " ".join(f"{k[:3]}{v:.1f}" for k, v in s.tracos.items())
        painel.append(f"  afinidade: {afe}   [{pers}]")
        mt = s.mente
        duvida = next(iter(mt.perguntas.values()), "")
        painel.append(f"  {ESC}36mtristeza {_barra(mt.tristeza)} alegria {_barra(mt.alegria)} sentido {_barra(mt.sentido)}"
                      f"  livros {len(s.lidos)}{RESET}")
        painel.append(f"  {ESC}3m\"{s.pensamento[:62]}\"{RESET}")
        if duvida:
            painel.append(f"  {ESC}3;35m? {duvida[:64]}{RESET}")
    painel.append(f"{ESC}1mAcontecimentos{RESET}")
    n = max(4, ALTURA + 6 - len(painel))
    for d, h, _, txt in sim.eventos[-n:]:
        painel.append(f"  d{d} h{h:3d}  {txt}"[:90])

    saida = [ESC + "H"]
    for i in range(max(len(linhas), len(painel) + 1)):
        esq = linhas[i] if i < len(linhas) else " " * LARGURA
        dir_ = painel[i - 1] if 0 < i <= len(painel) else ""
        if i == 0:
            saida.append(esq + RESET + "\n")
        else:
            saida.append(esq + RESET + "  " + dir_ + ESC + "K\n")
    saida.append(ESC + "J")                    # limpa sobras do quadro anterior
    sys.stdout.write("".join(saida))
    sys.stdout.flush()
