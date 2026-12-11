"""Visual de depuração (pygame): tabuleiro xadrez + pontinhos + painel técnico.

Nada bonito: só para entender o que está acontecendo e achar bugs.

Teclas:
  ESPAÇO pausar | N avançar 1 tick (pausado) | + / - velocidade
  1 eventos | 2 técnico (cérebros) | 3 bugs/avisos | 4 estatísticas
  clique num ser = selecionar | S salvar | ESC sair
"""
import time
import traceback
from collections import deque

import numpy as np
import pygame

from .config import LARGURA, ALTURA, ACOES, ITENS, NECESSIDADES, N_ACOES
from . import mundo as M

CEL = 18
MAPA_W, MAPA_H = LARGURA * CEL, ALTURA * CEL
PAINEL_W = 560
INFO_H = 190 + 48
TELA_W, TELA_H = MAPA_W + PAINEL_W, MAPA_H + INFO_H

COR_SER = [(40, 200, 255), (60, 120, 255), (255, 80, 200), (255, 70, 70), (120, 230, 120), (255, 200, 60),
           (200, 140, 255), (255, 150, 90), (90, 230, 210), (230, 230, 230), (170, 200, 60), (255, 120, 160)]


def cor_ser(s):
    return COR_SER[s.id % len(COR_SER)]
COR_TERRENO = {M.AGUA: (60, 110, 200), M.ARVORE: (40, 140, 60), M.ROCHA: (130, 130, 130),
               M.ARBUSTO: (120, 200, 80), M.OURO: (230, 190, 40)}
LETRA_TERRENO = {M.AGUA: "~", M.ARVORE: "T", M.ROCHA: "^", M.ARBUSTO: "*", M.OURO: "$"}
CURTO = {"propor_troca": "troca", "propor_casamento": "pedido", "obter_agua": "água",
         "obter_madeira": "madeira", "obter_pedra": "pedra", "obter_comida": "comida",
         "obter_ouro": "ouro", "buscar_livro": "livro?", "dar_livro": "dá livro"}


class Monitor:
    """Detecta bugs e coisas estranhas a cada tick."""

    def __init__(self):
        self.bugs = deque(maxlen=300)        # (tick, nível, texto)
        self.ja_avisado = set()
        self.parado = {}                     # id -> (x, y, ticks)
        self.falhas = {}                     # id -> deque de sucesso
        self.tempo_ms = deque(maxlen=60)

    def add(self, tick, nivel, txt, chave=None):
        if chave is not None:
            if chave in self.ja_avisado:
                return
            self.ja_avisado.add(chave)
        self.bugs.append((tick, nivel, txt))

    def checar(self, sim):
        t = sim.mundo.tick
        for s in sim.seres:
            n = s.nome
            if not np.all(np.isfinite(s.nec)) or s.nec.min() < -1e-6 or s.nec.max() > 1 + 1e-6:
                self.add(t, "BUG", f"{n}: necessidade fora de [0,1]: {np.round(s.nec, 3)}", ("nec", s.id))
            if s.inv.min() < 0:
                self.add(t, "BUG", f"{n}: inventário negativo: {dict(zip(ITENS, s.inv))}", ("inv", s.id))
            if s.inv.sum() > s.capacidade():
                self.add(t, "BUG", f"{n}: carrega {s.inv.sum()} itens (> capacidade {s.capacidade()})", ("cap", s.id))
            if not np.isfinite(s.cerebro.Wo).all() or np.abs(s.cerebro.Wo).max() > 50:
                self.add(t, "BUG", f"{n}: pesos do cérebro explodiram (max {np.abs(s.cerebro.Wo).max():.1f})", ("wo", s.id))
            if not sim.mundo.passavel(s.x, s.y):
                self.add(t, "BUG", f"{n}: está dentro da água em ({s.x},{s.y})", ("agua", s.id, t // 50))
            if s.conjuge is not None and sim.seres[s.conjuge].conjuge != s.id:
                self.add(t, "BUG", f"{n}: casamento não é recíproco", ("conj", s.id))
            # avisos (não é bug, mas vale olhar)
            x, y, k = self.parado.get(s.id, (s.x, s.y, 0))
            k = k + 1 if (x, y) == (s.x, s.y) and s.ultima_acao in (
                "explorar", "obter_agua", "obter_madeira", "obter_pedra", "obter_comida", "obter_ouro") else 0
            self.parado[s.id] = (s.x, s.y, k)
            if k == 40:
                self.add(t, "AVISO", f"{n}: tenta se mover ({s.ultima_acao}) mas está preso em ({s.x},{s.y})")
            f = self.falhas.setdefault(s.id, deque(maxlen=200))
            f.append(s.sucesso)
            if len(f) == 200 and sum(f) < 60:
                self.add(t, "AVISO", f"{n}: {200 - sum(f)}/200 ações falharam (cérebro escolhendo coisas impossíveis?)",
                         ("falha", s.id, t // 1000))
            if s.mente.tristeza > 0.95:
                self.add(t, "AVISO", f"{n}: tristeza saturada (0.95+)", ("trist", s.id, t // 500))


def _txt(tela, fonte, texto, x, y, cor=(220, 220, 220)):
    tela.blit(fonte.render(str(texto), True, cor), (x, y))


def _barra(tela, x, y, w, v, cor):
    pygame.draw.rect(tela, (60, 60, 60), (x, y, w, 8))
    pygame.draw.rect(tela, cor, (x, y, int(w * max(0, min(1, v))), 8))


def rodar(sim, salvar=None, quadros=None):
    """quadros: se dado, fecha sozinho depois desse número de quadros (teste automático)."""
    pygame.init()
    tela = pygame.display.set_mode((TELA_W, TELA_H))
    pygame.display.set_caption("VIDA — visual de depuração")
    fonte = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", 13)
    fonte_p = pygame.font.SysFont("consolas,dejavusansmono,couriernew,monospace", 11)
    relogio = pygame.time.Clock()
    mon = Monitor()
    aba, pausado, sel = 1, False, 0
    tps = 10                                  # ticks por segundo
    acum = 0.0
    rodando = True
    while rodando:
        if quadros is not None:
            quadros -= 1
            if quadros < 0:
                break
            tps = 200
        dt = relogio.tick(60) / 1000
        passos = 0
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                rodando = False
            elif ev.type == pygame.KEYDOWN:
                k = ev.key
                if k == pygame.K_ESCAPE:
                    rodando = False
                elif k == pygame.K_SPACE:
                    pausado = not pausado
                elif k == pygame.K_n and pausado:
                    passos = 1
                elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    tps = min(480, tps * 2)
                elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    tps = max(1, tps // 2)
                elif k in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                    aba = int(ev.unicode) if ev.unicode.isdigit() else aba
                elif k == pygame.K_b:
                    sim.seres[sel].receber_bencao()
                elif k == pygame.K_s and salvar:
                    salvar(sim)
                    mon.add(sim.mundo.tick, "INFO", "mundo salvo")
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.pos[0] < MAPA_W and ev.pos[1] < MAPA_H:
                cx, cy = ev.pos[0] // CEL, ev.pos[1] // CEL
                perto = min(sim.seres, key=lambda s: abs(s.x - cx) + abs(s.y - cy))
                sel = perto.id
        if not pausado:
            acum += dt * tps
            passos = int(acum)
            acum -= passos
        for _ in range(min(passos, 60)):
            t0 = time.perf_counter()
            try:
                sim.passo()
                mon.checar(sim)
            except Exception as e:
                pausado = True
                aba = 3
                mon.add(sim.mundo.tick, "ERRO", f"{type(e).__name__}: {e}")
                for linha in traceback.format_exc().splitlines()[-8:]:
                    mon.add(sim.mundo.tick, "ERRO", "   " + linha)
                break
            mon.tempo_ms.append((time.perf_counter() - t0) * 1000)
        desenhar(tela, fonte, fonte_p, sim, mon, aba, pausado, sel, tps)
        pygame.display.flip()
    pygame.quit()


def desenhar(tela, fonte, fonte_p, sim, mon, aba, pausado, sel, tps):
    m = sim.mundo
    tela.fill((20, 20, 20))
    # ---- tabuleiro xadrez com vértices ----
    noite = m.noite
    for y in range(ALTURA):
        for x in range(LARGURA):
            claro = (x + y) % 2 == 0
            c = (200, 200, 200) if claro else (160, 160, 160)
            if noite:
                c = tuple(int(v * 0.55) for v in c)
            r = (x * CEL, y * CEL, CEL, CEL)
            pygame.draw.rect(tela, c, r)
            t = m.tipo[y, x]
            if t != M.VAZIO:
                cor = COR_TERRENO[t] if (m.qtd[y, x] > 0 or t == M.AGUA) else (100, 100, 100)
                pygame.draw.rect(tela, cor, (x * CEL + 3, y * CEL + 3, CEL - 6, CEL - 6))
    for x in range(LARGURA + 1):
        pygame.draw.line(tela, (90, 90, 90), (x * CEL, 0), (x * CEL, MAPA_H))
    for y in range(ALTURA + 1):
        pygame.draw.line(tela, (90, 90, 90), (0, y * CEL), (MAPA_W, y * CEL))
    for c in m.casas:
        r = (c.x * CEL + 1, c.y * CEL + 1, CEL - 2, CEL - 2)
        pygame.draw.rect(tela, (150, 90, 30) if c.completa else (150, 90, 30), r, 0 if c.completa else 2)
        _txt(tela, fonte_p, "H" if c.completa else f"{c.progresso}", c.x * CEL + 4, c.y * CEL + 3, (255, 255, 255))
    for (x, y) in m.livros:
        pygame.draw.rect(tela, (255, 255, 255), (x * CEL + 4, y * CEL + 3, CEL - 8, CEL - 6))
        _txt(tela, fonte_p, "B", x * CEL + 5, y * CEL + 3, (0, 0, 0))
    # ---- linhas de interação social ----
    for s in sim.seres:
        if s.ultima_acao in ("conversar", "presentear", "propor_troca", "propor_casamento", "ensinar",
                             "roubar", "desabafar", "dar_livro") and s.alvo_social is not None:
            o = s.alvo_social
            cor = (255, 60, 60) if s.ultima_acao == "roubar" else (255, 255, 0)
            pygame.draw.line(tela, cor, (s.x * CEL + CEL // 2, s.y * CEL + CEL // 2),
                             (o.x * CEL + CEL // 2, o.y * CEL + CEL // 2), 2)
    # ---- pontinhos + caixa de interação ----
    for s in sim.seres:
        cx, cy = s.x * CEL + CEL // 2, s.y * CEL + CEL // 2
        if s.conjuge is not None:
            pygame.draw.circle(tela, (255, 215, 0), (cx, cy), 9, 2)
        pygame.draw.circle(tela, cor_ser(s), (cx, cy), 6)
        pygame.draw.circle(tela, (0, 0, 0), (cx, cy), 6, 1)
        if s.id == sel:
            pygame.draw.circle(tela, (255, 255, 255), (cx, cy), 12, 1)
        acao = CURTO.get(s.ultima_acao, s.ultima_acao)
        if s.ultima_acao in ("conversar", "presentear", "propor_troca", "propor_casamento", "ensinar",
                             "roubar", "desabafar", "dar_livro") and s.alvo_social:
            acao += f">{s.alvo_social.nome}"
        rotulo = f"{s.nome}: {acao}{'' if s.sucesso else ' X'}"
        img = fonte_p.render(rotulo, True, (0, 0, 0))
        bx = min(max(0, cx + 8), MAPA_W - img.get_width() - 4)
        by = max(0, cy - 22)
        fundo = (255, 255, 255) if s.mente.tristeza < 0.45 else (170, 190, 255)
        pygame.draw.rect(tela, fundo, (bx, by, img.get_width() + 4, 14))
        pygame.draw.rect(tela, cor_ser(s), (bx, by, img.get_width() + 4, 14), 1)
        tela.blit(img, (bx + 2, by + 1))

    # ---- barra de status ----
    ms = np.mean(mon.tempo_ms) if mon.tempo_ms else 0
    n_bugs = sum(1 for b in mon.bugs if b[1] in ("BUG", "ERRO"))
    status = (f"dia {m.dia} hora {m.hora:3d} {'NOITE' if noite else 'dia'} {'INVERNO' if m.inverno else ''} | tick {m.tick} | {tps} ticks/s | "
              f"{ms:.2f} ms/tick | bugs {n_bugs} | {'PAUSADO' if pausado else 'rodando'}")
    _txt(tela, fonte, status, 6, MAPA_H + 4, (255, 255, 120))
    _txt(tela, fonte_p, "ESPAÇO pausa | N passo | +/- velocidade | 1 eventos 2 técnico 3 bugs 4 estatísticas | "
                        "clique = selecionar | B abençoar | S salvar | ESC", 6, MAPA_H + 22, (160, 160, 160))
    # ---- ser selecionado (embaixo do mapa) ----
    s = sim.seres[sel]
    mt = s.mente
    y0 = MAPA_H + 42
    _txt(tela, fonte, f"{s.nome} ({s.sexo})  pos ({s.x},{s.y})  saúde {s.saude:.2f}  bem {s.bem:.2f}  "
                      f"cônjuge {sim.seres[s.conjuge].nome if s.conjuge is not None else '-'}", 6, y0, cor_ser(s))
    for i, (n, v) in enumerate(zip(NECESSIDADES + ["tristeza", "alegria", "sentido"],
                                   list(s.nec) + [mt.tristeza, mt.alegria, mt.sentido])):
        _txt(tela, fonte_p, n, 6 + i * 105, y0 + 18)
        _barra(tela, 6 + i * 105, y0 + 32, 95, v, (200, 80, 80) if n == "tristeza" else (80, 200, 80))
    inv = " ".join(f"{ITENS[i]}:{q}" for i, q in enumerate(s.inv) if q) or "-"
    c = s.casa_ref()
    est = " ".join(f"{ITENS[i]}:{q}" for i, q in enumerate(c.estoque) if q) if c is not None else ""
    _txt(tela, fonte_p, f"inventário ({int(s.inv.sum())}/{s.capacidade()}): {inv}" + (f"   | em casa: {est}" if est else ""),
         6, y0 + 46)
    _txt(tela, fonte_p, f"pensa: {s.pensamento}", 6, y0 + 62)
    perg = list(mt.perguntas.values())
    _txt(tela, fonte_p, f"pergunta: {perg[0] if perg else '-'}"[:140], 6, y0 + 78, (200, 160, 255))
    _txt(tela, fonte_p, f"livros: {len(s.livros)} (lidos {len(s.lidos)})  receitas {len(s.receitas)}  ideias "
                        f"{' '.join(f'{k}{100 * v:.0f}%' for k, v in sorted(mt.forca.items(), key=lambda z: -z[1]) if v >= 0.05) or '-'}"
                        f"  crenças {len(mt.crencas)}", 6, y0 + 94)
    rel = "  ".join(f"{sim.seres[j].nome}: af {r[0]:+.2f} conf {r[1]:.2f} atr {r[2]:.2f}" for j, r in s.rel.items())
    _txt(tela, fonte_p, f"relações: {rel}", 6, y0 + 110)
    tr = " ".join(f"{k[:3]}{v:.1f}" for k, v in s.tracos.items())
    fe = (f"CRÊ ({100 * mt.f('fe'):.0f}%)" if "fe" in mt.ideias else
          (f"duvida ({100 * mt.f('fe'):.0f}%)" if mt.duvidou or mt.f("fe") > 0 else "não conhece"))
    _txt(tela, fonte_p, f"personalidade: {tr}   temperatura {s.temperatura:.2f}   fé: {fe}  bênçãos {mt.bencaos}",
         6, y0 + 126)
    fam = []
    if s.pais:
        fam.append("filho(a) de " + " e ".join(sim.seres[p].nome for p in s.pais) + ("" if s.adulto else " (criança)"))
    if s.filhos:
        fam.append("filhos: " + ", ".join(sim.seres[f].nome for f in s.filhos))
    if s.gravidez is not None:
        fam.append(f"GRÁVIDA de {sim.seres[s.gravidez[0]].nome}")
    sd = f"saudade {mt.saudade:.2f}" + (f" de {sim.seres[mt.saudade_de].nome}" if mt.saudade_de is not None else "")
    _txt(tela, fonte_p, f"{sd}   ciúme {mt.ciume:.2f}   medo {mt.medo:.2f}   abrigo {s.abrigo():.0%}   " + "  |  ".join(fam),
         6, y0 + 142, (255, 180, 200))
    real, acha, tot = mt.memoria.resumo_verdade()
    ult = max(mt.memoria.itens, key=lambda m: m.ultima_vez, default=None)
    lemb = ult.como_ele_lembra() if ult is not None and ult.ultima_vez > -9999 else "-"
    _txt(tela, fonte_p, f"memórias {tot}: ele acha que viveu {acha}, de verdade viveu {real} (só você sabe)   "
                        f"última lembrança: {lemb}"[:170], 6, y0 + 158, (180, 220, 255))
    if s.internet is not None or s.saberes:
        if s.internet is not None:
            busca = f'procurando "{s.pesquisa["termo"]}"' if s.pesquisa else "-"
            net = (f"INTERNET: {s.pesquisas} páginas lidas   agora: {busca}   "
                   f"palavras que achou: {', '.join(sorted(s.vocab, key=s.vocab.get, reverse=True)[:6])}")
        else:
            net = f"sabe {len(s.saberes)} coisa(s) da internet que ouviu de outros"
        _txt(tela, fonte_p, net[:170], 6, y0 + 174, (150, 255, 200))

    # ---- painel lateral ----
    px = MAPA_W + 8
    pygame.draw.rect(tela, (30, 30, 36), (MAPA_W, 0, PAINEL_W, TELA_H))
    nomes_aba = {1: "EVENTOS", 2: "TÉCNICO", 3: "BUGS / AVISOS", 4: "ESTATÍSTICAS"}
    _txt(tela, fonte, f"[{aba}] {nomes_aba[aba]}", px, 6, (255, 255, 120))
    linhas = []
    if aba == 1:
        for d, h, tipo, txt in sim.eventos[-60:]:
            linhas.append((f"d{d} h{h:3d} [{tipo}] {txt}", (220, 220, 220)))
    elif aba == 2:
        for o in sim.seres:
            c = o.cerebro
            linhas.append((f"== {o.nome}  ação: {o.ultima_acao}  ok={o.sucesso}", cor_ser(o)))
            if c.memoria is not None:
                _, a, p, v = c.memoria
                top = np.argsort(p)[::-1][:4]
                linhas.append(("   probs: " + "  ".join(f"{ACOES[i]} {p[i]:.2f}" for i in top), (200, 200, 200)))
                ent = -float(np.sum(p[p > 0] * np.log(p[p > 0]))) / np.log(N_ACOES)
                linhas.append((f"   V(crítico) {v:+.2f}  surpresa {c.ultimo_delta if c.ultimo_delta is not None else 0:+.2f}"
                               f"  incerteza {ent:.2f}  recompensa {c.recompensa:+.3f}", (200, 200, 200)))
            linhas.append((f"   |Wo| {np.abs(c.Wo).mean():.3f}  oculto {np.round(c.h[:6], 2)}", (150, 150, 150)))
            linhas.append((f"   costume {mt_val(o.mente.costume)}  agora {mt_val(o.mente.agora)}  causa: {o.mente.causa}",
                           (150, 150, 150)))
            mais = ", ".join(f"{k}:{v}" for k, v in o.cont.most_common(5))
            linhas.append((f"   mais faz: {mais}", (150, 150, 150)))
            linhas.append((f"   perguntas {len(o.mente.perguntas)} respostas {len(o.mente.respostas)} "
                           f"episódios {len(o.mente.episodios)}", (150, 150, 150)))
    elif aba == 3:
        cores = {"ERRO": (255, 80, 80), "BUG": (255, 140, 80), "AVISO": (255, 220, 100), "INFO": (140, 200, 255)}
        if not mon.bugs:
            linhas.append(("Nenhum bug detectado até agora.", (120, 255, 120)))
            linhas.append(("Verificações a cada tick: necessidades em [0,1], inventário >= 0,", (150, 150, 150)))
            linhas.append(("capacidade, pesos do cérebro, ninguém na água, casamento recíproco,", (150, 150, 150)))
            linhas.append(("ser preso, ações falhando demais, tristeza saturada, exceções.", (150, 150, 150)))
        for t, nivel, txt in list(mon.bugs)[-60:]:
            linhas.append((f"t{t} {nivel}: {txt}", cores.get(nivel, (220, 220, 220))))
    else:
        st = sim.stats
        for k, v in sorted(st.items(), key=lambda kv: -kv[1]):
            linhas.append((f"{k:<18} {v}", (220, 220, 220)))
    # quebra de linha e corte para caber no painel
    larg = (PAINEL_W - 16) // 7
    y = 28
    saida = []
    for txt, cor in linhas:
        while len(txt) > larg:
            saida.append((txt[:larg], cor))
            txt = "    " + txt[larg:]
        saida.append((txt, cor))
    caber = (TELA_H - 34) // 14
    for txt, cor in saida[-caber:] if aba in (1, 3) else saida[:caber]:
        _txt(tela, fonte_p, txt, px, y, cor)
        y += 14


def mt_val(v):
    return f"{v:.3f}" if v is not None else "-"
