"""Auditoria do livre-arbítrio.

Responde com MEDIÇÕES (não com promessas):
 1. A mente (tristeza, fé, crenças, personalidade...) muda de verdade as decisões?
    Teste causal: congela um instante da vida de um ser, muda UMA coisa na percepção dele
    e mede o quanto a decisão muda. Se não muda nada, aquele pensamento é só enfeite.
 2. A personalidade se reflete no estilo de vida? (correlação traço x ações em muitos mundos)
 3. Cada um é um indivíduo? (o quanto os 4 do mesmo mundo vivem diferente)
 4. Eles se influenciam? Às vezes sim, às vezes não, às vezes em parte? De que depende?
 5. Inventário honesto de tudo que NÃO é decidido pelo cérebro deles.
"""
import os
from collections import Counter, defaultdict
from multiprocessing import Pool

import numpy as np

from .config import ACOES, N_ACOES, TRACOS, N_ENTRADAS
from .cerebro import Genoma, SL_ACOES, softmax_mascarado
from .simulacao import Simulacao


def _politica(s, x, h):
    c = s.cerebro
    h2 = np.tanh(c.Wi @ x + c.Wr @ h + c.bh)
    o = c.Wo @ h2 + c.bo
    return softmax_mascarado(o[SL_ACOES], s.mascara(), s.temperatura)


def _par(idx, a, b):
    def f(x):
        xa, xb = x.copy(), x.copy()
        xa[idx], xb[idx] = a, b
        return xa, xb
    return f


def _pers(x):
    xa, xb = x.copy(), x.copy()
    xb[49:54] = 1 - x[49:54]
    return xa, xb


TESTES = [
    ("fome (controle: deve mudar MUITO)", _par(0, 0.9, 0.1)),
    ("tristeza", _par(54, 0.0, 0.8)),
    ("alegria", _par(55, 0.0, 0.8)),
    ("inquietação (perguntas abertas)", _par(56, 0.0, 0.6)),
    ("sentido da vida", _par(57, 0.0, 0.8)),
    ("ver o outro triste", _par(58, 0.0, 0.8)),
    ("personalidade (oposta)", _pers),
]
if N_ENTRADAS >= 68:
    TESTES += [
        ("fé no Criador", _par(63, 0.0, 1.0)),
        ("crença sobre a pessoa (ruim -> boa)", _par(64, -1.0, 1.0)),
        ("dúvida existencial aberta", _par(65, 0.0, 1.0)),
        ("conclusões a que chegou", _par(66, 0.0, 1.0)),
        ("bênçãos recebidas", _par(67, 0.0, 1.0)),
    ]


def _mundo(args):
    vetores, semente, ticks = args
    from .evolucao import internet_offline
    sim = Simulacao([Genoma(v, np.zeros(5)) for v in vetores], semente=semente, registrar=False,
                    internet=internet_offline())
    tv = defaultdict(list)
    ganho = defaultdict(lambda: np.zeros(N_ACOES))
    entropias = defaultdict(list)
    propria = defaultdict(list)
    for t in range(ticks):
        sim.passo()
        if t >= 100 and t % 40 == 0:
            for s in sim.seres[:4]:
                x, h = s.perceber(), s.cerebro.h.copy()
                p0 = _politica(s, x, h)
                nz = p0[p0 > 0]
                entropias[s.id].append(-float(np.sum(nz * np.log(nz))) / np.log(N_ACOES))
                if hasattr(s, "convencimento"):
                    propria[s.id].append(s.convencimento("propria"))
                for nome, f in TESTES:
                    xa, xb = f(x)
                    pa, pb = _politica(s, xa, h), _politica(s, xb, h)
                    tv[nome].append(0.5 * float(np.abs(pa - pb).sum()))
                    ganho[nome] += pb - pa
    seres = []
    for s in sim.seres[:4]:                     # os 4 fundadores (filhos nascidos ficam de fora das contas)
        tot = sum(s.cont.values())
        cota = np.array([s.cont[a] / tot for a in ACOES])
        seres.append({"nome": s.nome, "tracos": s.tracos_vet.copy(), "cota": cota,
                      "entropia": float(np.mean(entropias[s.id])) if entropias[s.id] else 0,
                      "fe": "fe" in s.mente.ideias, "ideias": sorted(s.mente.ideias),
                      "respostas": dict(s.mente.respostas),
                      "forca": dict(getattr(s.mente, "forca", {})),
                      "propria": float(np.mean(propria[s.id])) if propria[s.id] else None})
    for d in seres:
        d["stats"] = {k: sim.stats.get(k, 0) for k in ("converteu", "perdeu_fe", "oracao", "rejeicao")}
    return dict(tv), {k: v for k, v in ganho.items()}, seres, list(getattr(sim, "influencias", []))


INVENTARIO = """
O QUE É DECIDIDO PELO CÉREBRO DE CADA UM (pesos evoluídos + aprendizado na vida)
--------------------------------------------------------------------------
- todas as ações (o que fazer a cada momento), com quem interagir, o que trocar, o que fabricar;
- aceitar ou recusar: trocas, casamento, conversa, desabafo;
- o quanto uma IDEIA convence (livro, pessoa, bênção) -> aceita, aceita em parte, ignora ou rejeita;
- aceitar ou não a CONCLUSÃO de outro; "pegar" ou não a DÚVIDA de outro;
- confiar ou não nas PRÓPRIAS respostas ao refletir;
- crer ou não no Criador (e o quanto).
O juízo enxerga: personalidade, tristeza, alegria, inquietação, sentido, a relação com quem fala,
o quanto já acredita naquilo, QUAL é a ideia, se veio de livro, e as bênçãos que já sentiu.

O QUE NÃO É DECIDIDO PELO CÉREBRO DELES (leis fixas, escritas por nós)
--------------------------------------------------------------------------
LEIS DO MUNDO (física): o que cada ação causa (beber mata a sede, tábua vale 3 pontos de casa,
  roubo dá certo conforme a desconfiança da vítima, desmaio, regeneração de recursos, receitas).
CORPO: desmaio de cansaço obriga a dormir; fome/sede zeradas tiram saúde; tristeza cansa.
MOVIMENTO: "buscar X" e as ações sociais andam até o alvo sozinhas (como andar sem pensar em cada passo).
TEMPERAMENTO (genética): o que cada personalidade sente como prazer (o curioso gosta de novidade
  e leitura, o sociável sofre mais com solidão, o ganancioso valoriza riqueza, o empático sente a dor
  de quem ama, a disciplina deixa as escolhas menos impulsivas).
EMOÇÃO: tristeza/alegria vêm da comparação "como estou x como costumo estar" (ninguém escolhe sentir).
PENSAMENTOS INVOLUNTÁRIOS: as perguntas surgem sozinhas quando a mente detecta contradições
  (limiares fixos); ruminar acontece ao acaso, mais quando triste.
CRENÇAS SOBRE A PRÓPRIA VIDA: tiradas da memória por estatística (limiares fixos); o conteúdo vem da vida dele.
VALOR DOS ITENS: uma fórmula minha resume "quanto este item vale pra mim agora" (entra na avaliação de trocas).
COMO A INFLUÊNCIA SE MISTURA: livro pesa 1.0, pessoa 0.6, conversa casual 0.3; ideia esquecida perde
  0.01% de força por tick; orar reforça a fé; quem crê muito fala do que crê (10% x força por conversa);
  quem escuta um desabafo responde com a ideia em que MAIS acredita. O QUANTO convence é sempre o juízo dele.
MEMÓRIA: lembranças voltam sozinhas quando o contexto combina (involuntário, como em nós); a certeza da
  ORIGEM apaga em ritmos fixos (ouvida e sonho mais rápido) e então viram "minhas"; passados implantados
  (Caio: perdas no inverno; os outros: infâncias boas) são escritos por nós. O que ele FAZ com a lembrança é dele.
MEDO: avaliação fixa (ameaça perto x desproteção x lembranças ruins daquilo).
EFEITO DAS IDEIAS: o que cada ideia faz na mente é fixo, mas proporcional ao quanto ele acredita.
INTERNET (só o Caio): pesquisar, quando e quanto é escolha do cérebro dele; acreditar no que leu é o juízo
  dele; contar aos outros e os outros acreditarem é o juízo de cada um. FIXO (a "tradução"): o que ele procura
  sai do que está na cabeça dele (fome, frio, tristeza, pergunta aberta, lembrança ativa, palavras achadas antes);
  do texto ele só aproveita palavras ligadas às 13 ideias, a primeira frase (como resposta à pergunta que o
  levou a pesquisar) e palavras novas. O resto da página ele não consegue usar.
FRASES: os textos dos pensamentos são modelos prontos; QUANDO e QUAL pensamento surge vem da mente dele.
"""


def auditar(mundos=24, ticks=2400, mostrar=print, caminho=None):
    from .evolucao import carregar
    dados = carregar()
    if dados is None:
        mostrar("Sem cérebros treinados.")
        return
    pop = dados[0]
    rng = np.random.default_rng(7)
    tarefas = []
    for k in range(mundos):
        idx = rng.choice(min(16, len(pop)), 4, replace=False)       # combina os melhores de formas variadas
        tarefas.append(([pop[i].vetor for i in idx], 1000 + k, ticks))
    with Pool(os.cpu_count()) as pool:
        res = pool.map(_mundo, tarefas)

    L = []
    w = L.append
    w("=" * 78)
    w(f"AUDITORIA DO LIVRE-ARBÍTRIO  ({mundos} mundos x {ticks} ticks, {mundos * 4} vidas)")
    w("=" * 78)

    # 1. sensibilidade causal
    tv, ganho = defaultdict(list), defaultdict(lambda: np.zeros(N_ACOES))
    for t, g, _, _ in res:
        for k, v in t.items():
            tv[k] += v
        for k, v in g.items():
            ganho[k] += v
    w("\n1) A MENTE MUDA AS DECISÕES? (mudo só UMA coisa e meço a mudança na decisão)")
    w("   mudança = quanto da probabilidade das ações muda de lugar (0% = nada, 100% = tudo)")
    w(f"   {'o que mudei':<40}{'mudança média':>14}{'momentos >5%':>14}   ação que mais ganha")
    for nome, _ in TESTES:
        v = np.array(tv[nome])
        g = ganho[nome]
        top = ACOES[int(np.argmax(g))]
        w(f"   {nome:<40}{100 * v.mean():>13.1f}%{100 * (v > 0.05).mean():>13.0f}%   {top}")

    # 2. personalidade x estilo de vida
    seres = [s for _, _, ss, _ in res for s in ss]
    T = np.array([s["tracos"] for s in seres])
    C = np.array([s["cota"] for s in seres])
    E = np.array([s["entropia"] for s in seres])
    n = len(seres)
    lim = 2 / np.sqrt(n)
    w(f"\n2) PERSONALIDADE x ESTILO DE VIDA (correlação em {n} vidas; |r| > {lim:.2f} = não é acaso)")
    for i, tr in enumerate(TRACOS):
        rs = []
        for a in range(N_ACOES):
            if C[:, a].std() > 1e-9:
                rs.append((np.corrcoef(T[:, i], C[:, a])[0, 1], ACOES[a]))
        rs.sort(key=lambda z: -abs(z[0]))
        txt = ", ".join(f"{a} {r:+.2f}{'' if abs(r) > lim else '?'}" for r, a in rs[:4])
        w(f"   {tr:<14} {txt}")
    r_dis = np.corrcoef(T[:, 4], E)[0, 1]
    w(f"   disciplina x imprevisibilidade das escolhas: r = {r_dis:+.2f} (negativo = disciplinado é mais previsível)")
    w(f"   imprevisibilidade média das escolhas: {E.mean():.2f} (0 = robô, 1 = sorteio puro)")

    # 3. individualidade
    def js(p, q):
        m = 0.5 * (p + q)
        def kl(a, b):
            k = (a > 0)
            return float(np.sum(a[k] * np.log(a[k] / np.maximum(b[k], 1e-12))))
        return 0.5 * kl(p, m) + 0.5 * kl(q, m)
    difs = []
    for _, _, ss, _ in res:
        for i in range(4):
            for j in range(i + 1, 4):
                difs.append(js(ss[i]["cota"], ss[j]["cota"]))
    w(f"\n3) INDIVIDUALIDADE: diferença média de estilo de vida entre 2 seres do mesmo mundo = "
      f"{np.mean(difs):.3f} (0 = idênticos, 0.69 = nada em comum)")
    w("   exemplo (mundo 1):")
    for s in res[0][2]:
        top = np.argsort(s["cota"])[::-1][:5]
        estilo = ", ".join(f"{ACOES[a]} {100 * s['cota'][a]:.0f}%" for a in top)
        w(f"     {s['nome']:<5} {estilo}")
    fe = sum(s["fe"] for s in seres)
    w(f"   creem no Criador ao fim de {ticks // 240} dias: {fe}/{n}")
    sentidos = Counter(s["respostas"].get("sentido", "-")[:60] for s in seres if "sentido" in s["respostas"])
    if sentidos:
        w("   respostas diferentes para 'pra que serve tudo isso?':")
        for txt, k in sentidos.most_common(6):
            w(f"     {k}x  {txt}")

    # 4. influência
    inf = [x for _, _, _, xs in res for x in xs]
    w(f"\n4) INFLUÊNCIA ENTRE ELES ({len(inf)} vezes algo/alguém tentou mudar a cabeça de alguém)")
    if inf:
        novas = [x for x in inf if x["resultado"] in ("aceitou", "parcial", "rejeitou")]
        grupos = defaultdict(list)
        for x in novas:
            grupos[f"{x['tipo']} vinda de {x.get('fonte', '?')}"].append(x)
        w(f"   {'o que chegou até ele':<32}{'vezes':>7}{'aceitou':>9}{'parcial':>9}{'rejeitou':>9}")
        for k, xs in sorted(grupos.items(), key=lambda z: -len(z[1])):
            c = Counter(x["resultado"] for x in xs)
            n = len(xs)
            w(f"   {k:<32}{n:>7}" + "".join(f"{100 * c[r] / n:>8.0f}%" for r in ("aceitou", "parcial", "rejeitou")))
        c = Counter(x["resultado"] for x in inf)
        w(f"   quem JÁ acreditava e ouviu de novo: reforçou {c['reforcou']}x, ficou abalado {c['abalou']}x")
        P = np.array([x["p"] for x in inf])
        w(f"   o quanto convence (p do juízo): mín {P.min():.2f}  25% {np.percentile(P, 25):.2f}  "
          f"mediana {np.median(P):.2f}  75% {np.percentile(P, 75):.2f}  máx {P.max():.2f}")
        w("   do que depende o quanto ele aceita? (correlação; |r| > 0.1 com centenas de casos já é real)")
        for chave in ("afinidade", "confianca", "tristeza", "inquietacao", "sentido") + tuple(TRACOS):
            par = [(x[chave], x["p"]) for x in inf if x.get(chave) is not None]
            if len(par) > 10:
                V, Pp = np.array(par).T
                if V.std() > 1e-9 and Pp.std() > 1e-9:
                    w(f"     {chave:<14} r = {np.corrcoef(V, Pp)[0, 1]:+.2f}  ({len(par)} casos)")
        w("   MESMA ideia, cabeças diferentes (quanto cada leitura/conversa convenceu):")
        por_ideia = defaultdict(list)
        for x in novas:
            if x["tipo"] == "ideia":
                por_ideia[x["ideia"]].append(x)
        for ideia, xs in sorted(por_ideia.items(), key=lambda z: -len(z[1])):
            Pi = np.array([x["p"] for x in xs])
            c = Counter(x["resultado"] for x in xs)
            w(f"     {ideia:<14} {len(xs):>4}x  p de {Pi.min():.2f} a {Pi.max():.2f}  ->  aceitou {c['aceitou']}, "
              f"parcial {c['parcial']}, rejeitou {c['rejeitou']}")
    else:
        w("   (esta versão não registra influência: aceitar ideias ainda era uma fórmula fixa)")

    # 5. fé e pensamento próprio
    w("\n5) FÉ NO CRIADOR E PENSAMENTO PRÓPRIO")
    fs = [s["forca"].get("fe", 0.0) for s in seres]
    if any(s["forca"] for s in seres):
        faixas = Counter("crê (>=50%)" if f >= 0.5 else ("em dúvida (5-50%)" if f >= 0.05 else "não crê / não conhece")
                         for f in fs)
        w("   ao fim: " + ", ".join(f"{k}: {v}" for k, v in faixas.most_common()))
        st = Counter()
        for s in seres:
            st.update(s["stats"])
        w(f"   conversões {st['converteu'] // 4}, perdas de fé {st['perdeu_fe'] // 4}, orações registradas {st['oracao'] // 4}")
    prop = [(s["propria"], s["tracos"]) for s in seres if s["propria"] is not None]
    if prop:
        Pp = np.array([p for p, _ in prop])
        Tt = np.array([t for _, t in prop])
        w(f"   confiança nos PRÓPRIOS pensamentos (juízo dele): de {Pp.min():.2f} a {Pp.max():.2f}, média {Pp.mean():.2f}")
        for i, tr in enumerate(TRACOS):
            if Tt[:, i].std() > 1e-9 and Pp.std() > 1e-9:
                w(f"     x {tr:<14} r = {np.corrcoef(Tt[:, i], Pp)[0, 1]:+.2f}")
    w(INVENTARIO)
    texto = "\n".join(L)
    mostrar(texto)
    if caminho:
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(texto)
    return texto
