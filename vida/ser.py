"""Um ser vivo independente.

Ele só tem: um corpo (posição, necessidades, inventário), percepção limitada
(visão de raio 5 + memória do que já viu), relações com os outros e um cérebro.
A cada tick o cérebro recebe a percepção e decide sozinho o que fazer.
"""
from collections import Counter
import numpy as np

from .config import (GRAVIDEZ_TICKS, ADULTO_DIAS, CHANCE_CONCEPCAO, MAX_POP, DURACAO_DIA,
                     ALTURA, LARGURA, RAIO_VISAO, CAPACIDADE, CAPACIDADE_CESTA, QUEBRA_FERRAMENTA, GASTO_ROUPA, ITENS, IDX, N_ITENS,
                     RECEITAS, LISTA_RECEITAS, N_RECEITAS, VALOR_ITEM, VALOR_CASA, CASA_CUSTO,
                     MATERIAL_CASA, NECESSIDADES, DECAIMENTO, TRACOS, ACOES, A, N_ACOES,
                     ACOES_SOCIAIS, FALAS, N_ENTRADAS, N_ENT_AVAL)
from .cerebro import idx_ideia_aval, Cerebro, SL_DAR, SL_QUERER, SL_RECEITA, SL_PESSOA
from .mente import Mente, RESPONDE, EXISTENCIAIS, clip01
from .livros import N_IDEIAS, LISTA_IDEIAS, Livro
from . import mundo as M
from . import internet as NET

TIPOS_RECURSO = [M.AGUA, M.ARVORE, M.ROCHA, M.ARBUSTO, M.OURO]
ACAO_RECURSO = {A["obter_agua"]: M.AGUA, A["obter_madeira"]: M.ARVORE, A["obter_pedra"]: M.ROCHA,
                A["obter_comida"]: M.ARBUSTO, A["obter_ouro"]: M.OURO}
LOG_CAP = np.log1p(CAPACIDADE)
FOME, SEDE, ENERGIA, SOCIAL, CONFORTO = range(5)


def cheb(ax, ay, bx, by):
    return max(abs(ax - bx), abs(ay - by))


class Ser:
    def __init__(self, ident, nome, sexo, genoma, tracos, sim, aprender=True):
        self.id, self.nome, self.sexo = ident, nome, sexo
        self.sim = sim
        self.genoma = genoma
        self.cerebro = Cerebro(genoma, aprender)
        self.tracos_vet = np.asarray(tracos, np.float64)
        self.tracos = dict(zip(TRACOS, self.tracos_vet))
        self.rng = np.random.default_rng(int(sim.rng.integers(1 << 31)))
        self.x, self.y = sim.mundo.posicao_inicial(self.rng)

        self.nec = np.full(5, 0.8)
        self.saude = 1.0
        self.inv = np.zeros(N_ITENS, np.int32)
        self.receitas = set()                 # índices de LISTA_RECEITAS que conhece
        self.rel = {}                         # id -> np.array([afinidade, confiança, atração])
        self.conjuge = None
        self.casa = None
        self.vivo = True

        self.mem_tipo = np.full((ALTURA, LARGURA), -1, np.int8)
        self.mem_qtd = np.zeros((ALTURA, LARGURA), np.float32)
        self.alvo_exp = None
        self.alvo_social = None
        self._prox_cache = {}

        t = self.tracos
        pesos = np.array([1.0, 1.0, 0.8, 0.3 + 0.9 * t["sociabilidade"], 0.5])
        self.pesos_nec = pesos / pesos.sum()
        self.temp_base = 1.3 - 0.6 * t["disciplina"]     # quanto "imprevisível" ele é

        self.bem = 0.6
        self.soma_bem = 0.0
        self.ticks_vivo = 0
        self.ultima_acao = "descansar"
        self.sucesso = True
        self.bonus = 0.0
        self.pensamento = ""
        self.cont = Counter()
        self.pratica = {}                     # tipo de recurso -> quantas vezes já coletou
        self.livros = []                      # livros que carrega
        self.leitura = {}                     # livro -> páginas lidas
        self.lidos = set()
        self.livros_vistos = set()            # onde ele viu livros no chão
        self.escrevendo = None                # páginas já escritas do livro atual
        # família
        self.pais = ()                        # (mãe, pai); os 4 fundadores não têm
        self.filhos = []
        self.nasceu = sim.mundo.tick
        self.gravidez = None                  # (id do pai, tick em que começou)
        # internet (só o Caio recebe uma; ver vida/internet.py)
        self.internet = None
        self.pesquisa = None                  # a página que ele está procurando / lendo
        self.vocab = {}                       # palavras que ele encontrou na internet -> interesse
        self.saberes = []                     # (lembrança, pergunta ligada): o que leu e pode contar
        self.pesquisas = 0
        self.paginas_lidas = set()
        self.mente = Mente(self)
        self.ver()

    # ================= percepção =================
    def ver(self):
        r = RAIO_VISAO
        y0, y1 = max(0, self.y - r), min(ALTURA, self.y + r + 1)
        x0, x1 = max(0, self.x - r), min(LARGURA, self.x + r + 1)
        novos = int((self.mem_tipo[y0:y1, x0:x1] < 0).sum())
        m = self.sim.mundo
        self.mem_tipo[y0:y1, x0:x1] = m.tipo[y0:y1, x0:x1]
        self.mem_qtd[y0:y1, x0:x1] = m.qtd[y0:y1, x0:x1]
        self._prox_cache = {}
        for (bx, by) in list(self.livros_vistos):
            if x0 <= bx < x1 and y0 <= by < y1 and (bx, by) not in m.livros:
                self.livros_vistos.discard((bx, by))
        for (bx, by) in m.livros:
            if x0 <= bx < x1 and y0 <= by < y1:
                self.livros_vistos.add((bx, by))
        if novos:
            self.bonus += 0.003 * self.tracos["curiosidade"] * novos

    def mais_proximo(self, tipo):
        """Recurso conhecido (pela memória) mais próximo."""
        if tipo in self._prox_cache:
            return self._prox_cache[tipo]
        idx = np.flatnonzero((self.mem_tipo.ravel() == tipo) & (self.mem_qtd.ravel() > 0))
        res = None
        if len(idx):
            d = np.maximum(np.abs(M.XF[idx] - self.x), np.abs(M.YF[idx] - self.y))
            k = int(np.argmin(d))
            res = (int(d[k]), int(M.XF[idx[k]]), int(M.YF[idx[k]]))
        self._prox_cache[tipo] = res
        return res

    def casa_ref(self):
        if self.casa is not None and self.casa.completa:
            return self.casa
        if self.conjuge is not None:
            c = self.sim.seres[self.conjuge].casa
            if c is not None and c.completa:
                return c
        return self.casa

    def em_casa(self):
        c = self.casa_ref()
        return c is not None and c.completa and (c.x, c.y) == (self.x, self.y)

    @property
    def temperatura(self):
        return self.temp_base * (1 - 0.15 * self.mente.f("liberdade"))   # quem crê na liberdade escolhe com calma

    def perceber(self):
        x = np.zeros(N_ENTRADAS)
        x[0:5] = self.nec
        x[5] = self.saude
        x[6:18] = np.log1p(self.inv[:12]) / LOG_CAP
        i = 18
        for t in TIPOS_RECURSO:
            p = self.mais_proximo(t)
            if p is not None:
                x[i], x[i + 1] = 1 / (1 + p[0]), 1
            i += 2
        c = self.casa_ref()                                   # 28
        if c is not None:
            x[28] = float(c.completa)
            x[29] = float(not c.completa)
            x[30] = c.progresso / CASA_CUSTO
            x[31] = 1 / (1 + cheb(self.x, self.y, c.x, c.y))
            x[32] = float(self.em_casa())
        o = self.alvo_social                                  # 33
        if o is not None:
            d = cheb(self.x, self.y, o.x, o.y)
            r = self.rel[o.id]
            x[33], x[34] = 1 / (1 + d), float(d <= 1)
            x[35], x[36], x[37] = r
            x[38] = float(self.conjuge == o.id)
        if self.conjuge is not None:
            s = self.sim.seres[self.conjuge]
            x[39] = 1
            x[40] = 1 / (1 + cheb(self.x, self.y, s.x, s.y))
        x[41] = len(self.receitas) / N_RECEITAS              # 41
        x[42] = float(self._receitas_possiveis().any())
        m = self.sim.mundo
        ang = 2 * np.pi * m.hora / 240
        x[43], x[44], x[45] = np.sin(ang), np.cos(ang), float(m.noite)
        x[46] = float(self.sucesso)
        x[47] = np.tanh(self.cerebro.recompensa)
        x[48] = 1.0 if self.sexo == "M" else 0.0
        x[49:54] = self.tracos_vet           # ele "sabe" quem é
        mt = self.mente                       # o que ele sente por dentro
        x[54], x[55], x[56], x[57] = mt.tristeza, mt.alegria, mt.inquietacao, mt.sentido
        if o is not None:
            x[58] = o.mente.tristeza          # dá pra ver quando o outro está triste
            x[64] = (1.0 if ("pessoa_bom", o.id) in mt.crencas else
                     -1.0 if ("pessoa_ruim", o.id) in mt.crencas else 0.0)   # o que ele CONCLUIU sobre essa pessoa
        x[59] = sum(mt.forca.values()) / N_IDEIAS
        x[60] = float(self._livro_para_ler() is not None)
        lv = self._livro_mais_proximo()
        x[61] = 1 / (1 + lv[0]) if lv else 0.0
        x[62] = np.log1p(self.inv[IDX["papel"]]) / LOG_CAP
        # o CONTEÚDO da mente também chega ao cérebro (não só "quantas ideias")
        x[63] = mt.f("fe")                                   # o quanto crê no Criador
        x[65] = float(any(k in mt.perguntas for k in EXISTENCIAIS))   # angústia existencial aberta
        x[66] = min(1.0, len(mt.respostas) / 5)              # conclusões a que chegou
        x[67] = min(1.0, mt.bencaos / 3)                     # bênçãos que já sentiu
        ang = 2 * np.pi * m.estacao                          # o ano: ele pode aprender a prever o inverno
        x[68], x[69], x[70] = np.sin(ang), np.cos(ang), float(m.inverno)
        x[71] = self.inv.sum() / self.capacidade()           # o quanto está carregado
        if c is not None:
            x[72] = np.log1p(c.estoque[IDX["comida"]] + c.estoque[IDX["refeicao"]]) / LOG_CAP
        x[73], x[74] = mt.saudade, mt.ciume                  # sentimentos de amor
        x[75] = float(self.gravidez is not None or (self.conjuge is not None and
                                                     self.sim.seres[self.conjuge].gravidez is not None))
        x[76] = 0.0 if self.adulto else 1.0                  # ainda é criança
        x[77], x[78] = mt.memoria.ativa_val, mt.memoria.ativa_int   # a lembrança que está na cabeça
        x[79] = mt.medo
        x[80] = float("verdade" in mt.perguntas)             # duvidando das próprias lembranças
        x[81] = float(self.internet is not None)             # tem internet (só o Caio)
        p = self.pesquisa
        x[82] = float(p is not None and p["res"] is not None and "erro" not in p["res"])  # página aberta
        return x

    def avaliar_medo(self):
        """MEDO por avaliação: o quanto uma ameaça está perto x o quanto estou desprotegido x o que eu lembro.
        Ninguém diz 'tenha medo do inverno': quem lembra de perder alguém no frio sente mais."""
        m = self.sim.mundo
        from .config import ANO_DIAS, INVERNO_DIAS
        if m.inverno:
            perto = 1.0
        else:
            falta = (ANO_DIAS - INVERNO_DIAS) - ((m.dia - 1) % ANO_DIAS) - m.hora / DURACAO_DIA
            perto = float(np.clip(1 - falta / 3, 0, 1))
        c = self.casa_ref()
        protecao = 1.0 if c is not None else max(self.abrigo(), 0.5 if self.inv[IDX["roupa"]] else 0.0)
        comida = self.inv[IDX["comida"]] + self.inv[IDX["refeicao"]]
        if c is not None:
            comida += c.estoque[IDX["comida"]] + c.estoque[IDX["refeicao"]]
        vulner = 0.6 * (1 - protecao) + 0.4 * (1 - min(1.0, comida / 8))
        lembra = 0.0
        for lb in self.mente.memoria.itens:
            if lb.valencia < 0 and "inverno" in lb.contexto:
                crer = 1.0 if lb.fonte_crida == "vivida" else 0.5
                lembra = max(lembra, lb.intensidade * (0.4 + 0.6 * lb.certeza) * crer)
        medo = perto * vulner * (0.3 + 0.7 * lembra)
        if self.saude < 0.5:
            medo = max(medo, 1 - self.saude)
        return float(np.clip(medo, 0, 1))

    def _livro_para_ler(self):
        for lv in self.livros:
            if lv not in self.lidos:
                return lv
        return None

    def _livro_mais_proximo(self):
        if not self.livros_vistos:
            return None
        return min((cheb(self.x, self.y, bx, by), bx, by) for bx, by in self.livros_vistos)

    # ================= valores (o que cada coisa significa pra ELE agora) =================
    def valor_item(self, i):
        n = ITENS[i]
        t = self.tracos
        casa_ok = self.casa_ref() is not None and self.casa_ref().completa
        if n in ("comida", "refeicao"):
            base = 1.2 - self.nec[FOME]
        elif n in ("madeira", "pedra", "tabua"):
            base = 0.15 if casa_ok else 0.6
        elif n in ("ouro", "joia"):
            base = 0.2 + 0.6 * t["ganancia"]
        elif n == "fibra":
            base = 0.3 + 0.4 * (1 - self.nec[CONFORTO])
        elif n == "roupa":
            base = 0.1 if self.inv[i] else 0.8 * (1 - self.nec[CONFORTO]) + 0.2
        elif n == "papel":
            base = 0.2 + 0.4 * t["curiosidade"]
        else:
            base = 0.05 if self.inv[i] else 0.6
        return base * np.sqrt(VALOR_ITEM[n]) / (1 + 0.3 * self.inv[i])

    def riqueza(self):
        v = sum(VALOR_ITEM[n] * self.inv[i] for i, n in enumerate(ITENS))
        if self.casa is not None and self.casa.completa:
            v += VALOR_CASA
        return v

    def calcular_bem(self):
        base = float(self.pesos_nec @ self.nec)
        bonus = 0.0
        t = self.tracos
        if self.conjuge is not None:
            bonus += 0.1 * (0.5 + 0.5 * self.rel[self.conjuge][0])
        c = self.casa_ref()
        if c is not None and c.completa:
            bonus += 0.08
        bonus += 0.04 * t["ganancia"] * np.log1p(self.riqueza()) / np.log(50)
        amigos = [s.bem * max(self.rel[s.id][0], 0) for s in self.sim.seres if s is not self and s.vivo]
        if amigos:
            bonus += 0.06 * t["empatia"] * float(np.mean(amigos))
        mt = self.mente
        bonus += 0.08 * mt.sentido + 0.05 * mt.alegria
        if self.conjuge is not None:
            bonus += 0.05 * mt.f("amor") * (0.5 + 0.5 * self.rel[self.conjuge][0])
        self.bem_bruto = (0.85 * base + bonus) * (0.5 + 0.5 * self.saude)
        dor = ((1 - 0.35 * mt.tristeza) * (1 - 0.08 * mt.inquietacao) * (1 - 0.12 * mt.ciume) *
               (1 - 0.12 * mt.saudade * (1 - 0.5 * mt.f("saudade"))) * (1 - 0.12 * mt.medo * (1 - 0.5 * mt.f("medo"))))
        return self.bem_bruto * dor

    # ================= decisão =================
    def escolher_alvo(self, pesos):
        melhor, melhor_v = None, -1e9
        for s in self.sim.seres:
            if s is self or not s.vivo:
                continue
            r = self.rel[s.id]
            prox = 1 / (1 + cheb(self.x, self.y, s.x, s.y) / 3)
            v = pesos[0] * r[0] + pesos[1] * prox + pesos[2] * r[2]
            if v > melhor_v:
                melhor, melhor_v = s, v
        return melhor

    def _receitas_possiveis(self):
        m = np.zeros(N_RECEITAS, bool)
        for k in self.receitas:
            (a, b), _ = LISTA_RECEITAS[k]
            ia, ib = IDX[a], IDX[b]
            m[k] = self.inv[ia] >= 2 if ia == ib else (self.inv[ia] >= 1 and self.inv[ib] >= 1)
        return m

    def _material(self):
        return any(self.inv[IDX[n]] > 0 for n, _ in MATERIAL_CASA)

    def mascara(self):
        """Só bloqueia o que é FISICAMENTE impossível (comer sem ter comida etc.)."""
        m = np.ones(N_ACOES, bool)
        total = int(self.inv.sum())
        est = self._estoque_casa()
        m[A["comer"]] = (self.inv[IDX["comida"]] + self.inv[IDX["refeicao"]] > 0 or
                         (est is not None and est[IDX["comida"]] + est[IDX["refeicao"]] > 0))
        m[A["guardar"]] = est is not None and total > 0
        m[A["retirar"]] = est is not None and est.sum() > 0 and total < self.capacidade()
        m[A["fabricar"]] = self._receitas_possiveis().any()
        m[A["experimentar"]] = total >= 2
        m[A["ir_casa"]] = self.casa_ref() is not None or self._obra() is not None
        obra = self._obra()
        m[A["construir"]] = self._material() and not (obra is not None and obra.completa) and self.adulto
        m[A["divorciar"]] = self.conjuge is not None
        o = self.alvo_social
        tem = o is not None
        m[A["conversar"]] = tem
        m[A["presentear"]] = tem and total > 0
        m[A["propor_troca"]] = tem and total > 0 and o.inv.sum() > 0
        m[A["propor_casamento"]] = tem and self.conjuge is None and o.conjuge is None and self.adulto and o.adulto
        m[A["intimidade"]] = tem and self.adulto and o.adulto
        m[A["ensinar"]] = tem and len(self.receitas - o.receitas) > 0
        m[A["roubar"]] = tem and o.inv.sum() > 0
        m[A["ler"]] = self._livro_para_ler() is not None
        tem_o_que_dizer = bool(self.receitas or self.mente.ideias or self.mente.respostas or self.mente.crencas)
        m[A["escrever"]] = self.escrevendo is not None or (self.inv[IDX["papel"]] > 0 and tem_o_que_dizer)
        m[A["desabafar"]] = tem
        m[A["dar_livro"]] = tem and len(self.livros) > 0
        m[A["pesquisar"]] = self.internet is not None
        return m

    def agir(self):
        o = self.cerebro.pensar(self.perceber())
        self.alvo_social = self.escolher_alvo(o[SL_PESSOA])
        if self.nec[ENERGIA] < 0.02:            # desmaio de cansaço: o corpo obriga a dormir
            a = A["dormir"]
            self.cerebro.memoria = None
        else:
            a = self.cerebro.escolher(self.mascara(), self.temperatura, self.rng)
        decisao = self.cerebro.memoria
        bem_ant = self.bem
        nome = ACOES[a]
        self.sucesso = bool(self.executar(nome))
        self.ultima_acao = nome
        self.cont[nome] += 1
        self.passivo()
        self.ver()
        self.bem = self.calcular_bem()
        self.mente.sentir(self.bem_bruto)
        r = 5 * (self.bem - bem_ant) + 0.1 * (self.bem - 0.6) + self.bonus
        self.cerebro.recompensa = r
        self.bonus = 0.0                        # (zera depois: o que os outros me fazem também conta)
        if decisao is not None:
            alvo = self.alvo_social.id if (nome in ACOES_SOCIAIS and self.alvo_social) else None
            self.mente.registrar(decisao[0], decisao[1], decisao[2], r, alvo)
        if self.rng.random() < 0.003 * (1 + 3 * self.mente.tristeza):
            self.mente.ruminar()                # pensamentos que vêm sozinhos
        self.soma_bem += self.bem
        self.ticks_vivo += 1
        self._pensamento(nome)
        if self.saude <= 0:
            self.sim.colapso(self)

    def _pensamento(self, nome):
        baixa = int(np.argmin(self.nec))
        motivo = f" ({NECESSIDADES[baixa]} baixa)" if self.nec[baixa] < 0.35 else ""
        alvo = ""
        if nome in ACOES_SOCIAIS and self.alvo_social is not None:
            alvo = f" com {self.alvo_social.nome}" if nome == "conversar" else f" → {self.alvo_social.nome}"
        fim = "" if self.sucesso else " ...não deu certo"
        self.pensamento = f"{FALAS[nome]}{alvo}{motivo}{fim}"

    # ================= corpo / movimento =================
    def mover_para(self, tx, ty, adjacente=True):
        d = cheb(self.x, self.y, tx, ty)
        if d == 0 or (adjacente and d <= 1):
            return True
        m = self.sim.mundo
        dx, dy = int(np.sign(tx - self.x)), int(np.sign(ty - self.y))
        for mx, my in ((dx, dy), (dx, 0), (0, dy)):
            if (mx or my) and m.passavel(self.x + mx, self.y + my):
                self.x += mx
                self.y += my
                break
        else:
            viz = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)
                   if (a or b) and m.passavel(self.x + a, self.y + b)]
            if viz:
                a, b = viz[self.rng.integers(len(viz))]
                self.x += a
                self.y += b
        self.nec[ENERGIA] -= 0.001
        return False

    def explorar(self):
        a = self.alvo_exp
        if a is None or (a[0], a[1]) == (self.x, self.y) or self.mem_tipo[a[1], a[0]] >= 0:
            a = None
            for _ in range(25):
                x, y = int(self.rng.integers(LARGURA)), int(self.rng.integers(ALTURA))
                if self.mem_tipo[y, x] < 0:
                    if a is None or cheb(self.x, self.y, x, y) < cheb(self.x, self.y, *a):
                        a = (x, y)
            if a is None:
                a = (int(self.rng.integers(LARGURA)), int(self.rng.integers(ALTURA)))
            self.alvo_exp = a
        self.mover_para(a[0], a[1], adjacente=False)
        return True

    @property
    def adulto(self):
        return not self.pais or self.sim.mundo.tick - self.nasceu >= ADULTO_DIAS * DURACAO_DIA

    def capacidade(self):
        base = CAPACIDADE if self.adulto else 10              # criança carrega pouco
        return base + (CAPACIDADE_CESTA if self.inv[IDX["cesta"]] else 0)

    def abrigo(self):
        """0..1: o quanto ele está protegido. Casa pronta = 1; obra pela metade já protege em parte."""
        if self.em_casa():
            return 1.0
        obra = self._obra()
        if obra is not None and not obra.completa and cheb(self.x, self.y, obra.x, obra.y) <= 1:
            return 0.8 * obra.progresso / CASA_CUSTO
        return 0.0

    # ---------- sentimentos de amor ----------
    def marcar_momento(self, o, peso):
        """Um momento vivido com o (consolo, presente, intimidade, um filho...). O amor nasce da história."""
        r = self.rel[o.id]
        if self.adulto and o.adulto and not self.sim.parentes(self, o):
            r[2] = float(min(1.0, r[2] + 0.02 * peso))       # atração cresce com o que viveram juntos
        r[0] = float(min(1.0, r[0] + 0.01 * peso))
        self.mente.momentos[o.id] = self.mente.momentos.get(o.id, 0.0) + peso

    def _testemunhas_ciume(self, o, intensidade):
        """Quem ama o e vê ele(a) comigo pode sentir ciúme. O que fazer com isso é escolha de quem sente."""
        for s in self.sim.seres:
            if s is self or s is o or not s.vivo or not s.adulto:
                continue
            liga = s.rel[o.id][2] if s.conjuge != o.id else max(0.6, s.rel[o.id][2])
            if liga < 0.45 or cheb(s.x, s.y, self.x, self.y) > RAIO_VISAO:
                continue
            s.mente.sentir_ciume(o, self, intensidade * liga)

    def _pegar(self, item, n=1):
        livre = self.capacidade() - int(self.inv.sum())
        n = min(n, livre)
        if n > 0:
            self.inv[IDX[item]] += n
        return n > 0

    def obter(self, tipo):
        p = self.mais_proximo(tipo)
        if p is None:
            self.explorar()
            return False
        d, tx, ty = p
        if d > 1:
            self.mover_para(tx, ty)
            return True
        m = self.sim.mundo
        if m.qtd[ty, tx] <= 0:
            self.mem_qtd[ty, tx] = 0
            self._prox_cache = {}
            return False
        self.nec[ENERGIA] -= 0.003
        if tipo == M.AGUA:
            self.nec[SEDE] = min(1.0, self.nec[SEDE] + 0.4)
            return True
        if tipo == M.ARVORE:
            item, ferr = "madeira", "machado"
        elif tipo == M.ROCHA:
            item, ferr = "pedra", "picareta"
        elif tipo == M.ARBUSTO:
            item, ferr = "comida", "cesta"
        else:
            item, ferr = "ouro", "picareta"
            if not self.inv[IDX["picareta"]] and self.rng.random() > 0.3:
                return False
        usou = bool(self.inv[IDX[ferr]])
        n = 2 if (usou and m.qtd[ty, tx] >= 2 and tipo != M.OURO) else 1
        pr = self.pratica.get(tipo, 0)
        if tipo != M.OURO and m.qtd[ty, tx] > n and self.rng.random() < min(0.4, pr / 250):
            n += 1                                       # a prática deixa ele melhor nisso
        if not self._pegar(item, n):
            return False
        self.pratica[tipo] = pr + 1
        m.qtd[ty, tx] -= n
        if usou and ferr != "cesta" and self.rng.random() < QUEBRA_FERRAMENTA:
            self.inv[IDX[ferr]] -= 1                     # ferramenta gasta e quebra
            self.mente.lembrar(f"meu {ferr} quebrar")
            self.sim.contar("quebrou")
        if tipo == M.ARBUSTO and self.rng.random() < 0.35:
            self._pegar("fibra")
        return True

    # ================= ações =================
    TRABALHO = {"obter_madeira", "obter_pedra", "obter_comida", "construir", "fabricar", "escrever"}

    def executar(self, nome):
        a = A[nome]
        if a in ACAO_RECURSO:
            ok = self.obter(ACAO_RECURSO[a])
        elif nome in ACOES_SOCIAIS:
            ok = self._social(nome)
        else:
            ok = getattr(self, "acao_" + nome)()
        if ok and nome in self.TRABALHO:
            self.mente.sentido = clip01(self.mente.sentido + 0.003 * self.mente.f("trabalho"))
        return ok

    def acao_explorar(self):
        return self.explorar()

    def acao_descansar(self):
        self.nec[ENERGIA] += 0.004
        return True

    def acao_ir_casa(self):
        c = self.casa_ref() or self._obra()
        if c is None:
            return False
        self.mover_para(c.x, c.y, adjacente=False)
        return True

    def _estoque_casa(self):
        return self.casa_ref().estoque if self.em_casa() else None

    def acao_comer(self):
        est = self._estoque_casa()
        if est is not None and not (self.inv[IDX["refeicao"]] or self.inv[IDX["comida"]]):
            for nome, ganho in (("refeicao", 0.55), ("comida", 0.28)):
                if est[IDX[nome]]:                        # em casa, come do que guardou
                    est[IDX[nome]] -= 1
                    self.nec[FOME] += ganho
                    return True
            return False
        if self.inv[IDX["refeicao"]]:
            self.inv[IDX["refeicao"]] -= 1
            self.nec[FOME] += 0.55
        elif self.inv[IDX["comida"]]:
            self.inv[IDX["comida"]] -= 1
            self.nec[FOME] += 0.28
        else:
            return False
        return True

    def acao_guardar(self):
        est = self._estoque_casa()
        if est is None or not self.inv.sum():
            return False
        i = self.cerebro.escolher_cabeca(SL_DAR, self.inv > 0, self.rng)   # ELE escolhe o que guardar
        est[i] += self.inv[i]
        self.inv[i] = 0
        self.sim.contar("guardou")
        return True

    def acao_retirar(self):
        est = self._estoque_casa()
        if est is None or not est.sum():
            return False
        i = self.cerebro.escolher_cabeca(SL_QUERER, est > 0, self.rng)
        n = min(int(est[i]), self.capacidade() - int(self.inv.sum()))
        if n <= 0:
            return False
        est[i] -= n
        self.inv[i] += n
        return True

    def acao_dormir(self):
        ganho = 0.025 * (1 + self.abrigo())
        if self.sim.mundo.noite:
            ganho *= 1.5
            mt = self.mente
            if mt.tick - mt.ultimo_sonho > 200 and self.rng.random() < 0.03:
                mt.ultimo_sonho = mt.tick
                sonho = mt.memoria.sonhar(self.rng)
                if sonho is not None and sonho.intensidade > 0.3:
                    mt.pensar_alto(sonho.como_ele_lembra() + ("..." if sonho.valencia < 0 else "."), "sonho")
        self.nec[ENERGIA] += ganho
        return True

    def _obra(self):
        if self.casa is not None:
            return self.casa
        if self.conjuge is not None:
            return self.sim.seres[self.conjuge].casa
        return None

    def acao_construir(self):
        m = self.sim.mundo
        obra = self._obra()
        if obra is None:
            ruina = m.ruina_livre(self.x, self.y, RAIO_VISAO)
            if ruina is not None:                 # aproveita uma ruína dos Antigos que está à vista
                ruina.dono = self.id
                obra = self.casa = ruina
                self.sim.evento("obra", f"{self.nome} tomou uma ruína dos Antigos para reconstruir")
            elif not m.pode_construir(self.x, self.y):
                return False
            else:
                obra = self.casa = m.nova_casa(self.x, self.y, self.id)
                self.sim.evento("obra", f"{self.nome} começou a construir uma casa")
        if obra.completa:
            return False
        if cheb(self.x, self.y, obra.x, obra.y) > 1:
            self.mover_para(obra.x, obra.y)
            return True
        for item, pts in MATERIAL_CASA:
            if self.inv[IDX[item]]:
                self.inv[IDX[item]] -= 1
                obra.progresso += pts
                break
        else:
            return False
        self.nec[ENERGIA] -= 0.005
        if obra.progresso >= CASA_CUSTO:
            obra.completa = True
            self.bonus += 0.5
            dono = self.sim.seres[obra.dono].nome
            self.sim.evento("casa", f"{self.nome} terminou a casa" + ("" if obra.dono == self.id else f" de {dono}"))
        return True

    def _combinar(self, k):
        (a, b), prod = LISTA_RECEITAS[k]
        self.inv[IDX[a]] -= 1
        self.inv[IDX[b]] -= 1
        self.inv[IDX[prod]] += 1

    def acao_experimentar(self):
        tem = np.flatnonzero(self.inv > 0)
        if len(tem) == 0:
            return False
        a = int(self.rng.choice(tem))
        cand = [b for b in tem if b != a] + ([a] if self.inv[a] >= 2 else [])
        if not cand:
            return False
        b = int(self.rng.choice(cand))
        chave = tuple(sorted((ITENS[a], ITENS[b])))
        self.nec[ENERGIA] -= 0.002
        if chave not in RECEITAS:
            return False
        k = next(i for i, (c, _) in enumerate(LISTA_RECEITAS) if c == chave)
        self._combinar(k)
        if k not in self.receitas:
            self.receitas.add(k)
            self.bonus += 0.2 + 0.6 * self.tracos["curiosidade"]
            self.sim.evento("descoberta", f"{self.nome} DESCOBRIU: {chave[0]} + {chave[1]} = {RECEITAS[chave]}")
        return True

    def acao_fabricar(self):
        k = self.cerebro.escolher_cabeca(SL_RECEITA, self._receitas_possiveis(), self.rng)
        if k is None:
            return False
        self._combinar(k)
        self.nec[ENERGIA] -= 0.002
        self.sim.contar("fabricou")
        return True

    def acao_divorciar(self):
        if self.conjuge is None:
            return False
        outro = self.sim.seres[self.conjuge]
        self.sim.divorcio(self, outro)
        return True

    # ---------- mente ----------
    def acao_refletir(self):
        self.mente.refletir()
        return True

    def acao_orar(self):
        mt = self.mente
        tick = self.sim.mundo.tick
        f = mt.f("fe")
        if f > 0:                             # orar conforta na medida em que ele crê
            mt.sentido = clip01(mt.sentido + 0.008 * f)
            mt.consolar(0.02 * f)
            mt.reforcar("fe", 0.004)          # e praticar mantém a fé viva
        if tick - mt.ultima_oracao > 60:
            quem = "orou ao Criador" if "fe" in mt.ideias else "tentou orar, sem saber se alguém escuta"
            self.sim.evento("oracao", f"{self.nome} {quem}")
        mt.ultima_oracao = tick
        return True

    def receber_bencao(self):
        """O jogador (o Criador) recompensa este ser."""
        mt = self.mente
        self.nec[:] = np.maximum(self.nec, 0.9)
        self.saude = 1.0
        mt.alegria = clip01(mt.alegria + 0.4)
        mt.consolar(0.4)
        mt.bencaos += 1
        self.bonus += 1.0
        orou = self.sim.mundo.tick - mt.ultima_oracao < 240
        mt.memoria.guardar("senti algo me levantar do nada, quando eu precisava", None, 0.8, 0.7,
                           {"solidao", "frio", "morte", "noite"})
        conhece = mt.f("fe") > 0 or mt.duvidou or any(lv.autor == "o Criador" for lv in self.lidos)
        if not conhece:                       # nunca ouviu falar do Criador: não tem a quem atribuir
            mt.pensar_alto("Algo aconteceu comigo... foi sorte? Foi alguém?", "fe")
        else:
            cria = "fe" in mt.ideias
            # a bênção é uma experiência; o quanto ela convence é juízo DELE
            mt.receber_ideia("fe", "Algo me levantou do nada", intensidade=1.0, origem="bencao")
            if "fe" in mt.ideias:
                mt.sentido = clip01(mt.sentido + 0.2 * mt.f("fe"))
                if cria:
                    mt.pensar_alto("O Criador me ouviu! Ele cumpre o que promete." if orou
                                   else "O Criador me abençoou. Eu não estou só.", "fe")
        self.sim.evento("bencao", f"o Criador abençoou {self.nome}")

    def acao_chorar(self):
        mt = self.mente
        mt.consolar(0.04)                     # chorar alivia um pouco
        self.nec[ENERGIA] -= 0.005
        tick = self.sim.mundo.tick
        if tick - mt.ultimo_choro > 40:
            perto = [s.nome for s in self.sim.seres if s is not self and s.vivo
                     and cheb(self.x, self.y, s.x, s.y) <= 3]
            txt = f"{self.nome} chorou" + (f" ({mt.causa})" if mt.causa and mt.tristeza > 0.2
                                          else " sem saber direito por quê")
            if perto:
                txt += f" (visto por {', '.join(perto)})"
            self.sim.evento("choro", txt)
        mt.ultimo_choro = tick
        return True

    def acao_ler(self):
        lv = self._livro_para_ler()
        if lv is None:
            return False
        pag = self.leitura.get(lv, 0) + 1
        self.leitura[lv] = pag
        self.nec[ENERGIA] -= 0.001
        self.bonus += 0.01 * self.tracos["curiosidade"]      # o prazer de ler (para quem é curioso)
        if pag == 1:
            self.sim.evento("leitura", f"{self.nome} começou a ler {lv}")
        if pag >= lv.paginas:
            self.lidos.add(lv)
            self._absorver(lv)
        return True

    def _absorver(self, lv):
        mt = self.mente
        self.sim.evento("livro_lido", f"{self.nome} terminou de ler {lv}")
        self.bonus += 0.1 + 0.3 * self.tracos["curiosidade"]
        mt.sentido = clip01(mt.sentido + 0.05)
        for k in sorted(lv.receitas - self.receitas):
            self.receitas.add(k)
            mt.pensar_alto(f"Aprendi a fazer {LISTA_RECEITAS[k][1]} lendo '{lv.titulo}'.", "leitura")
        if lv.locais:
            for tipo, x, y in lv.locais:
                self.mem_tipo[y, x] = tipo
                self.mem_qtd[y, x] = max(1.0, self.mem_qtd[y, x])
            self._prox_cache = {}
            mt.pensar_alto(f"O livro '{lv.titulo}' me mostrou lugares que eu nunca vi.", "leitura")
        autor = next((s for s in self.sim.seres if s.nome == lv.autor and s is not self), None)
        for ideia in sorted(lv.ideias):       # ler não é obedecer: ele julga cada ideia
            mt.receber_ideia(ideia, f"Li em '{lv.titulo}'", de=autor, livro=True)
        for chave, txt in lv.respostas.items():
            if chave in mt.perguntas:
                mt.receber_conclusao(chave, txt, de=autor, livro=True,
                                     fala=f"{lv.autor} escreveu: \"{txt}\" ...e eu concordo.")
        if lv.autor == "os Antigos":
            mt.gatilhos.add("origem")
            mt.ruminar()
        elif autor is not None:
            self._afinidade(self, autor, 0.05)   # sentir-se entendido por quem escreveu

    def acao_buscar_livro(self):
        p = self._livro_mais_proximo()
        if p is None:
            self.explorar()
            return False
        d, bx, by = p
        if d > 1:
            self.mover_para(bx, by)
            return True
        achados = self.sim.mundo.pegar_livros(bx, by)
        self.livros_vistos.discard((bx, by))
        if not achados:
            return False
        self.livros.extend(achados)
        self.bonus += 0.15 * self.tracos["curiosidade"] * len(achados)
        for lv in achados:
            self.sim.evento("livro", f"{self.nome} encontrou o livro {lv}")
        return True

    def acao_escrever(self):
        mt = self.mente
        if self.escrevendo is None:
            if not self.inv[IDX["papel"]]:
                return False
            self.inv[IDX["papel"]] -= 1
            self.escrevendo = 0
        self.escrevendo += 1
        self.nec[ENERGIA] -= 0.002
        if self.escrevendo < 10:
            return True
        self.escrevendo = None
        if "sentido" in mt.respostas:
            titulo = f"O sentido da vida, segundo {self.nome}"
        elif mt.ideias:
            titulo = f"O que {self.nome} aprendeu"
        elif mt.crencas:
            titulo = f"Pensamentos de {self.nome}"
        else:
            titulo = f"Manual de {self.nome}"
        ouro = np.argwhere((self.mem_tipo == M.OURO) & (self.mem_qtd > 0))[:6]
        respostas = {k: v for k, v in mt.respostas.items() if k in EXISTENCIAIS}
        lv = Livro(titulo, self.nome, 12, receitas=self.receitas, ideias=mt.ideias,
                   locais=[(M.OURO, int(x), int(y)) for y, x in ouro], respostas=respostas)
        self.livros.append(lv)
        self.lidos.add(lv)
        mt.sentido = clip01(mt.sentido + 0.2)
        self.bonus += 0.3
        self.sim.evento("escreveu", f"{self.nome} ESCREVEU o livro '{titulo}'")
        return True

    # ---------- internet (só o Caio) ----------
    def acao_pesquisar(self):
        """Pesquisar é escolha dele. O QUE ele procura vem do que está na cabeça dele (vida/internet.py)."""
        if self.internet is None:
            return False
        if self.pesquisa is None:
            termo, chave = NET.escolher_termo(self)
            self.pesquisa = {"termo": termo, "chave": chave, "res": None}
            self.sim.evento("internet", f'{self.nome} foi procurar na internet: "{termo}"')
        p = self.pesquisa
        self.nec[ENERGIA] -= 0.001
        if p["res"] is None:
            p["res"] = self.internet.pedir(p["termo"])
            if p["res"] is None:
                return True                       # a página ainda está carregando
        if "erro" in p["res"]:
            self.sim.evento("internet", f'{self.nome} procurou "{p["termo"]}", mas {p["res"]["erro"]}')
            self.pesquisa = None
            return False
        self.pesquisa = None                       # a página é curta (só a introdução): lê na hora
        self._absorver_pagina(p["termo"], p["chave"], p["res"])
        return True

    def _absorver_pagina(self, termo, chave, res):
        mt = self.mente
        tit, txt = res["titulo"], res["texto"]
        frase = NET.primeira_frase(txt)
        self.pesquisas += 1
        self.sim.contar("pesquisa")
        cur = self.tracos["curiosidade"]
        if tit in self.paginas_lidas:                     # já leu: não é descoberta, só relembra
            self.sim.evento("internet", f'{self.nome} releu "{tit}" na internet')
            self.bonus += 0.02 * cur
            for ideia in sorted(NET.ideias_no_texto(txt))[:3]:
                mt.reforcar(ideia, 0.05)
            if chave and chave in mt.perguntas:
                mt.receber_conclusao(chave, frase, livro=True,
                                     fala=f'Li de novo na internet: "{frase}" ...acho que isso responde.')
            return
        self.paginas_lidas.add(tit)
        self.sim.evento("internet", f'{self.nome} pesquisou "{termo}" e leu "{tit}": {frase}')
        self.bonus += 0.1 + 0.3 * cur                     # o prazer de descobrir (para quem é curioso)
        mt.sentido = clip01(mt.sentido + 0.03)
        ctx = {"internet"} | {t for t, w in NET.PALAVRA_CONTEXTO.items() if w == termo}
        lb = mt.memoria.guardar(f'li na internet, em "{tit}": {frase}', None, 0.2 + 0.3 * cur, 0.5, ctx,
                                fonte_real="internet", fonte_crida="internet")
        self.saberes.append((lb, chave, frase))
        del self.saberes[:-20]
        # 1) ideias do mundo deles que aparecem no texto: chegam como um livro (o juízo dele decide)
        achou = NET.ideias_no_texto(txt)
        for ideia in sorted(achou, key=lambda i: -achou[i])[:3]:
            mt.receber_ideia(ideia, f'Lendo sobre "{tit}" na internet, pensei', livro=True,
                             intensidade=min(1.0, 0.25 * achou[ideia]), origem="internet")
        # 2) a pergunta que o levou a pesquisar: a primeira frase pode virar a resposta dele
        if chave and chave in mt.perguntas:
            mt.receber_conclusao(chave, frase, livro=True,
                                 fala=f'Li na internet: "{frase}" ...acho que isso responde.')
        # 3) palavras novas: o vocabulário dele cresce, e as próximas buscas podem seguir por elas
        for w in list(self.vocab):
            self.vocab[w] *= 0.9
        if termo in self.vocab:
            self.vocab[termo] *= 0.5                     # já foi atrás disso
        for w in NET.palavras_novas(txt, set(self.vocab) | {termo}):
            self.vocab[w] = 1.0
        if len(self.vocab) > 40:
            for w in sorted(self.vocab, key=self.vocab.get)[:len(self.vocab) - 40]:
                del self.vocab[w]

    def contar_saber(self, o):
        """Contar a alguém o que leu (ou o que ouviu de quem leu). O OUTRO decide se acredita."""
        sabe = {x.nucleo for x in o.mente.memoria.itens}
        novos = [s for s in self.saberes if s[0].nucleo not in sabe]
        if not novos:
            return False                          # o outro já sabe tudo o que ele sabe
        lb, chave, frase = novos[int(self.rng.integers(len(novos)))]
        p = o.convencimento("conclusao", de=self)
        ok = bool(self.rng.random() < p)
        self.sim.influencia(o, "saber", p, "aceitou" if ok else "rejeitou", self, fonte="pessoa")
        if not ok:
            if ("saber", self.id) not in o.mente.ja_disse:
                o.mente.ja_disse.add(("saber", self.id))
                o.mente.pensar_alto(f"{self.nome} vive falando dessa tal internet... não sei se acredito.", "rejeicao")
            return False
        novo = o.mente.memoria.ouvir(lb, self, o.tracos["empatia"])
        if novo is None:
            return False
        o.saberes.append((novo, chave, frase))
        del o.saberes[:-20]
        self.sim.contar("saber_passado")
        self.sim.evento("internet", f'{self.nome} contou a {o.nome}: "{lb.frase()}"')
        if chave and chave in o.mente.perguntas:
            o.mente.receber_conclusao(chave, frase, de=self,
                                      fala=f'{self.nome} me contou o que leu: "{frase}"')
        return True

    # ---------- sociais ----------
    def _social(self, nome):
        o = self.alvo_social
        if o is None:
            return False
        if cheb(self.x, self.y, o.x, o.y) > 1:
            self.mover_para(o.x, o.y)          # vai até a pessoa
            return True
        return getattr(self, "soc_" + nome)(o)

    def _afinidade(self, de, para, delta):
        r = de.rel[para.id]
        r[0] = float(np.clip(r[0] + delta, -1, 1))

    def soc_conversar(self, o):
        if not o.avaliar_proposta("conversa", self):          # o outro pode não querer papo
            self.mente.lembrar(f"{o.nome} não querer conversar comigo")
            self._afinidade(self, o, -0.01)
            self.nec[SOCIAL] = max(0.0, self.nec[SOCIAL] - 0.02)
            self.sim.contar("conversa_recusada")
            return False
        comp = self.sim.compat(self, o)
        d = 0.04 * (comp - 0.5) + self.rng.normal(0, 0.02) + 0.02 * (o.bem - 0.5)
        self._afinidade(self, o, d + 0.01)
        self._afinidade(o, self, d + 0.01)
        clima = 0.5 * (self.rel[o.id][0] + o.rel[self.id][0])   # conversa boa com quem gosta
        extra = 0.08 if self.conjuge == o.id else 0.0
        for s in (self, o):
            s.nec[SOCIAL] = min(1.0, s.nec[SOCIAL] + 0.15 * (0.7 + 0.3 * clima) + extra)
        if clima > 0.2:
            self.marcar_momento(o, 0.2)
            o.marcar_momento(self, 0.2)
            if self.rng.random() < 0.1:               # contar uma lembrança boa
                lb = self.mente.memoria.mais_marcante(negativa=False)
                if lb is not None and o.mente.memoria.ouvir(lb, self, o.tracos["empatia"]) is not None:
                    self.sim.contar("contou_lembranca")
        self._testemunhas_ciume(o, 0.05)
        self.sim.contar("conversa")
        mt = self.mente
        if mt.ideias:                         # quem acredita muito em algo, fala disso
            ideia = max(sorted(mt.ideias), key=mt.f)
            if self.rng.random() < 0.1 * mt.f(ideia):
                o.mente.receber_ideia(ideia, f"{self.nome} me falou", de=self, intensidade=0.3)
        if self.saberes and self.rng.random() < 0.1 + 0.2 * self.tracos["curiosidade"]:
            self.contar_saber(o)                  # contar o que leu (o curioso fala mais disso)
        return True

    def soc_desabafar(self, o):
        mt = self.mente
        if not o.avaliar_proposta("conversa", self):
            mt.lembrar(f"{o.nome} não querer me ouvir")
            self._afinidade(self, o, -0.02)
            return False
        escuta = max(0.0, o.rel[self.id][0] + 0.3) * (0.5 + o.tracos["empatia"])
        escuta *= 1 + 0.5 * max(o.mente.f("amizade"), mt.f("amizade"))
        mt.consolar(0.12 * escuta)
        if mt.tristeza > 0.2:                     # quem te escuta na dor fica marcado em você
            self.marcar_momento(o, 1.5 * min(1.0, escuta))
        lb = mt.memoria.mais_marcante(negativa=True)
        if lb is not None and o.mente.memoria.ouvir(lb, self, o.tracos["empatia"]) is not None:
            mt.consolar(0.05 * (1 + mt.f("saudade")))            # contar o que dói alivia
            o.mente.tristeza = min(1.0, o.mente.tristeza + 0.05 * o.tracos["empatia"] * lb.intensidade)
            self.sim.contar("contou_lembranca")
        for s in (self, o):
            s.nec[SOCIAL] = min(1.0, s.nec[SOCIAL] + 0.1)
        self._afinidade(o, self, 0.02)
        self._afinidade(self, o, 0.03 * (1 + escuta))
        chave = "triste" if "triste" in mt.perguntas else next(iter(mt.perguntas), None)
        txt = f"{self.nome} desabafou com {o.nome}"
        if chave:
            txt += f': "{mt.perguntas[chave]}"'
        marca = (o.id, chave)                     # não repetir o mesmo desabafo na crônica
        tick = self.sim.mundo.tick
        if tick - mt.ultimos_desabafos.get(marca, -999) > 60:
            self.sim.evento("desabafo", txt)
        else:
            self.sim.contar("desabafo")
        mt.ultimos_desabafos[marca] = tick
        if chave:
            # quem escuta responde com aquilo em que MAIS acredita; quem desabafou julga
            ideias = RESPONDE.get(chave, set()) & o.mente.ideias
            if ideias:
                ideia = max(sorted(ideias), key=o.mente.f)
                mt.receber_ideia(ideia, f"{o.nome} me disse", de=o, intensidade=0.6)
            elif chave in o.mente.respostas:
                resp = o.mente.respostas[chave]
                mt.receber_conclusao(chave, resp, de=o, fala=f'{o.nome} me disse: "{resp}" ...faz sentido.')
            elif (chave in EXISTENCIAIS and chave not in o.mente.perguntas
                  and chave not in o.mente.respostas):
                o.mente.receber_duvida(chave, mt.perguntas[chave], de=self)   # a dúvida PODE contagiar
        return True

    def soc_dar_livro(self, o):
        if not self.livros:
            return False
        lidos = [lv for lv in self.livros if lv in self.lidos]
        lv = lidos[0] if lidos else self.livros[0]
        self.livros.remove(lv)
        o.livros.append(lv)
        self._afinidade(o, self, 0.06)
        self.sim.evento("presente", f"{self.nome} deu o livro {lv} para {o.nome}")
        return True

    def soc_presentear(self, o):
        i = self.cerebro.escolher_cabeca(SL_DAR, self.inv > 0, self.rng)
        if i is None or not o._pegar(ITENS[i]):
            return False
        self.inv[i] -= 1
        self._afinidade(o, self, 0.04 + 0.01 * VALOR_ITEM[ITENS[i]])
        o.rel[self.id][1] = min(1.0, o.rel[self.id][1] + 0.03)
        self.bonus += 0.05 * self.tracos["empatia"]
        o.marcar_momento(self, 1.0 + (1.0 if self.sim.mundo.inverno and ITENS[i] in ("comida", "refeicao", "roupa") else 0.0))
        self._testemunhas_ciume(o, 0.15)
        self.sim.evento("presente", f"{self.nome} deu {ITENS[i]} para {o.nome}")
        return True

    # ================= juízo (rede de avaliação) =================
    def _vetor_juizo(self, de=None):
        """O que o juízo dele enxerga: quem está propondo, como ele está, quem ele é."""
        v = np.zeros(N_ENT_AVAL)
        if de is not None:
            v[4:7] = self.rel[de.id]
            v[8] = np.log1p(de.riqueza()) / 4
        v[7] = self.bem
        v[9] = np.log1p(self.riqueza()) / 4
        v[10] = self.nec[SOCIAL]
        mt = self.mente
        v[17], v[18], v[19], v[20] = mt.tristeza, mt.inquietacao, mt.sentido, mt.alegria
        v[21:26] = self.tracos_vet
        v[27] = min(1.0, mt.bencaos / 3)
        return v

    def avaliar_proposta(self, tipo, de, recebo=None, dou=None):
        """Troca, casamento, conversa: o juízo dele decide se aceita."""
        v = self._vetor_juizo(de)
        v[0] = float(tipo == "troca")
        v[1] = float(tipo == "casamento")
        if recebo is not None:
            v[2] = self.valor_item(recebo)
            v[3] = self.valor_item(dou)
        v[11] = float(tipo == "conversa")
        v[-1] = float(tipo == "intimidade")
        return self.rng.random() < self.cerebro.avaliar(v)

    def convencimento(self, tipo, de=None, ideia=None, livro=False):
        """O quanto uma ideia / conclusão / dúvida / pensamento próprio convence ELE (0..1)."""
        v = self._vetor_juizo(de)
        v[12] = float(tipo == "ideia")
        v[13] = float(tipo == "conclusao")
        v[14] = float(tipo == "duvida")
        v[15] = float(tipo == "propria")
        v[16] = float(livro)
        if ideia is not None:
            v[26] = self.mente.f(ideia)                       # o quanto já acredita nisso
            v[idx_ideia_aval(LISTA_IDEIAS.index(ideia))] = 1.0   # QUAL ideia (cada um tem gostos)
        return float(self.cerebro.avaliar(v))

    def soc_propor_troca(self, o):
        dou = self.cerebro.escolher_cabeca(SL_DAR, self.inv > 0, self.rng)
        quero = self.cerebro.escolher_cabeca(SL_QUERER, o.inv > 0, self.rng)
        if dou is None or quero is None or dou == quero:
            return False
        if o.avaliar_proposta("troca", self, recebo=dou, dou=quero):
            self.inv[dou] -= 1
            o.inv[dou] += 1
            o.inv[quero] -= 1
            self.inv[quero] += 1
            for a, b in ((self, o), (o, self)):
                a.rel[b.id][1] = min(1.0, a.rel[b.id][1] + 0.03)
                self._afinidade(a, b, 0.01)
            verbo = "comprou" if ITENS[dou] == "ouro" else ("vendeu" if ITENS[quero] == "ouro" else "trocou")
            self.sim.evento("troca", f"{self.nome} {verbo}: deu {ITENS[dou]} a {o.nome} por {ITENS[quero]}")
            return True
        self._afinidade(self, o, -0.01)
        self.mente.lembrar(f"{o.nome} recusar minha troca")
        self.sim.contar("troca_recusada")
        return False

    def soc_propor_casamento(self, o):
        if self.conjuge is not None or o.conjuge is not None:
            return False
        self._testemunhas_ciume(o, 0.4)
        if o.avaliar_proposta("casamento", self):
            self.marcar_momento(o, 2.0)
            o.marcar_momento(self, 2.0)
            self.sim.casamento(self, o)
            self.mente.resultado_amor(o.id, True)
            o.mente.resultado_amor(self.id, True)
            return True
        self.mente.lembrar(f"{o.nome} recusar meu pedido de casamento")
        self.mente.resultado_amor(o.id, False)
        self._afinidade(self, o, -0.03)
        self.nec[SOCIAL] = max(0.0, self.nec[SOCIAL] - 0.05)
        self.sim.evento("recusa", f"{o.nome} recusou o pedido de casamento de {self.nome}")
        return False

    def soc_intimidade(self, o):
        """Ficar junto. Só acontece se o OUTRO também quiser (juízo dele). Pode gerar um filho."""
        self._testemunhas_ciume(o, 0.5)
        if not o.avaliar_proposta("intimidade", self):
            self.mente.lembrar(f"{o.nome} não me querer")
            self._afinidade(self, o, -0.02)
            self.sim.contar("intimidade_recusada")
            return False
        for a, b in ((self, o), (o, self)):
            a.nec[SOCIAL] = min(1.0, a.nec[SOCIAL] + 0.2)
            a.marcar_momento(b, 2.0)
        tick = self.sim.mundo.tick
        marca = ("intim", o.id)
        if tick - self.mente.ultimos_desabafos.get(marca, -999) > 240:
            self.sim.evento("intimidade", f"{self.nome} e {o.nome} ficaram juntos")
        else:
            self.sim.contar("intimidade")
        self.mente.ultimos_desabafos[marca] = tick
        if self.sexo != o.sexo and not self.sim.parentes(self, o):
            mae = self if self.sexo == "F" else o
            pai = o if mae is self else self
            vivos = sum(s.vivo for s in self.sim.seres)
            if mae.gravidez is None and self.rng.random() < CHANCE_CONCEPCAO * max(0.0, 1 - vivos / MAX_POP):
                mae.gravidez = (pai.id, tick)
                self.sim.evento("gravidez", f"{mae.nome} está GRÁVIDA de {pai.nome}")
        return True

    def soc_ensinar(self, o):
        novas = list(self.receitas - o.receitas)
        if not novas:
            return False
        k = int(self.rng.choice(novas))
        o.receitas.add(k)
        self._afinidade(o, self, 0.05)
        for s in (self, o):
            s.nec[SOCIAL] = min(1.0, s.nec[SOCIAL] + 0.05)
        (a, b), p = LISTA_RECEITAS[k]
        self.sim.evento("ensino", f"{self.nome} ensinou {o.nome} a fazer {p}")
        return True

    def soc_roubar(self, o):
        tem = np.flatnonzero(o.inv > 0)
        if len(tem) == 0:
            return False
        testemunhas = [s for s in self.sim.seres if s is not self and s is not o and s.vivo
                       and cheb(self.x, self.y, s.x, s.y) <= RAIO_VISAO]
        for t in testemunhas:                       # quem viu, não esquece
            self._afinidade(t, self, -0.1)
            t.rel[self.id][1] = max(0.0, t.rel[self.id][1] - 0.15)
        visto = f" (visto por {', '.join(t.nome for t in testemunhas)})" if testemunhas else ""
        chance = 0.15 + 0.6 * o.rel[self.id][1]     # quem desconfia de você vigia as coisas dele
        if self.rng.random() < chance:
            i = int(self.rng.choice(tem))
            if not self._pegar(ITENS[i]):
                return False
            o.inv[i] -= 1
            o.mente.lembrar(f"{self.nome} me roubar")
            o.mente.memoria.guardar("{p} me roubou", self.nome, -0.5, 0.5, {"amigos", "solidao"})
            self._afinidade(o, self, -0.35)
            o.rel[self.id][1] = max(0.0, o.rel[self.id][1] - 0.4)
            self.sim.evento("roubo", f"{self.nome} roubou {ITENS[i]} de {o.nome}{visto}")
            return True
        self._afinidade(o, self, -0.2)
        o.rel[self.id][1] = max(0.0, o.rel[self.id][1] - 0.2)
        self.saude = max(0.0, self.saude - 0.1)          # foi pego: briga
        self.nec[ENERGIA] = max(0.0, self.nec[ENERGIA] - 0.1)
        o.nec[ENERGIA] = max(0.0, o.nec[ENERGIA] - 0.05)
        self.sim.evento("roubo", f"{o.nome} pegou {self.nome} tentando roubar e brigaram{visto}")
        return False

    # ================= metabolismo =================
    def passivo(self):
        dec = DECAIMENTO.copy()
        roupa = self.inv[IDX["roupa"]] > 0
        if roupa:
            dec[CONFORTO] *= 0.5
            if self.rng.random() < GASTO_ROUPA:
                self.inv[IDX["roupa"]] -= 1            # a roupa gasta
        m = self.sim.mundo
        ab = self.abrigo()
        self.nec[CONFORTO] += 0.02 * ab
        if m.noite:
            dec[CONFORTO] += 0.002 * (1 - ab)
        if m.inverno:                                # frio: sem abrigo nem roupa, o corpo sofre
            dec[CONFORTO] += (0.0025 if roupa else 0.005) * (1 - ab)
            dec[ENERGIA] += 0.001 * (1 - ab)
        if self.gravidez is not None:
            dec[FOME] += 0.0007
            dec[ENERGIA] += 0.0005
            pai, ini = self.gravidez
            if m.tick - ini >= GRAVIDEZ_TICKS:
                self.gravidez = None
                self.sim.nascer(self, self.sim.seres[pai])
        if m.tick % 10 == 0:
            for j, r in self.rel.items():            # amor que não é cuidado esfria
                if r[2] > 0:
                    r[2] = max(0.0, r[2] - (0.002 if self.conjuge == j else 0.001))
            self.mente.sentir_saudade()
        if self.conjuge is not None:
            s = self.sim.seres[self.conjuge]
            if cheb(self.x, self.y, s.x, s.y) <= 2:
                self.nec[SOCIAL] += 0.01
        self.nec -= dec
        np.clip(self.nec, 0, 1, out=self.nec)
        if self.nec[FOME] <= 0 or self.nec[SEDE] <= 0:
            self.saude -= 0.008
        elif self.nec[FOME] > 0.3 and self.nec[SEDE] > 0.3:
            self.saude += 0.003
        if self.nec[ENERGIA] <= 0:
            self.saude -= 0.003
        if m.inverno and self.nec[CONFORTO] <= 0:
            self.saude -= 0.003                      # frio demais
        self.nec[ENERGIA] = max(0.0, self.nec[ENERGIA] - 0.0015 * self.mente.tristeza)  # tristeza pesa no corpo
        self.saude = float(np.clip(self.saude, 0, 1))
