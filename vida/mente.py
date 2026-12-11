"""A mente: emoções, memória de vida, crenças, perguntas e conclusões.

NADA AQUI DECIDE O QUE O SER FAZ. A mente só mede o que acontece por dentro:

- TRISTEZA nasce de a vida ficar PIOR DO QUE AQUILO A QUE ELE SE ACOSTUMOU (adaptação
  hedônica, como nas pessoas). Cada ser compara como está se sentindo agora com como
  costuma se sentir; a queda vira tristeza, a melhora vira alegria, e com o tempo ele se
  acostuma de novo. "Pior" é medido pelos valores DELE (o sociável sofre mais com solidão,
  o ganancioso com perdas, o empático com a dor de quem ama), então cada um fica triste
  com coisas diferentes. O que fazer com a tristeza (chorar, desabafar, ler, se isolar,
  refletir...) é escolha dele.

- CRENÇAS saem da memória de vida: ao refletir, o ser revisa o que fez e o que sentiu
  e tira conclusões próprias ("conversar me faz bem", "Caio me faz mal").

- PERGUNTAS surgem de contradições internas medidas (estar triste sem motivo no corpo,
  repetir algo que ele mesmo concluiu que faz mal, ler livros de autores desconhecidos,
  ver alguém desmaiar...). As respostas vêm de livros, de outras pessoas ou da própria
  experiência, e cada um pode chegar a uma resposta diferente.

- IDEIAS não são "instaladas". Cada ideia tem uma FORÇA (o quanto ele acredita, 0..1).
  Quando um livro, uma pessoa ou a vida apresenta uma ideia, quem decide o quanto ela
  convence é o JUÍZO dele (rede de avaliação do cérebro, moldada pela evolução), que
  enxerga a personalidade, o humor, as dúvidas, a relação com quem está falando e o
  quanto ele já acredita. Resultado: às vezes aceita, às vezes não, às vezes em parte,
  às vezes fica até MAIS contra. Ideias não praticadas perdem força com o tempo.
  O mesmo vale para aceitar a conclusão de outro e para "pegar" a dúvida de outro.
"""
from collections import deque
import numpy as np

from .config import ACOES, A, ACOES_SOCIAIS, NECESSIDADES
from .livros import IDEIAS
from .memoria import Memoria

INFINITIVO = {
    "explorar": "explorar", "obter_agua": "buscar água", "obter_madeira": "pegar madeira",
    "obter_pedra": "pegar pedra", "obter_comida": "colher comida", "obter_ouro": "procurar ouro",
    "ir_casa": "ficar em casa", "comer": "comer", "dormir": "dormir", "construir": "construir",
    "experimentar": "inventar coisas", "fabricar": "fabricar coisas", "conversar": "conversar",
    "presentear": "dar presentes", "propor_troca": "negociar", "propor_casamento": "pedir alguém em casamento",
    "divorciar": "me separar", "ensinar": "ensinar", "roubar": "roubar", "descansar": "ficar parado",
    "refletir": "pensar na vida", "ler": "ler", "buscar_livro": "procurar livros", "escrever": "escrever",
    "desabafar": "desabafar", "dar_livro": "emprestar livros", "chorar": "chorar", "orar": "orar", "guardar": "guardar coisas em casa", "intimidade": "ficar junto de alguém", "retirar": "pegar coisas guardadas", "pesquisar": "pesquisar na internet",
}
DOR = {"fome": "a fome", "sede": "a sede", "energia": "o cansaço", "social": "a solidão",
       "conforto": "o desconforto"}

# que ideias respondem que perguntas (o resto só se resolve vivendo)
RESPONDE = {
    "triste": {"impermanencia", "amizade", "luto"},
    "sentido": {"trabalho", "amor", "finitude", "fe"},
    "finitude": {"finitude", "fe"},
    "eu": {"amizade", "liberdade"},
    "habito": {"questionar", "liberdade"},
    "livre": {"liberdade"},
    "origem": {"fe"},                     # só a fé dá uma resposta
    "verdade": {"memoria"},
}
EXISTENCIAIS = {"sentido", "finitude", "origem", "livre", "eu", "verdade"}


def de(txt):
    """'a solidão' -> 'da solidão', 'o cansaço' -> 'do cansaço'."""
    if txt.startswith("a "):
        return "da " + txt[2:]
    if txt.startswith("o "):
        return "do " + txt[2:]
    return "de " + txt


def clip01(v):
    return 0.0 if v < 0 else (1.0 if v > 1 else v)


class Mente:
    def __init__(self, ser):
        self.ser = ser
        self.tristeza = 0.0
        self.alegria = 0.0
        self.agora = None                     # como ele está se sentindo (média curta)
        self.costume = None                   # como ele costuma se sentir (média longa)
        self.sentido = 0.1
        self.episodios = deque(maxlen=400)    # (h, ação, probs, recompensa, alvo)
        self.perguntas = {}                   # chave -> texto
        self.respostas = {}                   # chave -> conclusão
        self.crencas = {}                     # (tipo, sobre) -> texto
        self.forca = {}                       # ideia -> o quanto ele acredita (0..1)
        self.ideias = set()                   # as que ele de fato adotou (força >= 0.5)
        self.ja_disse = set()                 # reações já ditas em voz alta (não repetir)
        self.resolvido_em = {}
        # amor
        self.momentos = {}                    # id -> peso da história vivida juntos
        self.longe_desde = {}                 # id -> tick em que se afastou de quem ama
        self.saudade = 0.0
        self.saudade_de = None
        self.ciume = 0.0
        self.ultimo_ciume = -999
        self.ultima_saudade = -999
        # memória e medo
        self.memoria = Memoria(self)
        self.medo = 0.0
        self.viu_morte = -9999
        self.ultimo_sonho = -9999
        self.recentes = deque(maxlen=6)       # (tick, o que aconteceu comigo)
        self.causa = None
        self.diario = []                      # (dia, hora, texto)
        self.triste = False
        self.gatilhos = set()
        self.n_reflexoes = 0
        self.hipotese_origem = False
        self.ultimo_choro = -999
        self.ultimos_desabafos = {}
        self.duvidou = False
        self.bencaos = 0
        self.ultima_oracao = -999
        self.amor_por = None

    # ---------------- utilidades ----------------
    @property
    def inquietacao(self):
        return min(1.0, 0.15 * len(self.perguntas))

    def f(self, ideia):
        """Força com que ele acredita numa ideia (0 = não acredita / não conhece)."""
        return self.forca.get(ideia, 0.0)

    @property
    def tick(self):
        return self.ser.sim.mundo.tick

    def pensar_alto(self, texto, tipo="pensamento"):
        m = self.ser.sim.mundo
        self.diario.append((m.dia, m.hora, texto))
        self.ser.sim.evento(tipo, f'{self.ser.nome}: "{texto}"')

    def lembrar(self, texto):
        self.recentes.append((self.tick, texto))

    # ---------------- emoção ----------------
    def sentir(self, bem):
        """bem = bem-estar SEM as próprias emoções (senão a tristeza alimentaria a si mesma)."""
        if self.agora is None:
            self.agora = self.costume = bem
        self.agora += (bem - self.agora) / 30          # ~ meio dia
        self.costume += (bem - self.costume) / 700      # ~ 3 dias: o quanto ele se acostuma
        dec = 0.997 - 0.004 * self.f("impermanencia")       # efeito proporcional ao quanto crê
        queda = self.costume - self.agora
        neg = 0.03 * max(0.0, queda - 0.03)
        pos = 0.03 * max(0.0, -queda - 0.03) * (1 + 0.3 * self.f("finitude"))
        self._esquecer()
        self.tristeza = clip01(self.tristeza * dec + neg)
        self.alegria = clip01(self.alegria * 0.99 + pos)
        self.sentido *= 0.9995
        self.ciume *= 0.995
        if self.tick % 10 == 0:
            self.memoria.passar(10)
            self.memoria.talvez_lembrar(self.ser.rng, 0.05 * (1 + 2 * self.tristeza))
            self.medo += (self.ser.avaliar_medo() - self.medo) * 0.2
        if neg > 0 and self.causa is None:
            self.causa = self._atribuir()
        if self.tristeza < 0.1:
            self.causa = None
        s = self.ser
        if not self.triste and self.tristeza > 0.45:
            self.triste = True
            motivo = f" ({self.causa})" if self.causa else ""
            s.sim.evento("tristeza", f"{s.nome} ficou TRISTE{motivo}")
        elif self.triste and self.tristeza < 0.2:
            self.triste = False
            s.sim.evento("melhorou", f"{s.nome} se sentiu melhor")

    def _atribuir(self):
        """Tenta entender o que doeu (só descreve, não muda nada)."""
        for t, txt in reversed(self.recentes):
            if self.tick - t <= 120:
                return txt
        s = self.ser
        baixa = int(np.argmin(s.nec))
        if s.nec[baixa] < 0.3:
            return DOR[NECESSIDADES[baixa]]
        if not s.sucesso:
            return f"não conseguir {INFINITIVO[s.ultima_acao]}"
        return None

    def sentir_saudade(self):
        """Sentir falta de quem se ama quando está longe (ou se foi)."""
        s = self.ser
        maior, quem = 0.0, None
        for j, r in s.rel.items():
            o = s.sim.seres[j]
            familia = j in s.pais or j in s.filhos
            ama = max(r[2], 0.9 if s.conjuge == j else 0.0, 0.8 * max(r[0], 0) if familia else 0.0)
            if ama < 0.5:                           # saudade é de quem se ama de verdade, não de conhecidos
                continue
            longe = not o.vivo or max(abs(o.x - s.x), abs(o.y - s.y)) > 12
            if not longe:
                self.longe_desde.pop(j, None)
                continue
            ini = self.longe_desde.setdefault(j, self.tick)
            v = ama * min(1.0, (self.tick - ini) / 720)
            if v > maior:
                maior, quem = v, o
        self.saudade = maior
        self.saudade_de = quem.id if quem is not None else None
        if maior > 0.5 and self.tick - self.ultima_saudade > 720:
            self.ultima_saudade = self.tick
            self.pensar_alto(f"Sinto falta de {quem.nome}." if quem.vivo else f"{quem.nome} não volta mais...", "saudade")

    def sentir_ciume(self, amado, rival, quanto):
        quanto *= 1 - 0.5 * self.f("ciume")
        self.ciume = clip01(self.ciume + quanto)
        s = self.ser
        s.rel[rival.id][0] = max(-1.0, s.rel[rival.id][0] - 0.03 * quanto)
        self.lembrar(f"ver {amado.nome} com {rival.nome}")
        if self.ciume > 0.3 and self.tick - self.ultimo_ciume > 240:
            self.ultimo_ciume = self.tick
            self.pensar_alto(f"Vi {amado.nome} com {rival.nome}... isso me corrói por dentro.", "ciume")

    def consolar(self, quanto):
        self.tristeza = clip01(self.tristeza - quanto)

    # ---------------- memória de vida ----------------
    def registrar(self, h, a, p, r, alvo):
        self.episodios.append((h, a, p, r, alvo))

    # ---------------- pensar ----------------
    def refletir(self):
        """Revisar a própria vida: reaprende com o passado, forma crenças, questiona."""
        self.n_reflexoes += 1
        eps = list(self.episodios)
        if len(eps) >= 20:
            idx = self.ser.rng.choice(len(eps), size=min(40, len(eps)), replace=False)
            self.ser.cerebro.revisar([eps[i] for i in idx])
            self._formar_crencas(eps)
        self.checar_perguntas()
        self.tentar_responder()
        self.sentido = clip01(self.sentido + 0.004 * (0.5 + self.ser.tracos["curiosidade"]))

    def ruminar(self):
        """Pensamentos que vêm sozinhos, sem a pessoa decidir pensar."""
        self.checar_perguntas()

    def _formar_crencas(self, eps):
        s = self.ser
        rs = np.array([e[3] for e in eps])
        acoes = np.array([e[1] for e in eps])
        base = rs.mean()
        medias = {}
        for a in np.unique(acoes):
            m = acoes == a
            if m.sum() >= 6:
                medias[int(a)] = rs[m].mean() - base
        if medias:
            melhor = max(medias, key=medias.get)
            pior = min(medias, key=medias.get)
            if medias[melhor] > 0.03:
                self._crenca("bom", melhor, f"Aprendi que {INFINITIVO[ACOES[melhor]]} me faz bem.")
            if medias[pior] < -0.03 and pior != melhor:
                self._crenca("ruim", pior, f"Percebi que {INFINITIVO[ACOES[pior]]} não me faz bem.")
        # pessoas
        por_pessoa = {}
        for _, a, _, r, alvo in eps:
            if alvo is not None and ACOES[a] in ACOES_SOCIAIS:
                por_pessoa.setdefault(alvo, []).append(r)
        for pid, lista in por_pessoa.items():
            if len(lista) < 5:
                continue
            d = float(np.mean(lista)) - base
            nome = s.sim.seres[pid].nome
            if d > 0.04:
                if self._crenca("pessoa_bom", pid, f"Eu fico bem perto de {nome}."):
                    s.rel[pid][0] = min(1.0, s.rel[pid][0] + 0.05)
            elif d < -0.04:
                if self._crenca("pessoa_ruim", pid, f"{nome} não me faz bem."):
                    s.rel[pid][0] = max(-1.0, s.rel[pid][0] - 0.05)

    def _crenca(self, tipo, sobre, texto):
        oposto = {"bom": "ruim", "ruim": "bom", "pessoa_bom": "pessoa_ruim", "pessoa_ruim": "pessoa_bom"}[tipo]
        if (tipo, sobre) in self.crencas:
            return False
        if (oposto, sobre) in self.crencas:
            del self.crencas[(oposto, sobre)]
            texto = "Mudei de ideia. " + texto
        self.crencas[(tipo, sobre)] = texto
        self.pensar_alto(texto, "crenca")
        return True

    def _melhor_coisa(self):
        boas = [k for k in self.crencas if k[0] in ("bom", "pessoa_bom")]
        if not boas:
            return None
        tipo, sobre = boas[self.ser.rng.integers(len(boas))]
        if tipo == "bom":
            return INFINITIVO[ACOES[sobre]]
        return f"estar perto de {self.ser.sim.seres[sobre].nome}"

    # ---------------- perguntas ----------------
    def perguntar(self, chave, texto):
        if chave in self.perguntas:
            return
        if chave in self.respostas:
            if chave not in ("triste", "amor") or self.tick - self.resolvido_em.get(chave, -999) < 480:
                return
            del self.respostas[chave]          # a dúvida voltou (não na mesma hora em que se resolveu)
        self.perguntas[chave] = texto
        self.pensar_alto(texto, "pergunta")

    def checar_perguntas(self):
        s = self.ser
        rng = s.rng
        if self.tristeza > 0.4:
            extra = f" Será que é por causa {de(self.causa)}?" if self.causa else ""
            self.perguntar("triste", "Por que eu estou tão triste?" + extra)
        eps = list(self.episodios)[-120:]
        rotina = 0.0
        if len(eps) >= 60:
            cont = np.bincount([e[1] for e in eps], minlength=len(ACOES))
            rotina = cont.max() / len(eps)
        corpo_ok = float(np.mean(s.nec)) > 0.55
        if (corpo_ok and self.tristeza > 0.25 and self.alegria < 0.15) or (rotina > 0.45 and self.alegria < 0.1):
            self.perguntar("sentido", "Pra que serve tudo isso? Comer, beber, dormir... e tudo de novo amanhã?")
        recentes = [e[1] for e in eps[-60:]]
        for (tipo, a), _ in list(self.crencas.items()):
            if tipo != "ruim":
                continue
            if recentes and recentes.count(a) / len(recentes) > 0.25:
                self.perguntar("habito", f"Por que eu continuo a {INFINITIVO[ACOES[a]]} se isso não me faz bem?")
            if s.ultima_acao == ACOES[a] and rng.random() < 0.3:
                self.perguntar("livre", f"Eu sabia que {INFINITIVO[ACOES[a]]} não me faz bem e fiz mesmo assim. "
                                        "Eu escolho o que faço... ou alguma coisa escolhe por mim?")
        outros = [o for o in s.sim.seres if o is not s]
        if self.n_reflexoes >= 2 and outros and max(s.sim.compat(s, o) for o in outros) < 0.68:
            self.perguntar("eu", "Por que eu sou tão diferente dos outros?")
        for o in outros:
            if (s.rel[o.id][2] > 0.65 and s.rel[o.id][0] > 0.2 and s.conjuge is None
                    and "amor" not in self.perguntas):
                self.amor_por = o.id
                self.perguntar("amor", f"Será que {o.nome} sente por mim o mesmo que eu sinto?")
                break
        for g in list(self.gatilhos):
            self.gatilhos.discard(g)
            if g == "finitude":
                self.perguntar("finitude", "O que acontece quando a gente apaga? E se um dia eu não acordar mais?")
            elif g == "origem":
                self.perguntar("origem", "Quem escreveu esses livros? Existiu alguém antes de nós?")

    def resolver(self, chave, texto, fala=None):
        """texto = a conclusão que ele guarda; fala = o que ele diz (None: o próprio texto; "": nada)."""
        if chave not in self.perguntas:
            return False
        del self.perguntas[chave]
        self.respostas[chave] = texto
        self.resolvido_em[chave] = self.tick
        self.sentido = clip01(self.sentido + 0.1)
        self.ser.bonus += 0.2
        if fala is None:
            fala = texto
        if fala:
            self.pensar_alto(fala, "conclusao")
        else:
            self.ser.sim.contar("conclusao")
        return True

    def tentar_responder(self):
        s = self.ser
        # chegar a uma resposta própria: o JUÍZO dele decide se confia no que pensou
        # (antes era uma fórmula fixa de curiosidade; agora a evolução decide o que pesa)
        chance = 0.12 * s.convencimento("propria") * (1 + self.f("questionar"))
        for chave in list(self.perguntas):
            if chave == "triste" and self.tristeza < 0.3:
                c = f"Acho que era {self.causa}. " if self.causa else ""
                self.resolver(chave, c + "Já passou.")
                continue
            if chave == "habito":
                ruins = [a for (t, a) in self.crencas if t == "ruim"]
                rec = [e[1] for e in list(self.episodios)[-60:]]
                if rec and all(rec.count(a) / len(rec) < 0.1 for a in ruins):
                    self.resolver(chave, "Consegui mudar. Eu não sou obrigado a repetir o que me faz mal.")
                continue
            if chave == "origem":
                if not self.hipotese_origem and s.rng.random() < chance:
                    self.hipotese_origem = True
                    self.pensar_alto("Talvez os Antigos fossem como nós... e alguém, um dia, vai ler o que nós deixarmos.")
                continue
            if chave == "amor" or s.rng.random() >= chance:
                continue
            melhor = self._melhor_coisa()
            if chave == "sentido" and melhor:
                self.resolver(chave, f"Talvez o sentido seja {melhor}. É o que me faz bem.")
            elif chave == "finitude" and melhor:
                self.resolver(chave, f"Se um dia eu não acordar, quero ter aproveitado o tempo para {melhor}.")
            elif chave == "eu":
                self.resolver(chave, "Ser diferente é o que me faz ser eu.")
            elif chave == "livre":
                self.resolver(chave, "Acho que eu escolho... mas nem sempre sei por quê.")
            elif chave == "triste":
                self.resolver(chave, "Acho que a tristeza também faz parte de estar vivo.")
            elif chave == "verdade":
                self.resolver(chave, "Talvez não importe se aconteceu mesmo. O que eu sinto é meu.")

    # ---------------- influência (livros, pessoas, a própria vida) ----------------
    def receber_ideia(self, ideia, fonte, de=None, livro=False, intensidade=1.0, origem=None):
        """Uma ideia chega até ele. Quanto convence sai do juízo DELE (rede de avaliação).

        nova força = antiga + intensidade * (p*(1-antiga) - 0.3*(1-p)*antiga)
        p alto: passa a acreditar mais. p baixo: ignora ou até passa a acreditar MENOS.
        """
        s = self.ser
        antes = self.f(ideia)
        p = s.convencimento("ideia", de=de, ideia=ideia, livro=livro)
        depois = clip01(antes + intensidade * (p * (1 - antes) - 0.3 * (1 - p) * antes))
        self.forca[ideia] = depois
        if antes < 0.5:
            res = "aceitou" if depois >= 0.5 else ("parcial" if depois - antes >= 0.05 else "rejeitou")
        else:
            res = "reforcou" if depois >= antes else "abalou"
        s.sim.influencia(s, "ideia", p, res, de, ideia=ideia,
                         fonte=origem or ("livro" if livro else ("pessoa" if de is not None else "vida")))
        if res == "aceitou":
            self._adotar(ideia, fonte)
        elif ideia in self.ideias and depois < 0.5:
            self._perder(ideia)
        elif res in ("parcial", "rejeitou") and (ideia, res) not in self.ja_disse:
            self.ja_disse.add((ideia, res))
            if ideia == "fe":
                self.duvidou = True
                txt = (f"{fonte}... Será que existe mesmo um Criador? Pode ser. Ainda não sei." if res == "parcial"
                       else f"{fonte}... Um Criador? Não acredito nisso.")
            else:
                frase = IDEIAS[ideia]
                txt = (f'{fonte}: "{frase}" Faz algum sentido... mas não estou convencido.' if res == "parcial"
                       else f'{fonte}: "{frase}" Não concordo.')
            self.pensar_alto(txt, "duvida" if res == "parcial" else "rejeicao")
        return res

    def reforcar(self, ideia, quanto):
        """Praticar uma ideia (orar, por exemplo) a mantém viva."""
        antes = self.f(ideia)
        if antes <= 0:
            return
        self.forca[ideia] = clip01(antes + quanto * (1 - antes))
        if antes < 0.5 <= self.forca[ideia]:
            self._adotar(ideia, "De tanto praticar, percebi")

    def _adotar(self, ideia, fonte):
        self.ideias.add(ideia)
        self.sentido = clip01(self.sentido + 0.1)
        self.pensar_alto(f"{fonte}: \"{IDEIAS[ideia]}\"", "ideia")
        if ideia == "fe":
            self.ser.sim.evento("converteu", f"{self.ser.nome} passou a crer no Criador")
        resolveu = [self.resolver(chave, IDEIAS[ideia], fala="")
                    for chave, ideias in RESPONDE.items() if ideia in ideias and chave in self.perguntas]
        if any(resolveu):
            self.pensar_alto("Isso responde o que eu vinha me perguntando.", "conclusao")

    def _perder(self, ideia):
        self.ideias.discard(ideia)
        if ideia == "fe":
            self.pensar_alto("Já não sei se o Criador existe... faz tempo que não sinto nada.", "perdeu_fe")
        else:
            self.pensar_alto(f'Eu acreditava que "{IDEIAS[ideia]}" ...hoje já não tenho certeza.', "duvida")

    def _esquecer(self):
        """O que não é relido, conversado nem praticado vai perdendo força (bem devagar)."""
        for ideia in list(self.forca):
            self.forca[ideia] *= 0.9999
            if ideia in self.ideias and self.forca[ideia] < 0.5:
                self._perder(ideia)

    def receber_conclusao(self, chave, texto, de=None, livro=False, fala=None):
        """Alguém conta a resposta a que chegou. Ele concorda ou não (juízo dele).
        texto = a conclusão em si (se aceitar, vira DELE); fala = como ele conta o que ouviu."""
        s = self.ser
        p = s.convencimento("conclusao", de=de, livro=livro)
        ok = bool(s.rng.random() < p)
        s.sim.influencia(s, "conclusao", p, "aceitou" if ok else "rejeitou", de,
                         chave=chave, fonte="livro" if livro else "pessoa")
        if ok:
            self.resolver(chave, texto, fala=fala)
        elif ("conclusao", chave) not in self.ja_disse:
            self.ja_disse.add(("conclusao", chave))
            quem = de.nome if de is not None else "Quem escreveu"
            self.pensar_alto(f"{quem} acha que tem a resposta... mas pra mim não é bem assim.", "rejeicao")
        return ok

    def receber_duvida(self, chave, texto, de):
        """Ouvir a angústia de alguém pode (ou não) virar uma pergunta minha também."""
        s = self.ser
        p = s.convencimento("duvida", de=de)
        ok = bool(s.rng.random() < p)
        s.sim.influencia(s, "duvida", p, "aceitou" if ok else "rejeitou", de, chave=chave, fonte="pessoa")
        if ok:
            self.perguntar(chave, texto)
        return ok

    def resultado_amor(self, pid, aceitou):
        if "amor" in self.perguntas and self.amor_por == pid:
            nome = self.ser.sim.seres[pid].nome
            self.resolver("amor", f"Sim... {nome} sente o mesmo." if aceitou else f"Agora eu sei: {nome} não sente o mesmo.")
