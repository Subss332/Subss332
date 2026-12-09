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
"""
from collections import deque
import numpy as np

from .config import ACOES, A, ACOES_SOCIAIS, NECESSIDADES
from .livros import IDEIAS

INFINITIVO = {
    "explorar": "explorar", "obter_agua": "buscar água", "obter_madeira": "pegar madeira",
    "obter_pedra": "pegar pedra", "obter_comida": "colher comida", "obter_ouro": "procurar ouro",
    "ir_casa": "ficar em casa", "comer": "comer", "dormir": "dormir", "construir": "construir",
    "experimentar": "inventar coisas", "fabricar": "fabricar coisas", "conversar": "conversar",
    "presentear": "dar presentes", "propor_troca": "negociar", "propor_casamento": "pedir alguém em casamento",
    "divorciar": "me separar", "ensinar": "ensinar", "roubar": "roubar", "descansar": "ficar parado",
    "refletir": "pensar na vida", "ler": "ler", "buscar_livro": "procurar livros", "escrever": "escrever",
    "desabafar": "desabafar", "dar_livro": "emprestar livros", "chorar": "chorar", "orar": "orar",
}
DOR = {"fome": "a fome", "sede": "a sede", "energia": "o cansaço", "social": "a solidão",
       "conforto": "o desconforto"}

# que ideias respondem que perguntas (o resto só se resolve vivendo)
RESPONDE = {
    "triste": {"impermanencia", "amizade"},
    "sentido": {"trabalho", "amor", "finitude", "fe"},
    "finitude": {"finitude", "fe"},
    "eu": {"amizade", "liberdade"},
    "habito": {"questionar", "liberdade"},
    "livre": {"liberdade"},
    "origem": {"fe"},                     # só a fé dá uma resposta
}
EXISTENCIAIS = {"sentido", "finitude", "origem", "livre", "eu"}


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
        self.ideias = set()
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
        dec = 0.993 if "impermanencia" in self.ideias else 0.997
        queda = self.costume - self.agora
        neg = 0.03 * max(0.0, queda - 0.03)
        pos = 0.03 * max(0.0, -queda - 0.03) * (1.3 if "finitude" in self.ideias else 1.0)
        self.tristeza = clip01(self.tristeza * dec + neg)
        self.alegria = clip01(self.alegria * 0.99 + pos)
        self.sentido *= 0.9995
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
            if chave not in ("triste", "amor"):
                return
            del self.respostas[chave]          # a dúvida voltou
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
        if self.n_reflexoes >= 2 and outros and max(s.sim.compat[s.id][o.id] for o in outros) < 0.68:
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

    def resolver(self, chave, texto):
        if chave not in self.perguntas:
            return
        del self.perguntas[chave]
        self.respostas[chave] = texto
        self.sentido = clip01(self.sentido + 0.1)
        self.ser.bonus += 0.2
        self.pensar_alto(texto, "conclusao")

    def tentar_responder(self):
        s = self.ser
        chance = 0.06 * (0.5 + s.tracos["curiosidade"]) * (2 if "questionar" in self.ideias else 1)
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

    def chance_de_crer(self):
        """Ninguém é obrigado a crer: quem sofre e se pergunta tende a aceitar; o curioso duvida."""
        s = self.ser
        p = 0.3 + 0.5 * self.tristeza + 0.3 * self.inquietacao + 0.25 * (1 - s.tracos["curiosidade"])
        p += 0.1 * self.bencaos
        return clip01(p)

    def aprender_ideia(self, ideia, fonte):
        if ideia in self.ideias:
            return False
        if ideia == "fe" and self.ser.rng.random() > self.chance_de_crer():
            if not self.duvidou:
                self.duvidou = True
                self.pensar_alto(f"{fonte} que existe um Criador... Não sei se acredito nisso.", "duvida")
            return False
        self.ideias.add(ideia)
        self.sentido = clip01(self.sentido + 0.1)
        if ideia == "liberdade":
            self.ser.temperatura *= 0.85
        self.pensar_alto(f"{fonte}: \"{IDEIAS[ideia]}\"", "ideia")
        for chave, ideias in RESPONDE.items():
            if ideia in ideias and chave in self.perguntas:
                self.resolver(chave, IDEIAS[ideia])
        return True

    def resultado_amor(self, pid, aceitou):
        if "amor" in self.perguntas and self.amor_por == pid:
            nome = self.ser.sim.seres[pid].nome
            self.resolver("amor", f"Sim... {nome} sente o mesmo." if aceitou else f"Agora eu sei: {nome} não sente o mesmo.")
