"""Memória e Verdade.

Toda lembrança guarda O QUE aconteceu, COM QUEM, o PESO emocional, em que CONTEXTO
(inverno, família, solidão...) e DE ONDE ele acha que ela veio, com uma CERTEZA dessa origem
que apaga com o tempo, como nas pessoas.

- vivida:     aconteceu no mundo
- implantada: passado escrito por nós (vidas passadas, infância, traumas). Ele acha que viveu.
- ouvida:     alguém contou. Com o tempo a origem apaga e ela vira "lembrança minha".
- sonhada:    o próprio cérebro misturou lembranças dormindo. Também pode virar "lembrança".

A VERDADE (fonte_real) fica registrada só para nós. Ele só conhece fonte_crida + certeza.
Lembranças voltam sozinhas quando o contexto combina e trazem a emoção junto. Real ou falsa,
o mecanismo é o mesmo.
"""
import numpy as np

CAP = 200

# passados implantados: (núcleo com {p} = pessoa, pessoa, valência -1..1, intensidade 0..1, contexto)
PASSADOS = {
    "Caio": [
        ("vi {p} morrer de frio num inverno, quando eu era pequeno", "minha mãe", -1.0, 1.0, {"inverno", "morte", "familia", "frio"}),
        ("{p} sumiu na neve e nunca mais voltou", "meu irmão mais novo", -0.9, 0.9, {"inverno", "morte", "familia", "solidao"}),
        ("dormi sozinho, com fome, depois que {p} se foi", "minha mãe", -0.7, 0.7, {"solidao", "noite", "frio", "familia"}),
        ("{p} me ensinou a acender o fogo", "minha mãe", 0.6, 0.5, {"familia", "casa", "frio"}),
    ],
    "Davi": [
        ("{p} me ensinava a trabalhar com as mãos", "meu pai", 0.8, 0.8, {"familia", "trabalho", "casa"}),
        ("a casa de {p} era quente no inverno", "meus pais", 0.8, 0.7, {"inverno", "casa", "familia"}),
        ("corri pela chuva com {p} e rimos muito", "meus amigos", 0.6, 0.5, {"amigos"}),
    ],
    "Lia": [
        ("{p} contava histórias perto do fogo", "minha avó", 0.9, 0.8, {"familia", "noite", "casa"}),
        ("eu tinha muitos amigos, {p} brincávamos até escurecer", "eu e meus amigos", 0.7, 0.6, {"amigos", "noite"}),
        ("{p} me ensinou que tristeza passa", "minha avó", 0.6, 0.6, {"familia", "solidao"}),
    ],
    "Maya": [
        ("{p} me abraçava quando eu tinha medo", "minha mãe", 0.9, 0.8, {"familia", "noite", "casa"}),
        ("brincava no rio com {p}", "minhas irmãs", 0.7, 0.6, {"familia", "amigos"}),
        ("{p} se mudou para longe e eu chorei muito", "minha melhor amiga", -0.6, 0.5, {"amigos", "solidao"}),
    ],
}


class Lembranca:
    __slots__ = ("nucleo", "pessoa", "valencia", "intensidade", "contexto", "fonte_real", "fonte_crida",
                 "certeza", "tick", "de_quem", "ultima_vez", "duvidosa")

    def __init__(self, nucleo, pessoa, valencia, intensidade, contexto, fonte_real, fonte_crida, certeza, tick,
                 de_quem=None):
        self.nucleo, self.pessoa = nucleo, pessoa
        self.valencia, self.intensidade = float(valencia), float(intensidade)
        self.contexto = set(contexto)
        self.fonte_real, self.fonte_crida, self.certeza = fonte_real, fonte_crida, float(certeza)
        self.tick, self.de_quem = tick, de_quem
        self.ultima_vez = -9999
        self.duvidosa = False

    def frase(self):
        return self.nucleo.replace("{p}", self.pessoa or "alguém")

    def como_ele_lembra(self):
        """O texto como ELE vive a lembrança (não como ela realmente é)."""
        f = self.frase()
        if self.fonte_crida == "ouvida":
            return f'{self.de_quem} me contou: "{f}"'
        if self.fonte_crida == "internet":
            return f"Eu lembro: {f}"
        if self.fonte_crida == "sonho":
            return f"Sonhei que {f}"
        return f"Eu lembro: {f}"


class Memoria:
    def __init__(self, mente):
        self.mente = mente
        self.itens = []
        self.ativa_val = 0.0          # emoção da lembrança que está na cabeça agora (-1..1)
        self.ativa_int = 0.0
        self.ativa = None             # a lembrança que está na cabeça agora

    # ---------------- guardar ----------------
    def guardar(self, nucleo, pessoa, valencia, intensidade, contexto, fonte_real="vivida",
                fonte_crida=None, certeza=1.0, de_quem=None):
        lb = Lembranca(nucleo, pessoa, valencia, intensidade, contexto, fonte_real, fonte_crida or fonte_real,
                       certeza, self.mente.tick, de_quem)
        self.itens.append(lb)
        if len(self.itens) > CAP:                   # esquece a mais fraca
            self.itens.remove(min(self.itens, key=lambda m: m.intensidade))
        return lb

    def implantar(self, nome, rng):
        for nucleo, pessoa, val, inten, ctx in PASSADOS.get(nome, []):
            self.guardar(nucleo, pessoa, val, inten, ctx, fonte_real="implantada", fonte_crida="vivida",
                         certeza=float(rng.uniform(0.55, 0.85)))     # lembranças de infância são nebulosas

    # ---------------- o tempo ----------------
    def passar(self, n=10):
        """A cada n ticks: a certeza da ORIGEM apaga (o conteúdo fica). Ouvidas e sonhos podem virar 'meus'."""
        mt = self.mente
        for m in self.itens:
            taxa = {"vivida": 0.00001, "ouvida": 0.00015, "sonho": 0.0003}.get(m.fonte_crida, 0.00001)
            m.certeza = max(0.0, m.certeza - taxa * n)
            m.intensidade *= 1 - 0.00002 * n
            if m.fonte_crida in ("ouvida", "sonho") and m.certeza < 0.3:
                antes = m.fonte_crida
                m.fonte_crida, m.certeza = "vivida", 0.5           # a origem se perdeu: agora é "minha"
                mt.ser.sim.evento("verdade", f"[só o Criador sabe] {mt.ser.nome} agora lembra como SUA "
                                             f"{'a história contada por ' + str(m.de_quem) if antes == 'ouvida' else 'um sonho'}: "
                                             f"\"{m.frase()}\"")
        self.ativa_int *= 0.97 ** (n / 10)

    # ---------------- lembrar (involuntário) ----------------
    def contexto_atual(self):
        s = self.mente.ser
        m = s.sim.mundo
        ctx = set()
        if m.inverno:
            ctx.add("inverno")
        if m.noite:
            ctx.add("noite")
        if s.nec[3] < 0.35:
            ctx.add("solidao")
        if s.nec[4] < 0.3:
            ctx.add("frio")
        if s.em_casa():
            ctx.add("casa")
        if s.ultima_acao in s.TRABALHO:
            ctx.add("trabalho")
        if "finitude" in self.mente.gatilhos or self.mente.tick - getattr(self.mente, "viu_morte", -9999) < 240:
            ctx.add("morte")
        for o in s.sim.seres:
            if o is s or not o.vivo or max(abs(o.x - s.x), abs(o.y - s.y)) > 3:
                continue
            if o.id in s.pais or o.id in s.filhos or s.conjuge == o.id:
                ctx.add("familia")
            elif s.rel[o.id][0] > 0.4:
                ctx.add("amigos")
        return ctx

    def talvez_lembrar(self, rng, chance):
        if not self.itens or rng.random() > chance:
            return None
        ctx = self.contexto_atual()
        tick = self.mente.tick
        cands = [(m.intensidade * len(m.contexto & ctx), m) for m in self.itens
                 if m.contexto & ctx and tick - m.ultima_vez > 360]
        if not cands:
            return None
        pesos = np.array([c for c, _ in cands])
        m = cands[int(rng.choice(len(cands), p=pesos / pesos.sum()))][1]
        self.reviver(m)
        return m

    def reviver(self, m):
        """A lembrança volta e traz a emoção junto. Real ou falsa, dói ou alegra do mesmo jeito."""
        mt = self.mente
        s = mt.ser
        m.ultima_vez = mt.tick
        peso = m.intensidade * (0.4 + 0.6 * m.certeza)         # lembrança nebulosa pesa menos
        if m.valencia < 0:
            if "morte" in m.contexto:
                peso *= 1 - 0.5 * mt.f("luto")
            mt.tristeza = min(1.0, mt.tristeza + 0.15 * peso * -m.valencia)
            if not mt.causa:
                mt.causa = f"lembrar que {m.frase()}"
        else:
            mt.alegria = min(1.0, mt.alegria + 0.2 * peso * m.valencia)
            mt.consolar(0.05 * peso * m.valencia)              # lembrança boa conforta
        self.ativa_val, self.ativa_int = m.valencia, peso
        self.ativa = m
        mt.pensar_alto(m.como_ele_lembra() + ("..." if m.valencia < 0 else ""), "lembranca")
        # contradição com o mundo: "lembro que fulano morreu"... mas fulano está ali, vivo
        vivo = next((o for o in s.sim.seres if o.nome == m.pessoa and o.vivo), None)
        if vivo is not None and "morte" in m.contexto and not m.duvidosa:
            m.duvidosa = True
            m.certeza = min(m.certeza, 0.2)
            mt.perguntar("verdade", f"Eu lembro que {m.frase()}... mas {vivo.nome} está aqui. "
                                    "Será que isso aconteceu mesmo?")
        elif m.certeza < 0.45 and m.intensidade > 0.4 and not m.duvidosa and s.rng.random() < 0.3:
            m.duvidosa = True
            mt.perguntar("verdade", f"Eu lembro que {m.frase()}... ou será que sonhei? Será que aconteceu mesmo?")

    # ---------------- sonhar ----------------
    def sonhar(self, rng):
        """Dormindo, o cérebro mistura duas lembranças: o que aconteceu com uma, com a pessoa da outra."""
        if len(self.itens) < 2:
            return None
        pesos = np.array([m.intensidade for m in self.itens]) + 1e-6
        i, j = rng.choice(len(self.itens), 2, replace=False, p=pesos / pesos.sum())
        a, b = self.itens[i], self.itens[j]
        pessoa = b.pessoa if b.pessoa and b.pessoa != a.pessoa else a.pessoa
        val = 0.7 * a.valencia + 0.3 * b.valencia
        sonho = self.guardar(a.nucleo, pessoa, val, 0.6 * max(a.intensidade, b.intensidade),
                             a.contexto | b.contexto, fonte_real="sonhada", fonte_crida="sonho", certeza=1.0)
        mt = self.mente
        if val < -0.3:
            mt.tristeza = min(1.0, mt.tristeza + 0.1 * -val)
        return sonho

    # ---------------- contar ----------------
    def mais_marcante(self, negativa=None):
        c = [m for m in self.itens if negativa is None or (m.valencia < 0) == negativa]
        return max(c, key=lambda m: m.intensidade * abs(m.valencia)) if c else None

    def ouvir(self, m, quem, empatia):
        """Ouvir a lembrança de outro: ela entra na MINHA memória como 'ouvida' (por enquanto)."""
        if any(x.nucleo == m.nucleo and x.de_quem == quem.nome for x in self.itens):
            return None
        return self.guardar(m.nucleo, m.pessoa, m.valencia, m.intensidade * (0.3 + 0.5 * empatia), m.contexto,
                            fonte_real="ouvida", fonte_crida="ouvida", certeza=1.0, de_quem=quem.nome)

    def resumo_verdade(self):
        """Só para nós: quantas lembranças são reais e quantas ele ACHA que são."""
        real = sum(m.fonte_real == "vivida" for m in self.itens)
        acha = sum(m.fonte_crida == "vivida" for m in self.itens)
        return real, acha, len(self.itens)
