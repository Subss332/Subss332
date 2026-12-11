"""Junta o mundo e os 4 seres e roda o tempo."""
from collections import Counter, deque
import numpy as np

from .config import NOMES, NOMES_FILHOS, ITENS, TRACOS
from .mundo import Mundo
from .ser import Ser


class Simulacao:
    def __init__(self, genomas, semente=None, aprender=True, modo_vida=True, registrar=True, tracos=None,
                 passados=True, internet=None):
        self.rng = np.random.default_rng(semente)
        self.mundo = Mundo(self.rng)
        self.modo_vida = modo_vida        # True: desmaia e acorda. False (treino): morre.
        self.registrar = registrar
        self.eventos = []                 # (dia, hora, tipo, texto)
        self.stats = Counter()
        self.influencias = deque(maxlen=20000)   # só para medir (auditoria): quem influenciou quem
        # personalidade de nascimento: sorteada, cada um diferente
        tr = self.rng.random((len(genomas), len(TRACOS))) if tracos is None else np.asarray(tracos)
        self.seres = [Ser(i, nome, sexo, g, tr[i], self, aprender)
                      for i, (g, (nome, sexo)) in enumerate(zip(genomas, NOMES))]
        for a in self.seres:
            for b in self.seres:
                if a is not b:   # a atração inicial é só uma faísca; o resto vem da história vivida juntos
                    atr = np.clip(0.15 + 0.3 * self.compat(a, b) + self.rng.normal(0, 0.2), 0, 1)
                    a.rel[b.id] = np.array([0.0, 0.5, atr])
        if internet is not None:           # só o Caio tem internet
            caio = next((s for s in self.seres if s.nome == "Caio"), None)
            if caio is not None:
                caio.internet = internet
        if passados:                       # vidas passadas implantadas (só nós sabemos que são falsas)
            for s in self.seres:
                s.mente.memoria.implantar(s.nome, s.rng)

    def compat(self, a, b):
        return 1 - float(np.abs(a.tracos_vet - b.tracos_vet).mean())

    def parentes(self, a, b):
        return (a.id in b.pais or b.id in a.pais or
                (bool(a.pais) and bool(set(a.pais) & set(b.pais))))

    def nascer(self, mae, pai):
        """Um filho: genes misturados dos dois (com mutação). A personalidade também é herdada, com variação."""
        from .ser import Ser
        g = mae.genoma.cruzar(pai.genoma, self.rng).mutar(self.rng, 0.03)
        m = self.rng.random(len(TRACOS)) < 0.5
        tr = np.clip(np.where(m, mae.tracos_vet, pai.tracos_vet) + self.rng.normal(0, 0.1, len(TRACOS)), 0, 1)
        sexo = "M" if self.rng.random() < 0.5 else "F"
        usados = {s.nome for s in self.seres}
        livres = [n for n in NOMES_FILHOS[sexo] if n not in usados] or [f"Filho{len(self.seres)}"]
        f = Ser(len(self.seres), livres[0], sexo, g, tr, self, mae.cerebro.aprender)
        f.x, f.y = mae.x, mae.y
        f.pais = (mae.id, pai.id)
        f.nasceu = self.mundo.tick
        for o in self.seres:
            o.rel[f.id] = np.array([0.0, 0.5, 0.0])
            f.rel[o.id] = np.array([0.0, 0.5, 0.0])
        for p in (mae, pai):
            p.mente.memoria.guardar("nasceu {p}, nosso filho", f.nome, 1.0, 0.9, {"familia", "casa", "amor"})
            p.rel[f.id] = np.array([0.7, 0.9, 0.0])     # amor de pai e mãe
            f.rel[p.id] = np.array([0.6, 0.9, 0.0])
            p.filhos.append(f.id)
            p.mente.sentido = min(1.0, p.mente.sentido + 0.3)
            p.mente.alegria = min(1.0, p.mente.alegria + 0.5)
        mae.marcar_momento(pai, 3.0)
        pai.marcar_momento(mae, 3.0)
        self.seres.append(f)
        self.evento("nascimento", f"NASCEU {f.nome} ({sexo}), filho de {mae.nome} e {pai.nome}")
        return f

    # ---------- tempo ----------
    def passo(self):
        for i in self.rng.permutation(len(self.seres)):
            s = self.seres[i]
            if s.vivo:
                s.agir()
        self.mundo.avancar()

    def rodar(self, ticks):
        for _ in range(ticks):
            self.passo()
            if not any(s.vivo for s in self.seres):
                break

    # ---------- registro ----------
    def contar(self, tipo):
        self.stats[tipo] += 1

    def influencia(self, quem, tipo, p, resultado, de=None, **extra):
        """Registro (só mede, não decide): uma tentativa de influência e no que deu."""
        mt = quem.mente
        d = {"tipo": tipo, "p": float(p), "resultado": resultado, "quem": quem.nome,
             "de": de.nome if de is not None else None,
             "afinidade": float(quem.rel[de.id][0]) if de is not None else None,
             "confianca": float(quem.rel[de.id][1]) if de is not None else None,
             "tristeza": mt.tristeza, "inquietacao": mt.inquietacao, "sentido": mt.sentido}
        d.update({k: float(v) for k, v in quem.tracos.items()})
        d.update(extra)
        self.influencias.append(d)
        self.contar("infl_" + resultado)

    def evento(self, tipo, texto):
        self.stats[tipo] += 1
        if self.registrar:
            self.eventos.append((self.mundo.dia, self.mundo.hora, tipo, texto))

    # ---------- acontecimentos que envolvem duas pessoas ----------
    def casamento(self, a, b):
        a.conjuge, b.conjuge = b.id, a.id
        for x, y in ((a, b), (b, a)):
            x.rel[y.id][0] = min(1.0, x.rel[y.id][0] + 0.1)
            x.mente.memoria.guardar("me casei com {p}", y.nome, 0.9, 0.8, {"amor", "familia", "casa"})
        self.evento("casamento", f"{a.nome} e {b.nome} se CASARAM")

    def divorcio(self, quem, outro):
        quem.conjuge = outro.conjuge = None
        quem.mente.lembrar(f"a separação de {outro.nome}")
        outro.mente.lembrar(f"{quem.nome} ter me deixado")
        for x, y in ((quem, outro), (outro, quem)):
            x.rel[y.id][0] = max(-1.0, x.rel[y.id][0] - 0.2)
            x.mente.memoria.guardar("{p} e eu nos separamos", y.nome, -0.7, 0.7, {"amor", "solidao", "familia"})
        for x in (quem, outro):            # separação dói nos dois
            x.nec[3] = max(0.0, x.nec[3] - 0.4)
            x.bonus -= 0.3
        self.evento("divorcio", f"{quem.nome} se DIVORCIOU de {outro.nome}")

    def colapso(self, s):
        from .config import RAIO_VISAO
        for o in self.seres:                       # quem viu, nunca mais esquece
            if o is not s and o.vivo and max(abs(o.x - s.x), abs(o.y - s.y)) <= RAIO_VISAO:
                o.mente.gatilhos.add("finitude")
                o.mente.lembrar(f"ver {s.nome} {'morrer' if not self.modo_vida else 'desmaiar'}")
                o.mente.viu_morte = self.mundo.tick
                morreu = not self.modo_vida
                ctx = {"morte"} | ({"inverno", "frio"} if self.mundo.inverno else set())
                if o.id in s.pais or o.id in s.filhos or o.conjuge == s.id:
                    ctx.add("familia")
                o.mente.memoria.guardar("vi {p} " + ("morrer" if morreu else "cair desmaiado"), s.nome,
                                        -0.9 if morreu else -0.4, 0.9 if morreu else 0.5, ctx)
        if not self.modo_vida:
            for lv in s.livros:                    # os livros ficam no chão para os outros
                self.mundo.largar_livro(s.x, s.y, lv)
            s.livros = []
            s.vivo = False
            if s.conjuge is not None:
                self.seres[s.conjuge].conjuge = None
                s.conjuge = None
            self.evento("morte", f"{s.nome} morreu")
            return
        # modo vida: desmaia, perde metade do que carrega, acorda fraco
        perdeu = s.inv // 2
        s.inv -= perdeu
        c = s.casa_ref()
        if c is not None and c.completa:
            s.x, s.y = c.x, c.y
        s.nec[:] = np.maximum(s.nec, 0.5)
        s.saude = 0.5
        s.cerebro.recompensa -= 2.0
        s.mente.lembrar("ter desmaiado")
        s.mente.gatilhos.add("finitude")
        s.mente.memoria.guardar("apaguei de cansaço e acordei sem metade das minhas coisas", None, -0.6, 0.6,
                                {"morte", "solidao"} | ({"inverno", "frio"} if self.mundo.inverno else set()))
        self.evento("desmaio", f"{s.nome} DESMAIOU e perdeu metade das coisas")

    # ---------- resultado ----------
    def aptidao(self, ticks):
        return [s.soma_bem / ticks for s in self.seres[:4]]        # os 4 fundadores (os genomas avaliados)

    def resumo(self):
        linhas = [f"Dia {self.mundo.dia}, hora {self.mundo.hora}"]
        for s in self.seres:
            inv = ", ".join(f"{ITENS[i]} {q}" for i, q in enumerate(s.inv) if q)
            conj = self.seres[s.conjuge].nome if s.conjuge is not None else "-"
            casa = "sim" if (s.casa is not None and s.casa.completa) else (
                "em obra" if s.casa is not None else "não")
            pers = " ".join(f"{k[:3]} {v:.1f}" for k, v in s.tracos.items())
            linhas.append(f"  {s.nome} ({s.sexo}) [{pers}] bem-estar {s.bem:.2f} | cônjuge: {conj} | casa: {casa} | "
                          f"receitas: {len(s.receitas)} | {inv or 'nada'}")
        return "\n".join(linhas)
