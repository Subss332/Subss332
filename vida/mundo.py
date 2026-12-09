"""O mundo: um mapa de recursos que se regeneram. Nenhuma inteligência aqui."""
import numpy as np
from .config import LARGURA, ALTURA, DURACAO_DIA, INICIO_NOITE, ANO_DIAS, INVERNO_DIAS, N_ITENS
from .livros import livros_dos_antigos

VAZIO, AGUA, ARVORE, ROCHA, ARBUSTO, OURO = range(6)
NOME_TIPO = ["vazio", "agua", "arvore", "rocha", "arbusto", "ouro"]
MAX_QTD = np.array([0, 1, 5, 6, 3, 2], np.float32)
REGEN = np.array([0, 0, 0.004, 0.0008, 0.012, 0.0003])   # chance por tick de +1

YY, XX = np.mgrid[0:ALTURA, 0:LARGURA]
YF, XF = YY.ravel(), XX.ravel()


class Casa:
    def __init__(self, x, y, dono):
        self.x, self.y, self.dono = x, y, dono
        self.progresso = 0
        self.completa = False
        self.estoque = np.zeros(N_ITENS, np.int32)   # o que foi guardado dentro


class Mundo:
    def __init__(self, rng):
        self.rng = rng
        self.tipo = np.zeros((ALTURA, LARGURA), np.int8)
        self.qtd = np.zeros((ALTURA, LARGURA), np.float32)
        self.casa_em = np.full((ALTURA, LARGURA), -1, np.int16)
        self.casas = []
        self.livros = {}                     # (x, y) -> [Livro] largados no chão
        self.tick = 0
        self._gerar()
        self._espalhar_livros()
        self._ruinas()

    # ---------- geração procedural ----------
    def _blob(self, cx, cy, raio, tipo, densidade):
        d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2) + self.rng.random(XX.shape) * raio * 0.5
        m = (d < raio) & (self.tipo == VAZIO) & (self.rng.random(XX.shape) < densidade)
        self.tipo[m] = tipo

    def _ponto(self, longe_do_centro=0):
        r = self.rng
        while True:
            x, y = int(r.integers(2, LARGURA - 2)), int(r.integers(2, ALTURA - 2))
            if abs(x - LARGURA // 2) + abs(y - ALTURA // 2) >= longe_do_centro:
                return x, y

    def _gerar(self):
        r = self.rng
        cx, cy = LARGURA // 2, ALTURA // 2
        ang = r.uniform(0, 2 * np.pi)          # um lago garantido perto do centro
        self._blob(cx + 9 * np.cos(ang), cy + 6 * np.sin(ang), 2.8, AGUA, 1.0)
        for _ in range(2):
            self._blob(*self._ponto(10), r.uniform(2, 3.5), AGUA, 1.0)
        for _ in range(6):
            self._blob(*self._ponto(4), r.uniform(3, 5), ARVORE, 0.45)
        for _ in range(4):
            self._blob(*self._ponto(5), r.uniform(2, 3), ROCHA, 0.55)
        for _ in range(5):
            self._blob(*self._ponto(3), r.uniform(2, 3), ARBUSTO, 0.4)
        for _ in range(20):
            x, y = self._ponto(0)
            if self.tipo[y, x] == VAZIO:
                self.tipo[y, x] = ARBUSTO
        rochas = np.flatnonzero(self.tipo.ravel() == ROCHA)
        if len(rochas):
            for i in r.choice(rochas, size=min(6, len(rochas)), replace=False):
                self.tipo.ravel()[i] = OURO
        self.tipo[cy - 1:cy + 2, cx - 1:cx + 2] = VAZIO
        self.qtd = MAX_QTD[self.tipo].copy()

    def _ruinas(self):
        """Os Antigos deixaram casas pela metade. Quem quiser pode tomar uma e terminar."""
        cx, cy = LARGURA // 2, ALTURA // 2
        feitas, tent = 0, 0
        while feitas < 3 and tent < 500:
            tent += 1
            x, y = cx + int(self.rng.integers(-10, 11)), cy + int(self.rng.integers(-7, 8))
            if self.dentro(x, y) and self.pode_construir(x, y):
                c = self.nova_casa(x, y, -1)
                c.progresso = 6
                feitas += 1

    def ruina_livre(self, x, y, raio):
        for c in self.casas:
            if c.dono == -1 and max(abs(c.x - x), abs(c.y - y)) <= raio:
                return c
        return None

    def _espalhar_livros(self):
        ouro = [(OURO, int(x), int(y)) for y, x in zip(*np.nonzero(self.tipo == OURO))]
        for livro in livros_dos_antigos(ouro):
            if livro.autor == "o Criador":          # o Criador deixa o seu livro onde eles nascem
                cx, cy = LARGURA // 2, ALTURA // 2
                self.livros[(cx + 2, cy)] = [livro]
                continue
            while True:
                x, y = self._ponto(3)
                if self.tipo[y, x] == VAZIO and (x, y) not in self.livros:
                    self.livros[(x, y)] = [livro]
                    break

    def largar_livro(self, x, y, livro):
        self.livros.setdefault((x, y), []).append(livro)

    def pegar_livros(self, x, y):
        return self.livros.pop((x, y), [])

    # ---------- tempo ----------
    @property
    def estacao(self):
        """Fase do ano (0..1)."""
        return (((self.dia - 1) % ANO_DIAS) + self.hora / DURACAO_DIA) / ANO_DIAS

    @property
    def inverno(self):
        return (self.dia - 1) % ANO_DIAS >= ANO_DIAS - INVERNO_DIAS

    @property
    def dia(self):
        return self.tick // DURACAO_DIA + 1

    @property
    def hora(self):
        return self.tick % DURACAO_DIA

    @property
    def noite(self):
        return self.hora >= INICIO_NOITE

    def avancar(self):
        self.tick += 1
        if self.tick % 10 == 0:
            falta = self.qtd < MAX_QTD[self.tipo]
            cresce = falta & (self.rng.random(self.tipo.shape) < REGEN[self.tipo] * 10)
            if self.inverno:
                cresce &= self.tipo != ARBUSTO          # no inverno os arbustos não dão fruto
            self.qtd[cresce] += 1

    # ---------- consultas ----------
    def dentro(self, x, y):
        return 0 <= x < LARGURA and 0 <= y < ALTURA

    def passavel(self, x, y):
        return self.dentro(x, y) and self.tipo[y, x] != AGUA

    def posicao_inicial(self, rng):
        cx, cy = LARGURA // 2, ALTURA // 2
        while True:
            x, y = cx + int(rng.integers(-4, 5)), cy + int(rng.integers(-3, 4))
            if self.passavel(x, y):
                return x, y

    def pode_construir(self, x, y):
        if self.tipo[y, x] != VAZIO:
            return False
        return (self.casa_em[max(0, y - 1):y + 2, max(0, x - 1):x + 2] < 0).all()

    def nova_casa(self, x, y, dono):
        c = Casa(x, y, dono)
        self.casa_em[y, x] = len(self.casas)
        self.casas.append(c)
        return c
