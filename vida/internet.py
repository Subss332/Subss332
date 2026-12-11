"""A internet do Caio.

Só o Caio tem. Ela é de verdade: a Wikipédia em português, pela rede, ao vivo.

O que é DELE (ninguém decide por ele):
- SE e QUANDO pesquisar: é uma ação como outra qualquer, escolhida pelo cérebro dele.
- Se ACREDITA no que leu: o juízo dele decide, igual a um livro (pode aceitar, duvidar ou rejeitar).
- Se CONTA para os outros, e se os outros acreditam nele: juízo de cada um.

O que é NOSSO (a "tradução", como os olhos dele, e está escrito aqui às claras):
- Ele não sabe escrever. O que ele procura vem do que está na cabeça dele naquele momento
  (a fome, o frio, a tristeza, a pergunta que não sai da cabeça, a lembrança que voltou)
  e das palavras que ele já encontrou em páginas anteriores (quanto mais curioso, mais ele segue
  as palavras novas). Isso vira palavras de busca.
- Ele não entende português de verdade. Do texto, ele tira três coisas:
  1. palavras que reconhece de ideias que existem no mundo dele (morte, perda, amor, medo...),
     que chegam a ele como uma ideia de livro;
  2. a primeira frase da página, que pode virar a RESPOSTA para a pergunta que o levou a pesquisar;
  3. palavras novas, que ele pode usar nas próximas buscas (o vocabulário dele cresce sozinho).
  O resto da página (física, história, química...) ele não consegue usar: não tem ligação com a vida dele.

Sem rede, a ação simplesmente não funciona ("a página não abriu"). No treino não há internet.
"""
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://pt.wikipedia.org/w/api.php"
UA = "VIDA-simulacao/1.0 (simulacao educacional; python-urllib)"
INTERVALO = 3.0          # segundos entre pedidos (educação com a Wikipédia)

# palavras que ligam o texto às ideias que existem no mundo deles (a "tradução")
CHAVES_IDEIA = {
    "impermanencia": ["passageir", "temporári", "impermanên", "transitóri", "efêmer"],
    "trabalho": ["trabalh", "constru", "esforço", "ofício", "artesan"],
    "amizade": ["amizade", "amigo", "companheir", "apoio social", "solidariedade"],
    "finitude": ["morte", "mortal", "finitude", "fim da vida", "envelhec"],
    "amor": ["amor", "amar ", "afeto", "carinho", "paixão"],
    "questionar": ["pergunt", "filosof", "dúvida", "questiona", "investiga"],
    "liberdade": ["liberdade", "livre-arbítrio", "autonomia"],
    "fe": ["deus", "criador", "divin", "religi", "fé ", "sagrad"],
    "luto": ["luto", "perda", "falecimento", "faleceu", "morreu"],
    "saudade": ["saudade", "ausência", "nostalgia"],
    "medo": ["medo", "temor", "ansiedade", "perigo", "pânico"],
    "ciume": ["ciúme", "possess", "inveja", "rival"],
    "memoria": ["memória", "lembran", "recorda", "esquec", "falsa memória"],
}

# do que está na cabeça dele -> palavras de busca
PALAVRA_NECESSIDADE = {"fome": "fome", "sede": "água potável", "energia": "sono",
                       "social": "solidão", "conforto": "frio"}
PALAVRA_PERGUNTA = {"sentido": "sentido da vida", "finitude": "morte", "origem": "origem da vida",
                    "livre": "livre-arbítrio", "eu": "identidade pessoal", "verdade": "falsa memória",
                    "triste": "tristeza", "amor": "amor", "habito": "hábito"}
PALAVRA_CONTEXTO = {"inverno": "inverno", "morte": "morte", "familia": "família", "frio": "frio",
                    "solidao": "solidão", "noite": "noite", "casa": "casa", "trabalho": "trabalho",
                    "amigos": "amizade", "amor": "amor"}

PARADAS = set("""
para como pelo pela pelos pelas mais menos entre sobre desde quando onde também ainda muito muita muitos
muitas outro outra outros outras esse essa esses essas este esta estes estas isso isto aquele aquela
seus suas sendo foram será podem pode após antes depois cada todo toda todos todas qual quais seja
assim porém embora apenas sendo havia tinha ser estar está estão nome palavra forma parte ainda
termo também então durante sempre algum alguma alguns algumas mesmo mesma tanto tanta grande grandes
""".split())


class Internet:
    """Pedidos em segundo plano (o mundo não para enquanto a página carrega) + cache em disco."""

    def __init__(self, cache=None, online=True):
        self.caminho = cache
        self.online = online
        self.cache = {}
        if cache and os.path.exists(cache):
            try:
                with open(cache, encoding="utf-8") as f:
                    self.cache = json.load(f)
            except Exception:
                self.cache = {}
        self._iniciar()

    def _iniciar(self):
        self._trava = threading.Lock()
        self._prontos = {}
        self._indo = set()
        self._ultimo = 0.0

    def __getstate__(self):                      # o mundo salvo não guarda threads
        return {"caminho": self.caminho, "online": self.online, "cache": self.cache}

    def __setstate__(self, st):
        self.__dict__.update(st)
        self._iniciar()

    # ---------------- rede ----------------
    def pedir(self, termo):
        """Pede uma página. Devolve o resultado se já tiver; senão começa a buscar e devolve None."""
        if termo in self.cache:
            r = self.cache[termo]
            return {"erro": "só achou uma lista de páginas"} if lista(r.get("texto", "")) else r
        with self._trava:
            if termo in self._prontos:
                return self._prontos.pop(termo)
            if termo in self._indo or not self.online:
                return None if self.online else {"erro": "sem internet"}
            self._indo.add(termo)
        threading.Thread(target=self._buscar, args=(termo,), daemon=True).start()
        return None

    def _buscar(self, termo):
        espera = self._ultimo + INTERVALO - time.time()
        if espera > 0:
            time.sleep(espera)
        self._ultimo = time.time()
        q = urllib.parse.urlencode({"action": "query", "generator": "search", "gsrsearch": termo,
                                    "gsrlimit": 3, "prop": "extracts", "exintro": 1, "explaintext": 1,
                                    "format": "json", "formatversion": 2})
        try:
            for tentativa in range(3):           # a Wikipédia pede calma às vezes (erro 429)
                try:
                    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=15) as r:
                        dados = json.loads(r.read().decode("utf-8"))
                    break
                except urllib.error.HTTPError as e:
                    if e.code != 429 or tentativa == 2:
                        raise
                    time.sleep(5 * (tentativa + 1))
            paginas = sorted(dados.get("query", {}).get("pages", []), key=lambda p: p.get("index", 99))
            paginas = [p for p in paginas if p.get("extract") and not lista(p["extract"])]
            if paginas:
                res = {"titulo": paginas[0]["title"], "texto": paginas[0]["extract"][:3000]}
                self.cache[termo] = res
                self._gravar()
            else:
                res = {"erro": "não achei nada"}
        except Exception as e:
            res = {"erro": f"a página não abriu ({type(e).__name__})"}
        with self._trava:
            self._indo.discard(termo)
            self._prontos[termo] = res

    def _gravar(self):
        if not self.caminho:
            return
        try:
            os.makedirs(os.path.dirname(self.caminho) or ".", exist_ok=True)
            with open(self.caminho, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=0)
        except Exception:
            pass


# ---------------- a "tradução" (ver o texto no topo do arquivo) ----------------
def candidatos(ser):
    """O que está na cabeça dele agora, com o peso de cada coisa. -> [(palavra, peso, pergunta ligada)]"""
    from .config import NECESSIDADES
    mt = ser.mente
    c = []
    for i, n in enumerate(NECESSIDADES):
        if ser.nec[i] < 0.5:
            c.append((PALAVRA_NECESSIDADE[n], 1 - ser.nec[i], None))
    for nome, v in (("tristeza", mt.tristeza), ("saudade", mt.saudade), ("medo", mt.medo), ("ciúme", mt.ciume)):
        if v > 0.1:
            c.append((nome, v, None))
    if ser.sim.mundo.inverno:
        c.append(("inverno", 0.4, None))
    for chave in mt.perguntas:
        if chave in PALAVRA_PERGUNTA:
            c.append((PALAVRA_PERGUNTA[chave], 0.8, chave))
    ativa = getattr(mt.memoria, "ativa", None)
    if ativa is not None and mt.memoria.ativa_int > 0.05:
        for tag in ativa.contexto:
            if tag in PALAVRA_CONTEXTO:
                c.append((PALAVRA_CONTEXTO[tag], mt.memoria.ativa_int, None))
    cur = ser.tracos["curiosidade"]
    for palavra, peso in ser.vocab.items():      # palavras que ele achou em páginas anteriores
        c.append((palavra, 0.5 * cur * peso, None))
    if not c:
        c.append(("vida", 0.2, None))
    return c


def escolher_termo(ser):
    c = candidatos(ser)
    pesos = [max(1e-3, p) for _, p, _ in c]
    k = ser.rng.choice(len(c), p=[p / sum(pesos) for p in pesos])
    return c[k][0], c[k][2]


def lista(texto):
    """Página de desambiguação ("X pode referir-se a:"): não tem conteúdo."""
    t = texto.strip()
    return not t or "pode referir-se" in t[:200] or "pode significar" in t[:200] or t.split("\n")[0].endswith(":")


def primeira_frase(texto):
    t = texto.strip().split("\n")[0]
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    f = m.group(1) if m else t
    return f[:220] + ("..." if len(f) > 220 else "")


def ideias_no_texto(texto):
    """Quantas vezes cada ideia do mundo deles aparece no texto."""
    t = " " + texto.lower() + " "
    achou = {}
    for ideia, chaves in CHAVES_IDEIA.items():
        n = sum(t.count(k) for k in chaves)
        if n:
            achou[ideia] = n
    return achou


def palavras_novas(texto, conhecidas, n=4):
    cont = {}
    for w in re.findall(r"[a-záàâãéêíóôõúç]{6,}", texto.lower()):
        if w not in PARADAS and w not in conhecidas:
            cont[w] = cont.get(w, 0) + 1
    return [w for w, _ in sorted(cont.items(), key=lambda kv: -kv[1])[:n]]
