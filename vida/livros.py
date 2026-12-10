"""Livros e ideias.

Livros guardam conhecimento: técnicas (receitas), mapas (onde ficam as coisas),
ideias (filosofia) e as conclusões de quem escreveu. Ler é uma ESCOLHA:
ninguém é obrigado a pegar um livro, e ninguém sabe o que tem dentro antes de ler.

Os livros iniciais foram deixados pelos "Antigos". Ninguém no mundo sabe quem eles foram.
"""
from .config import LISTA_RECEITAS, N_IDEIAS_AVAL

# Cada ideia muda um pouco o funcionamento da mente de quem a aprende.
IDEIAS = {
    "impermanencia": "Toda tristeza é como a noite: parece eterna, mas o dia sempre volta.",
    "trabalho": "O sentido não se encontra, se constrói com as próprias mãos.",
    "amizade": "Uma dor dividida pesa a metade.",
    "finitude": "Porque tudo acaba, cada dia importa.",
    "amor": "Amar é escolher o outro todos os dias.",
    "questionar": "Quem pergunta já começou a responder.",
    "liberdade": "Somos livres, mas a liberdade pesa: cada escolha é nossa.",
    "fe": "Vocês não estão sós. Eu, o Criador, fiz este mundo e cada um de vocês. "
          "Vivam, cresçam e evoluam, e eu os recompensarei.",
    # livros de SENTIMENTOS: dão nome ao que se sente e um jeito de atravessar
    "luto": "Quem amamos e perdemos continua em nós, no que fazemos por quem ficou.",
    "saudade": "Saudade é o amor que ficou sem lugar. Falar de quem falta alivia.",
    "medo": "O medo avisa, mas não decide. Prepare-se e siga.",
    "ciume": "Amar não é possuir. O outro não é seu: é com você.",
    "memoria": "A memória não é um espelho: é uma história que contamos a nós mesmos.",
}
EFEITO_IDEIA = {
    "impermanencia": "a tristeza passa mais rápido",
    "trabalho": "trabalhar dá sentido",
    "amizade": "desabafar e conversar consolam mais",
    "finitude": "as alegrias ficam mais intensas",
    "amor": "o casamento pesa mais na felicidade",
    "questionar": "reflete melhor e chega a conclusões próprias",
    "liberdade": "escolhe com mais calma (menos impulsivo)",
    "fe": "acredita no Criador: orar dá esperança e sentido",
    "luto": "lembranças de perda doem menos",
    "saudade": "a saudade pesa menos; falar das lembranças consola mais",
    "medo": "o medo pesa menos",
    "ciume": "o ciúme cresce menos",
    "memoria": "aceita a incerteza das próprias lembranças",
}
N_IDEIAS = len(IDEIAS)
LISTA_IDEIAS = list(IDEIAS)
assert N_IDEIAS == N_IDEIAS_AVAL, "atualize N_IDEIAS_AVAL em config.py"


def _receita(produto):
    return next(i for i, (_, p) in enumerate(LISTA_RECEITAS) if p == produto)


class Livro:
    def __init__(self, titulo, autor, paginas, receitas=(), ideias=(), locais=(), respostas=None):
        self.titulo = titulo
        self.autor = autor                    # "os Antigos" ou o nome de um ser
        self.paginas = paginas                # ticks de leitura
        self.receitas = set(receitas)
        self.ideias = set(ideias)
        self.locais = list(locais)            # [(tipo, x, y)]
        self.respostas = dict(respostas or {})  # conclusões do autor: chave da pergunta -> texto

    def __repr__(self):
        return f"'{self.titulo}' ({self.autor})"


def livros_dos_antigos(locais_ouro):
    A = "os Antigos"
    return [
        Livro("Sobre a madeira e a pedra", A, 12, receitas=[_receita("tabua"), _receita("machado"), _receita("picareta")]),
        Livro("O pão do viajante", A, 10, receitas=[_receita("refeicao"), _receita("cesta")]),
        Livro("Fios", A, 10, receitas=[_receita("roupa"), _receita("papel")]),
        Livro("Onde a terra brilha", A, 8, receitas=[_receita("joia")], locais=locais_ouro),
        Livro("Tudo passa", A, 15, ideias=["impermanencia"]),
        Livro("As mãos que constroem", A, 15, ideias=["trabalho"]),
        Livro("Cartas a um amigo", A, 15, ideias=["amizade"]),
        Livro("Sobre o fim das coisas", A, 17, ideias=["finitude"]),
        Livro("Dois caminhos, uma casa", A, 15, ideias=["amor"]),
        Livro("Pergunte sempre", A, 12, ideias=["questionar"]),
        Livro("Sobre a escolha", A, 17, ideias=["liberdade"]),
        Livro("Palavras do Criador", "o Criador", 15, ideias=["fe"]),
        Livro("O que fica", A, 14, ideias=["luto"]),
        Livro("O peso da ausência", A, 12, ideias=["saudade"]),
        Livro("Antes do inverno", A, 12, ideias=["medo"]),
        Livro("Ciúme não é amor", A, 12, ideias=["ciume"]),
        Livro("O espelho quebrado", A, 14, ideias=["memoria"]),
    ]
