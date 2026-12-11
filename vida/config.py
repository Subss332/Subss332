"""Constantes do mundo. Aqui ficam só as LEIS DA FÍSICA do mundo,
nunca o comportamento dos seres (esse sai do cérebro de cada um)."""
import numpy as np

# ---------------- Mapa / tempo ----------------
LARGURA = 48
ALTURA = 30
DURACAO_DIA = 240          # ticks por dia
INICIO_NOITE = 170         # a partir deste tick do dia é noite
RAIO_VISAO = 5
CAPACIDADE = 30            # itens que cada ser consegue carregar
CAPACIDADE_CESTA = 20      # com uma cesta carrega mais
ANO_DIAS = 8               # um ano tem 8 dias...
INVERNO_DIAS = 3           # ...e os 3 últimos são inverno: arbustos não dão comida e faz frio fora de casa
QUEBRA_FERRAMENTA = 0.04   # chance de a ferramenta quebrar a cada uso
GASTO_ROUPA = 1 / 720      # chance por tick de uma roupa se desgastar (~3 dias)

# ---------------- Itens ----------------
ITENS = ["comida", "madeira", "pedra", "ouro", "fibra",
         "tabua", "machado", "picareta", "cesta", "roupa", "joia", "refeicao", "papel"]
IDX = {n: i for i, n in enumerate(ITENS)}
N_ITENS = len(ITENS)

# Receitas ESCONDIDAS: os seres não sabem que existem.
# Só descobrem experimentando combinações (ou aprendendo com outro ser).
RECEITAS = {
    ("madeira", "madeira"): "tabua",
    ("madeira", "pedra"): "machado",
    ("pedra", "pedra"): "picareta",
    ("fibra", "madeira"): "cesta",
    ("fibra", "fibra"): "roupa",
    ("ouro", "ouro"): "joia",
    ("comida", "madeira"): "refeicao",
    ("fibra", "tabua"): "papel",          # papel serve para escrever livros
}
LISTA_RECEITAS = list(RECEITAS.items())      # [((a, b), produto), ...]
N_RECEITAS = len(LISTA_RECEITAS)

VALOR_ITEM = {"comida": 1, "madeira": 1, "pedra": 1, "ouro": 3, "fibra": 1, "tabua": 2,
              "machado": 4, "picareta": 4, "cesta": 3, "roupa": 3, "joia": 8, "refeicao": 2, "papel": 2}
VALOR_CASA = 20
CASA_CUSTO = 12                                   # pontos de obra para terminar
MATERIAL_CASA = [("tabua", 3), ("pedra", 2), ("madeira", 1)]

# ---------------- Necessidades (1 = satisfeito, 0 = crítico) ----------------
NECESSIDADES = ["fome", "sede", "energia", "social", "conforto"]
DECAIMENTO = np.array([0.0035, 0.005, 0.0025, 0.002, 0.0015])

# ---------------- Personalidade (temperamento de nascimento, sorteado) ----------------
TRACOS = ["curiosidade", "sociabilidade", "ganancia", "empatia", "disciplina"]

# ---------------- Ações possíveis (o QUE fazer e QUANDO é decisão do cérebro) ----------------
ACOES = [
    "explorar", "obter_agua", "obter_madeira", "obter_pedra", "obter_comida", "obter_ouro",
    "ir_casa", "comer", "dormir", "construir", "experimentar", "fabricar",
    "conversar", "presentear", "propor_troca", "propor_casamento", "divorciar",
    "ensinar", "roubar", "descansar",
    # mente
    "refletir", "ler", "buscar_livro", "escrever", "desabafar", "dar_livro", "chorar",
    "orar",
    # casa como depósito
    "guardar", "retirar",
    # vida a dois
    "intimidade",
    # só quem tem internet (o Caio)
    "pesquisar",
]
NOME_CRIADOR = "o Criador"          # troque pelo nome que quiser
A = {n: i for i, n in enumerate(ACOES)}
N_ACOES = len(ACOES)
ACOES_SOCIAIS = {"conversar", "presentear", "propor_troca", "propor_casamento", "ensinar", "roubar",
                 "desabafar", "dar_livro", "intimidade"}

FALAS = {
    "explorar": "vou explorar lugares que não conheço",
    "obter_agua": "vou buscar água",
    "obter_madeira": "vou pegar madeira",
    "obter_pedra": "vou pegar pedra",
    "obter_comida": "vou colher comida",
    "obter_ouro": "vou procurar ouro",
    "ir_casa": "vou para casa",
    "comer": "vou comer",
    "dormir": "vou dormir",
    "construir": "vou trabalhar na minha casa",
    "experimentar": "vou tentar combinar coisas pra ver o que dá",
    "fabricar": "vou fabricar algo que eu sei fazer",
    "conversar": "quero conversar",
    "presentear": "quero dar um presente",
    "propor_troca": "quero propor uma troca",
    "propor_casamento": "quero pedir em casamento",
    "divorciar": "quero o divórcio",
    "ensinar": "quero ensinar o que sei",
    "roubar": "vou pegar algo escondido",
    "descansar": "vou ficar parado um pouco",
    "refletir": "vou pensar um pouco na vida",
    "ler": "vou ler",
    "buscar_livro": "vou atrás daquele livro",
    "escrever": "vou escrever o que eu sei",
    "desabafar": "preciso desabafar",
    "dar_livro": "quero emprestar um livro",
    "chorar": "estou chorando",
    "orar": "vou orar ao Criador",
    "guardar": "vou guardar coisas em casa",
    "retirar": "vou pegar coisas que guardei em casa",
    "intimidade": "quero ficar junto de alguém",
    "pesquisar": "vou procurar na internet",
}

# ---------------- Os 4 seres ----------------
NOMES = [("Caio", "M"), ("Davi", "M"), ("Lia", "F"), ("Maya", "F")]
NOMES_FILHOS = {"M": ["Theo", "Noah", "Ravi", "Enzo", "Levi", "Gael", "Iuri", "Otto", "Benício", "Joaquim"],
                "F": ["Aurora", "Iara", "Luna", "Cecília", "Jade", "Alice", "Elisa", "Nina", "Maitê", "Helena"]}
# ---------------- Reprodução (biologia; DECIDIR ter intimidade é sempre escolha dos dois) ----------------
GRAVIDEZ_TICKS = 720        # 3 dias
ADULTO_DIAS = 6             # filhos viram adultos com 6 dias de vida
CHANCE_CONCEPCAO = 0.25     # por intimidade entre homem e mulher adultos, não parentes
MAX_POP = 12                # a fertilidade cai conforme o mundo enche

# ---------------- Cérebro ----------------
N_ENTRADAS = 83                 # ... + 4 amor/família + 4 memória/medo/verdade + 2 internet
N_OCULTOS = 64                  # era 24: mais neurônios
N_SAIDAS = N_ACOES + N_ITENS * 2 + N_RECEITAS + 3 + 1   # ações | dar | querer | receita | pessoa | valor
N_IDEIAS_AVAL = 13              # = número de ideias (vida/livros.py confere)
N_ENT_AVAL = 29 + N_IDEIAS_AVAL # 0-27 propostas/emoções/personalidade | 28-35 ideias 1-8 | 36 intimidade | 37+ ideias novas
N_OC_AVAL = 8
