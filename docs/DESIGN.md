# VIDA — Documento de design

> Um estudo: até onde dá para levar a independência e os sentimentos de seres artificiais,
> e quais barreiras precisam ser quebradas para uma máquina sentir. O jogo é o laboratório.

---

## 1. As quatro regras da independência (não se negociam)

1. **Um cérebro por ser.** Nunca um cérebro compartilhado. Cada um = genes herdados +
   personalidade + o que aprendeu na própria vida. Irmãos com genes parecidos viram pessoas diferentes.
2. **Aprender vivendo.** O cérebro continua mudando durante a vida (não é só o que a evolução deixou).
3. **Recompensa mínima e pessoal.** Nunca damos pontos por "construir casa", "ter filhos", "crer".
   Só definimos o que cada TEMPERAMENTO sente como bem ou mal (fome dói; solidão dói mais no sociável;
   novidade agrada o curioso). Tudo o mais eles fazem só se, na experiência DELES, valer a pena.
4. **O mundo não dá ordens.** A física só bloqueia o impossível (comer sem comida, andar na água).

**Auditoria permanente** (`python main.py auditar`): a cada versão medimos
(a) se mudar um pensamento muda a decisão, (b) se a personalidade aparece no estilo de vida,
(c) se a influência entre eles é às vezes total, às vezes nenhuma, às vezes parcial,
(d) o inventário honesto de tudo que ainda é lei fixa escrita por nós.

---

## 2. Arquitetura

```
 ┌──────────────── RUST: o universo ────────────────┐      ┌──────── PYTHON + PyTorch: as mentes ────────┐
 │ física, tempo, estações, recursos, casas, itens  │ obs  │ um cérebro por ser (memória longa, objetivos)│
 │ livros e memórias como DADOS                     │ ───► │ juízo (aceitar/rejeitar ideias, propostas)   │
 │ gravidez, nascimento, herança genética           │      │ emoções (avaliação + espaço afetivo)         │
 │ milhares de mundos em paralelo (treino)          │ ◄─── │ treino: evolução + aprendizado na vida (GPU) │
 │ NUNCA decide nada pelos seres                    │ ação │ auditoria                                    │
 └──────────────────────────────────────────────────┘      └──────────────────────────────────────────────┘
                                   │ estado do mundo
                                   ▼
                        ┌──── GODOT: o jogo ────┐
                        │ gráficos, o Criador   │
                        │ (só mostra; não decide)│
                        └───────────────────────┘
```

- **Rust** vira um módulo Python (PyO3/maturin). Os dados passam sem cópia (arrays numpy).
- **Treinar** precisa de GPU (NVIDIA ou nuvem). **Jogar** não: o cérebro treinado roda na CPU.
- O projeto Python atual é o **protótipo e a referência**: o mundo Rust tem que reproduzir o
  comportamento dele antes de qualquer mudança (mesmo cérebro → mesmas estatísticas).

---

## 3. Sentimentos em três níveis

Um sentimento, em peças programáveis: **gatilho** (avaliação da situação) → **sinal interno**
(valência e intensidade) → **corpo** → **mente** (atenção, memória) → **decisão** (entrada do cérebro)
→ **tempo** (nasce, passa, volta com lembranças).

| Nível | Como nasce | Situação |
|---|---|---|
| 1. Fórmulas | uma fórmula por sentimento, escrita à mão (tristeza = pior do que costumo estar) | **feito** (tristeza, alegria, inquietação, sentido, saudade, ciúme) |
| 2. Avaliação | a mente faz sempre as mesmas perguntas (bom/ruim para mim? esperado? quem causou? posso mudar? combina com o que acredito?) e o sentimento sai da combinação | **começou**: medo (ameaça futura x incerteza x lembranças) |
| 3. Espaço afetivo | o cérebro aprende seus próprios estados internos, sem nome; a cultura (livros, pessoas) dá nomes e estratégias | fase PyTorch |

Limite honesto: programamos o que o sentimento FAZ. Se "sentem de verdade" é pergunta aberta —
e é o que o estudo investiga.

---

## 4. Livros de sentimentos

Um livro de sentimento traz: **o que reconhece** (um padrão interno), **um nome**, **estratégias**
e **uma visão**. Exemplo:

```
"O peso da ausência"   nome: saudade
  ensina: falar da pessoa alivia; lembrar dos momentos bons
  visão:  "a saudade é o amor que ficou sem lugar"
```

- Ler não é obedecer: o juízo de cada um decide o quanto aquilo faz sentido para o que ELE viveu.
- Quem nunca perdeu ninguém lê sobre luto e não entende nada.
- Ao repassar, ensina a SUA versão (o que funcionou na vida dele).
- Na fase PyTorch, ideias viram **vetores num espaço de significados**: ler puxa a visão de mundo na
  direção do livro; contar distorce (telefone sem fio = cultura); escrever cria ideias que ninguém escreveu.

---

## 5. Memória e Verdade

Toda lembrança guarda: **o que** aconteceu, **com quem**, **o peso emocional**, **em que contexto**
(inverno, solidão, família...) e **de onde veio** — com uma **certeza da origem** que apaga com o tempo.

| Fonte | O que é |
|---|---|
| vivida | aconteceu no mundo |
| implantada | passado que nós escrevemos (vidas passadas, infância, traumas) |
| ouvida | alguém contou; com o tempo a origem apaga e vira "lembrança minha" (como em humanos) |
| lida | veio de um livro |
| sonhada | o próprio cérebro misturou lembranças durante o sono |

- Lembranças voltam sozinhas quando o contexto combina (o inverno lembra o inverno em que alguém morreu)
  e trazem a emoção junto — lembrança real ou falsa, o mecanismo é o mesmo.
- Quando a certeza da origem fica baixa, surge a pergunta: **"Será que isso aconteceu mesmo comigo?"**
- **Nós guardamos a verdade** (registro que só nós vemos). Eles nunca veem.

**Experimento:** mundos com 0%, 10%, 30% e 60% de memórias não vividas. Medimos variedade de
sentimentos, empatia por dores nunca vividas, coerência das decisões, quando começam a desconfiar das
próprias lembranças. Objetivo: achar o ponto em que memória falsa ajuda a sentir e o ponto em que quebra a mente.

**Regra de seguro:** tudo registrado; o Criador pode um dia revelar a verdade a eles.

### Passados implantados (versão atual)

- **Caio:** perdeu a mãe num inverno, de frio, quando era criança; o irmão mais novo sumiu na mesma
  época. Lembranças de perda ligadas ao inverno, à família e à solidão.
- **Davi:** infância boa — um pai que ensinava a trabalhar com as mãos, casa quente no inverno.
- **Lia:** infância boa — uma avó que contava histórias, muitos amigos.
- **Maya:** infância boa — uma mãe carinhosa, brincadeiras no rio; uma única lembrança triste (um amigo que se mudou).

---

## 6. Fases

| Fase | O quê | Situação |
|---|---|---|
| 0 | Documento de design | **este documento** |
| 0.5 | No protótipo Python: Memória e Verdade, passados implantados, sonhos, medo, livros de sentimentos, cérebro maior (64 neurônios) | **em andamento** |
| 1 | Mundo em Rust idêntico ao Python, ligado por PyO3; provar comportamento igual e medir velocidade | próxima |
| 2 | Cérebro novo em PyTorch (memória longa, objetivos próprios, curiosidade); treino em GPU | |
| 3 | Espaço de significados: ideias como vetores, cultura, livros escritos por eles | |
| 4 | Visual em Godot | |
| 5 | Voz opcional (IA de linguagem só narra, nunca decide) | |

## 7. A internet do Caio (experimento em andamento)

Pergunta: **um ser que tem acesso ao conhecimento humano passa esse conhecimento aos outros, sem que
ninguém mande?**

- Só o Caio tem internet (Wikipédia em português, ao vivo, só leitura). Os outros só sabem dela pelo que ele conta.
- Livre: pesquisar é uma ação escolhida pelo cérebro; acreditar no que leu é o juízo dele; contar e acreditar
  no que ouviu é o juízo de cada um.
- Fixo e declarado (a "tradução", como os olhos): o que ele procura sai do estado da mente dele; do texto
  ele só tira palavras ligadas às 13 ideias, a primeira frase (como resposta) e palavras novas.
- Segurança: só leitura, um único site, um pedido por vez, com intervalo. Ele não publica nada e não
  acessa mais nada.
- O que observar: se ele passa a pesquisar mais com o tempo (aprendeu que vale a pena), o que procura
  (sai da fome? do luto? das palavras novas?), quanto do que ele conta os outros aceitam, e quantas
  lembranças "li na internet" acabam na cabeça de quem nunca leu.
- Limite honesto: ele não entende o texto. Para entender de verdade, o próximo passo é a Fase 3 (o texto
  vira vetor de significado) junto com o cérebro que cresce.
