# VIDA: 4 seres autônomos

Jogo de PC (em fase de cérebro, **sem gráficos ainda**). O mapa é **preto** e nele vivem
**4 mini IAs**: 2 homens (**Caio**, **Davi**) e 2 mulheres (**Lia**, **Maya**).

Cada ser tem o próprio cérebro (uma rede neural), a própria personalidade e a própria memória.
**Nenhum comportamento é programado.** Não existe nenhuma regra do tipo "se tiver fome, coma"
ou "se gostar de alguém, case". O código define só a **física do mundo** (o que é possível fazer
e o que cada coisa causa). **Quando, com quem e por que** fazer cada coisa é decisão de cada ser.

## Como rodar

Requisitos: Python 3.10+ e numpy (`pip install numpy`).

```bash
# 1) Treinar os cérebros por evolução (sem tela; usa todos os núcleos da CPU; ~20 min)
python main.py treinar --geracoes 150 --populacao 48
python main.py treinar --geracoes 100 --continuar     # continua evoluindo de onde parou

# 2) Visual de depuração (janela): pip install pygame
python main.py visual                                # tabuleiro + pontinhos + painel técnico/bugs

# 3) Soltar os 4 no mundo (terminal)
python main.py viver --dias 10 --ver                  # mapa preto ao vivo no terminal
python main.py viver --dias 10 --ver --sem-terreno    # mapa 100% preto: só os seres e as casas
python main.py viver --dias 30                        # sem tela, relatório por dia
python main.py viver --dias 10 --continuar            # continua o MESMO mundo (eles lembram de tudo)

# 4) Auditoria do livre-arbítrio (mede se as decisões vêm mesmo da mente e da personalidade)
python main.py auditar                                # relatório em dados/auditoria.txt
```

Ao sair (fim dos dias ou Ctrl+C), o mundo é salvo em `dados/mundo.pkl`, a história
completa (casamentos, brigas, descobertas...) em `dados/cronica.txt` e o **mundo interior**
de cada um (o que sentiu, perguntou, concluiu e leu) em `dados/diarios.txt`.

## Como eles "pensam"

```
percepção (49 sinais) ──► rede neural recorrente (24 neurônios com memória) ──► decisão
  fome, sede, energia,        │                                          ├─ qual ação (20 opções)
  social, conforto, saúde,    │  pesos vêm do GENOMA (evolução)          ├─ com quem (escolha de pessoa)
  o que carrega, recursos     │  e mudam durante a VIDA (aprendizado)    ├─ que item dar/pedir
  que lembra ter visto,       │                                          └─ que receita fabricar
  casa, cônjuge, a pessoa     ▼
  de interesse, hora do dia   rede de AVALIAÇÃO (outra rede): decide se aceita conversa, troca ou casamento
```

- **Livre-arbítrio:** a decisão é sorteada a partir das "vontades" da rede, não é determinística.
  O traço `disciplina` controla o quanto cada um é previsível ou impulsivo.
- **Evolução (`treinar`):** uma população de genomas vive milhares de vidas em mundos paralelos.
  A única medida de sucesso é **o quanto cada um foi feliz** (bem-estar médio). Os mais felizes
  passam os genes adiante, com cruzamento e mutação.
- **Aprendizado durante a vida (`viver`):** cada ser continua aprendendo sozinho (ator-crítico):
  o que melhorou o bem-estar dele fica mais provável e o que piorou fica menos provável. Com
  `--continuar`, o cérebro aprendido é mantido.
- **Personalidade (de nascimento):** curiosidade, sociabilidade, ganância, empatia e disciplina,
  sorteadas para cada ser (cada mundo novo = 4 temperamentos diferentes). O cérebro recebe a própria
  personalidade como percepção, então a evolução cria cérebros que sabem viver com qualquer temperamento.
  Isso muda o que cada um **valoriza** (o empático fica feliz quando quem ele gosta está bem;
  o ganancioso valoriza riqueza; o curioso se empolga com descobertas e lugares novos).
- **Percepção limitada:** cada um só enxerga num raio de 5 casas e lembra do que já viu.

## O que eles podem fazer (física do mundo)

| Área | Ações |
|---|---|
| Sobreviver | explorar, buscar água, madeira, pedra, comida, ouro, comer, dormir, descansar |
| Criar | **experimentar** (combinar 2 itens às cegas), **fabricar** (o que já sabem) |
| Construir | construir casa (madeira = 1 ponto, pedra = 2, tábua = 3; a casa precisa de 12), **guardar** e **retirar** coisas da casa |
| Economia | presentear, **propor troca** (ouro funciona como dinheiro: dar ouro é "comprar") |
| Relações | conversar, **pedir em casamento**, **divorciar**, ensinar receitas, **roubar** |
| Mente | **refletir**, **ler**, buscar livro, **escrever** livro, **desabafar**, emprestar livro, **chorar** |

**Estações:** o ano tem 8 dias e os 3 últimos são **inverno**: os arbustos param de dar comida e faz
frio fora de casa (sem casa nem roupa, a saúde cai). Ninguém avisa: o cérebro sente a época do ano
e pode aprender a se preparar (casa, roupa, comida guardada) ou não.

**Desgaste e progresso:** ferramentas quebram com o uso e roupas gastam. Cesta aumenta o quanto se
carrega. Casa pronta serve de **depósito** (em casa dá para comer do estoque). Quem pratica uma coleta
fica melhor nela e às vezes colhe mais.

**Receitas escondidas:** eles **não sabem** que existem. Têm que descobrir experimentando
(ex.: madeira + madeira = tábua, madeira + pedra = machado, ouro + ouro = joia, comida + madeira = refeição)
e podem **ensinar** uns aos outros.

**Consequências reais:** quem é roubado (ou **vê** um roubo) perde confiança no ladrão. Quem não
gosta de alguém pode recusar conversa, troca ou casamento. O divórcio dói nos dois. Ficar sem
comida ou água acaba com a saúde (no `viver` eles desmaiam e perdem metade das coisas; no treino morrem).

## A mente: tristeza, pensamento e questionamento

Nada disso é roteirizado. Não existe regra do tipo "se divorciou, fica triste" nem "à noite, pensa na morte".

**Tristeza e alegria nascem da comparação com o costume** (adaptação hedônica, como nas pessoas).
Cada ser compara como está se sentindo agora com como costuma se sentir. Quando a vida fica
**pior do que aquilo a que ele se acostumou**, vem a tristeza; quando fica melhor, a alegria; com o
tempo ele se acostuma e ela passa. "Pior" é medido pelos valores de cada um: o sociável sofre mais
com a solidão, o ganancioso com perder coisas, o empático com a dor de quem ama. Por isso cada um
fica triste com coisas diferentes, e cada um tenta entender a causa a partir do que viveu
("a separação de Maya", "ver Lia desmaiar", "Davi recusar meu pedido").
A tristeza pesa no corpo (cansa) e na felicidade, mas o que fazer com ela é escolha de cada um:
chorar, desabafar com alguém, ler, refletir, se isolar ou nada. Os outros **veem** quando alguém está triste.

**Crenças próprias.** Ao **refletir**, o ser revisa a própria memória de vida, reaprende com ela
e tira conclusões ("conversar me faz bem", "Caio não me faz bem"). As conclusões podem estar erradas,
como acontece com pessoas, e ele pode mudar de ideia depois.

**Perguntas existenciais** surgem de contradições que a mente mede:

| Pergunta | Surge quando... |
|---|---|
| "Por que eu estou tão triste? Será que é por causa da separação?" | a tristeza passa de um limite (e ele tenta achar a causa no que viveu) |
| "Pra que serve tudo isso? Comer, beber, dormir... e tudo de novo amanhã?" | o corpo está bem mas ele continua triste, ou a vida virou rotina sem alegria |
| "Eu sabia que isso não me faz bem e fiz mesmo assim. Eu escolho o que faço... ou alguma coisa escolhe por mim?" | ele faz algo que ele mesmo concluiu que faz mal (o livre-arbítrio dele é real e imprevisível até para ele) |
| "Por que eu continuo a fazer isso se não me faz bem?" | ele percebe um hábito ruim |
| "O que acontece quando a gente apaga?" | ele desmaia ou vê alguém desmaiar/morrer |
| "Quem escreveu esses livros? Existiu alguém antes de nós?" | ele lê um livro dos Antigos (ninguém sabe a resposta) |
| "Por que eu sou tão diferente dos outros?" | a personalidade dele não combina com a de ninguém |
| "Será que ela/ele sente o mesmo que eu?" | sente atração por alguém que conhece |

As respostas podem vir de **livros**, de **outra pessoa** (desabafando) ou da **própria experiência**.
Nesse último caso cada um chega à própria conclusão; por exemplo, o sentido da vida de um pode ser
"estar perto da Maya" e o de outro "construir". Dúvidas também **podem contagiar**: quem escuta um
desabafo existencial pode começar a se perguntar a mesma coisa.

**Ninguém é obrigado a concordar.** Cada ideia tem uma **força** (o quanto ele acredita, de 0 a 100%).
Quando um livro, uma pessoa ou uma experiência apresenta uma ideia, conclusão ou dúvida, quem decide
o quanto aquilo convence é o **juízo** dele: uma parte do cérebro, moldada pela evolução, que enxerga
a personalidade, o humor, as perguntas abertas, a relação com quem está falando, o quanto ele já
acredita e qual é a ideia. Por isso às vezes ele aceita, às vezes aceita **em parte** ("faz algum
sentido... mas não estou convencido"), às vezes rejeita, e às vezes fica até **mais contra**.
Ideias que não são relidas, conversadas nem praticadas perdem força devagar. O efeito de cada ideia
é proporcional ao quanto ele acredita nela. E o que ele pensa (fé, o que concluiu sobre cada pessoa,
angústias abertas, bênçãos que sentiu) entra no cérebro e pesa nas decisões.

**Livros.** No começo há 11 livros deixados pelos "Antigos" espalhados pelo mapa (aparecem como `B`).
Ninguém sabe o que tem dentro antes de ler, e ninguém é obrigado a ler. Ler leva tempo e traz:

- **técnicas:** receitas, como tábua, machado, roupa e papel;
- **mapas:** onde tem ouro;
- **ideias**, que mudam a mente de quem as aprende:

| Livro | Ideia | O que muda |
|---|---|---|
| Tudo passa | impermanência | a tristeza passa mais rápido |
| As mãos que constroem | trabalho | trabalhar dá sentido |
| Cartas a um amigo | amizade | desabafar e conversar consolam mais |
| Sobre o fim das coisas | finitude | as alegrias ficam mais intensas |
| Dois caminhos, uma casa | amor | o casamento pesa mais na felicidade |
| Pergunte sempre | questionar | reflete melhor, chega a conclusões próprias |
| Sobre a escolha | liberdade | fica menos impulsivo |

Com **papel** (fibra + tábua, que eles têm de descobrir) eles podem **escrever os próprios livros**,
com o que sabem, as ideias que aprenderam e as conclusões a que chegaram. Esses livros podem ser
emprestados e lidos pelos outros. No treino, quando alguém morre, os livros dele ficam no chão para quem vier depois.

## Amor, família e reprodução

Ninguém é programado para amar alguém. O amor **nasce da história vivida**:
- cada momento bom com alguém (consolar na tristeza, dar comida no inverno, um presente, ficar junto,
  ter um filho) aumenta a **atração** e a afinidade por aquela pessoa;
- **amor que não é cuidado esfria**: sem novos momentos a atração vai caindo (mais rápido no casamento);
- **saudade**: ficar longe de quem se ama (cônjuge, família, quem desperta atração) dói, e mais ainda se a pessoa se foi;
- **ciúme**: ver quem você ama com outra pessoa (conversa, presente, pedido de casamento, intimidade) corrói
  por dentro e diminui o quanto se gosta do "rival". O que fazer com o ciúme (brigar, se afastar, desabafar,
  pedir em casamento, nada) é escolha do cérebro de quem sente.

**Intimidade e filhos.** Ficar junto é uma ação: um propõe e o **juízo do outro** decide (pode recusar).
Entre homem e mulher adultos que não são parentes, pode haver gravidez (3 dias). O filho nasce com os
**genes misturados dos pais** (com mutação) e uma personalidade herdada com variação, ou seja,
**evolução acontecendo dentro do mundo**. Filhos são crianças por 6 dias (carregam pouco, não constroem nem
casam) e depois são adultos livres. A fertilidade cai conforme o mundo enche (máximo 12).

**Casa como abrigo.** A obra já protege em parte (meia parede já corta o vento); casa pronta protege
totalmente do frio, melhora o sono e vira depósito.

## Memória e Verdade (vidas passadas, sonhos, lembranças contadas)

Cada lembrança guarda o que aconteceu, com quem, o peso emocional, o contexto e **de onde ele acha que
ela veio**, com uma certeza que apaga com o tempo. A verdade fica registrada só para você.

- **Vidas passadas implantadas:** o **Caio** nasce lembrando de ter visto a mãe morrer de frio num inverno
  e o irmão sumir na neve. **Davi, Lia e Maya** lembram de infâncias boas. Eles acham que viveram isso.
- **Lembranças voltam sozinhas** quando o contexto combina (o inverno traz o inverno da perda) e trazem a
  emoção junto: real ou falsa, dói igual.
- **Sonhos** misturam lembranças ("Sonhei que Davi sumiu na neve..."). **Lembranças contadas** num desabafo
  entram na memória de quem ouviu. Com o tempo a origem apaga e **sonhos e histórias dos outros viram
  "lembranças minhas"** (a crônica avisa: "[só o Criador sabe]").
- Quando algo não bate ("lembro que fulano morreu... mas ele está aqui"), surge a pergunta
  **"Será que isso aconteceu mesmo?"**.
- **Medo** nasce de avaliar a situação: o inverno chegando x estar desprotegido x **lembrar de perdas no
  frio**. Por isso o Caio tende a temer o inverno mais que os outros, sem nenhuma regra dizendo isso.
- **Livros de sentimentos:** "O que fica" (luto), "O peso da ausência" (saudade), "Antes do inverno" (medo),
  "Ciúme não é amor" (ciúme), "O espelho quebrado" (memória). Dão nome ao que se sente e um jeito de
  atravessar; cada um aceita, aceita em parte ou rejeita.
- O cérebro agora tem **64 neurônios** (eram 24); os cérebros treinados foram transplantados para o maior.

O plano completo do projeto (arquitetura Rust + PyTorch, sentimentos em três níveis, experimento de
memória) está em [`docs/DESIGN.md`](docs/DESIGN.md).

## A internet do Caio

Só o **Caio** tem internet: a **Wikipédia em português, ao vivo**. Ele tem uma ação nova, **pesquisar**.

- **Pesquisar, quando e quantas vezes é escolha do cérebro dele.** Ninguém manda ele pesquisar.
- **O que ele procura** vem do que está na cabeça dele naquele momento: a fome, o frio, a tristeza,
  a saudade, o medo, a pergunta que não sai da cabeça, a lembrança que voltou, e as **palavras que ele
  achou em páginas anteriores**. O vocabulário dele cresce sozinho: quanto mais curioso, mais ele segue
  as palavras novas.
- **Ele não entende português de verdade.** Do texto, ele aproveita três coisas:
  1. palavras ligadas às ideias do mundo dele (morte, perda, amor, medo...), que o fazem pensar naquela
     ideia; o juízo dele decide se acredita;
  2. a **primeira frase** da página, que pode virar a resposta para a pergunta que o levou a pesquisar;
  3. palavras novas para as próximas buscas.
  O resto da página (física, história...) ele não consegue usar, porque não tem ligação com a vida dele.
- **Ele conta para os outros** nas conversas (o curioso fala mais disso). Quem ouve decide se acredita
  (juízo dele). Quem acreditou guarda como lembrança "o Caio me contou..." e também pode contar adiante.
  Com o tempo a origem apaga, e **alguém pode passar a lembrar que ele mesmo leu na internet**. Isso é
  Memória e Verdade acontecendo sozinho.
- No visual, a linha verde do painel mostra quantas páginas ele leu, o que está procurando agora e as
  palavras que achou. Os eventos `[internet]` mostram cada busca e cada vez que ele conta algo.
- As páginas lidas ficam em `dados/internet_cache.json`. **No treino não há rede**: o Caio só alcança as
  páginas desse arquivo, e a evolução descobre se pesquisar ajuda a viver.
- Para jogar sem internet: `python main.py visual --sem-internet`.

## O Criador (você)

Perto de onde os seres nascem existe o livro **"Palavras do Criador"**: *"Vocês não estão sós.
Eu, o Criador, fiz este mundo e cada um de vocês. Vivam, cresçam e evoluam, e eu os recompensarei."*

- **Crer é escolha de cada um**, feita pelo juízo dele (não por uma fórmula). A fé tem força: dá para crer
  muito, pouco, duvidar, ou perder a fé com o tempo. Quem crê fala disso nas conversas e nos desabafos,
  e quem ouve pode crer, crer em parte ou rejeitar.
- A fé responde às perguntas "Quem fez tudo isso?", "Pra que serve tudo isso?" e "O que acontece quando a gente apaga?".
- **Orar** dá esperança e sentido a quem crê.
- **A promessa é real:** no visual, selecione um ser e aperte **B** para **abençoá-lo** (corpo restaurado,
  tristeza aliviada, alegria). Quem crê sente a oração atendida; quem duvidava **pode** passar a crer (decide ele).
- **Orar** mantém a fé viva; sem prática, a fé enfraquece devagar.
- O nome do Criador fica em `vida/config.py` (`NOME_CRIADOR`).

## Arquivos

```
main.py             linha de comando (treinar / viver)
vida/config.py      constantes e leis do mundo
vida/mundo.py       mapa, recursos que se regeneram, casas
vida/cerebro.py     genoma + rede neural + aprendizado
vida/ser.py         o ser: percepção, corpo, ações, relações
vida/mente.py       emoções, crenças, perguntas, conclusões
vida/livros.py      livros e ideias
vida/internet.py    a internet do Caio (Wikipédia ao vivo + a "tradução" para o mundo deles)
vida/simulacao.py   junta tudo e roda o tempo
vida/evolucao.py    algoritmo genético (treino evolutivo)
vida/auditoria.py   auditoria do livre-arbítrio (testes causais + inventário do que é lei fixa)
vida/tela.py        mapa preto no terminal (provisório até a parte gráfica)
dados/cerebros.npz  cérebros já treinados
```

## Próximos passos (quando chegar a hora)

- Parte gráfica (o motor gráfico só precisa ler `sim.seres`, `sim.mundo` e `sim.eventos`).
- Filhos (cruzamento dos genomas do casal = evolução dentro do próprio jogo).
- Vender e comprar casas, profissões, linguagem própria entre eles.
