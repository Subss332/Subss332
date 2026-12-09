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

# 2) Soltar os 4 no mundo
python main.py viver --dias 10 --ver                  # mapa preto ao vivo no terminal
python main.py viver --dias 10 --ver --sem-terreno    # mapa 100% preto: só os seres e as casas
python main.py viver --dias 30                        # sem tela, relatório por dia
python main.py viver --dias 10 --continuar            # continua o MESMO mundo (eles lembram de tudo)
```

Ao sair (fim dos dias ou Ctrl+C), o mundo é salvo em `dados/mundo.pkl` e a história
completa (casamentos, brigas, descobertas...) em `dados/cronica.txt`.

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
| Construir | construir casa (madeira = 1 ponto, pedra = 2, tábua = 3; a casa precisa de 12) |
| Economia | presentear, **propor troca** (ouro funciona como dinheiro: dar ouro é "comprar") |
| Relações | conversar, **pedir em casamento**, **divorciar**, ensinar receitas, **roubar** |

**Receitas escondidas:** eles **não sabem** que existem. Têm que descobrir experimentando
(ex.: madeira + madeira = tábua, madeira + pedra = machado, ouro + ouro = joia, comida + madeira = refeição)
e podem **ensinar** uns aos outros.

**Consequências reais:** quem é roubado (ou **vê** um roubo) perde confiança no ladrão. Quem não
gosta de alguém pode recusar conversa, troca ou casamento. O divórcio dói nos dois. Ficar sem
comida ou água acaba com a saúde (no `viver` eles desmaiam e perdem metade das coisas; no treino morrem).

## Arquivos

```
main.py             linha de comando (treinar / viver)
vida/config.py      constantes e leis do mundo
vida/mundo.py       mapa, recursos que se regeneram, casas
vida/cerebro.py     genoma + rede neural + aprendizado
vida/ser.py         o ser: percepção, corpo, ações, relações
vida/simulacao.py   junta tudo e roda o tempo
vida/evolucao.py    algoritmo genético (treino evolutivo)
vida/tela.py        mapa preto no terminal (provisório até a parte gráfica)
dados/cerebros.npz  cérebros já treinados
```

## Próximos passos (quando chegar a hora)

- Parte gráfica (o motor gráfico só precisa ler `sim.seres`, `sim.mundo` e `sim.eventos`).
- Filhos (cruzamento dos genomas do casal = evolução dentro do próprio jogo).
- Vender e comprar casas, profissões, linguagem própria entre eles.
