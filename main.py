"""VIDA — 4 seres autônomos (2 homens, 2 mulheres) num mapa preto.

Uso:
  python main.py treinar [--geracoes 150] [--populacao 48] [--continuar]
  python main.py viver   [--dias 10] [--ver] [--rapido] [--continuar] [--sem-terreno]
"""
import argparse
import os
import pickle
import sys
import time

import numpy as np

from vida.cerebro import Genoma
from vida.evolucao import treinar, carregar
from vida.simulacao import Simulacao
from vida.config import DURACAO_DIA, NOMES

if getattr(sys, "frozen", False):          # rodando como VIDA.exe: salva ao lado do .exe
    PASTA = os.path.join(os.path.dirname(sys.executable), "dados")
else:
    PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados")
MUNDO_SALVO = os.path.join(PASTA, "mundo.pkl")
CRONICA = os.path.join(PASTA, "cronica.txt")
DIARIOS = os.path.join(PASTA, "diarios.txt")


def escrever_diarios(sim, caminho):
    """O mundo interior de cada um: o que sentiu, perguntou, concluiu e leu."""
    from vida.livros import IDEIAS
    with open(caminho, "w", encoding="utf-8") as f:
        for s in sim.seres:
            mt = s.mente
            pers = ", ".join(f"{k} {v:.1f}" for k, v in s.tracos.items())
            f.write(f"=================== DIÁRIO DE {s.nome.upper()} ({s.sexo}) ===================\n")
            f.write(f"Personalidade: {pers}\n")
            f.write(f"Agora: tristeza {mt.tristeza:.2f} | alegria {mt.alegria:.2f} | sentido {mt.sentido:.2f}\n")
            f.write(f"Livros lidos: {', '.join(lv.titulo for lv in s.lidos) or 'nenhum'}\n")
            f.write(f"Ideias: {', '.join(mt.ideias) or 'nenhuma'}\n")
            if mt.perguntas:
                f.write("Ainda se pergunta:\n" + "".join(f"  ? {p}\n" for p in mt.perguntas.values()))
            if mt.respostas:
                f.write("Conclusões:\n" + "".join(f"  - {r}\n" for r in mt.respostas.values()))
            if mt.crencas:
                f.write("Crenças:\n" + "".join(f"  - {c}\n" for c in mt.crencas.values()))
            f.write("Pensamentos, em ordem:\n")
            for d, h, txt in mt.diario:
                f.write(f"  dia {d:3d} hora {h:3d}  {txt}\n")
            f.write("\n")


def escolher_genomas(rng):
    dados = carregar()
    if dados is None:
        print("Nenhum cérebro treinado encontrado (dados/cerebros.npz).")
        print("Rode primeiro:  python main.py treinar")
        print("Usando cérebros ALEATÓRIOS (vão agir de forma caótica)...\n")
        return [Genoma.aleatorio(rng) for _ in NOMES]
    pop, apt, ger = dados
    print(f"Cérebros da geração {ger} carregados (aptidão dos melhores: {', '.join(f'{a:.2f}' for a in apt[:4])})")
    return [g.copia() for g in pop[:4]]


def carregar_mundo():
    """Mundo salvo, se for desta versão (cérebros de versões antigas não cabem no mundo novo)."""
    if not os.path.exists(MUNDO_SALVO):
        return None
    try:
        with open(MUNDO_SALVO, "rb") as f:
            sim = pickle.load(f)
        from vida.config import N_ENTRADAS
        if (sim.seres[0].cerebro.Wi.shape[1] != N_ENTRADAS or not hasattr(sim, "influencias")
                or not hasattr(sim.seres[0], "vocab")):
            raise ValueError("versão antiga")
        return sim
    except Exception as e:
        print(f"O mundo salvo não serve para esta versão ({e}); começando um mundo novo.")
        return None


def internet_do_caio(args, sim=None):
    """A internet do Caio (Wikipédia em português, ao vivo). --sem-internet desliga."""
    from vida.internet import Internet
    online = not getattr(args, "sem_internet", False)
    if sim is not None:                       # mundo carregado: a internet dele vem junto
        caio = next((s for s in sim.seres if s.internet is not None), None)
        if caio is not None:
            caio.internet.online = online
        return None
    return Internet(os.path.join(PASTA, "internet_cache.json"), online=online)


def cmd_viver(args):
    rng = np.random.default_rng(args.semente)
    sim = carregar_mundo() if args.continuar else None
    if sim is not None:
        print(f"Mundo carregado: dia {sim.mundo.dia}")
        internet_do_caio(args, sim)
    else:
        sim = Simulacao(escolher_genomas(rng), semente=args.semente, aprender=True, modo_vida=True,
                        internet=internet_do_caio(args))
    ja_salvos = len(sim.eventos)

    total = args.dias * DURACAO_DIA
    if args.ver:
        from vida import tela
        tela.preparar_terminal()
    try:
        for t in range(total):
            sim.passo()
            if args.ver:
                tela.desenhar(sim, mostrar_terreno=not args.sem_terreno)
                time.sleep(0 if args.rapido else 0.05)
            elif sim.mundo.hora == 0:
                print(f"--- fim do dia {sim.mundo.dia - 1} ---")
                for d, h, _, txt in sim.eventos[ja_salvos:]:
                    print(f"  d{d} h{h:3d}  {txt}")
                print(sim.resumo())
                ja_salvos = len(sim.eventos)
    except KeyboardInterrupt:
        pass
    finally:
        if args.ver:
            tela.restaurar_terminal()
    os.makedirs(PASTA, exist_ok=True)
    with open(MUNDO_SALVO, "wb") as f:
        pickle.dump(sim, f)
    with open(CRONICA, "w", encoding="utf-8") as f:
        for d, h, tipo, txt in sim.eventos:
            f.write(f"dia {d:3d} hora {h:3d}  [{tipo}]  {txt}\n")
    if args.ver or sim.mundo.hora != 0:
        print("\n" + sim.resumo())
    escrever_diarios(sim, DIARIOS)
    print(f"\nMundo salvo em {MUNDO_SALVO} (use --continuar).")
    print(f"Crônica completa em {CRONICA}")
    print(f"Diários (o mundo interior de cada um) em {DIARIOS}")


def cmd_visual(args):
    try:
        from vida import visual
    except ImportError:
        print("Precisa do pygame:  pip install pygame")
        return 1
    rng = np.random.default_rng(args.semente)
    sim = carregar_mundo() if args.continuar else None
    if sim is None:
        sim = Simulacao(escolher_genomas(rng), semente=args.semente, aprender=True, modo_vida=True,
                        internet=internet_do_caio(args))
    else:
        internet_do_caio(args, sim)

    def salvar(s):
        os.makedirs(PASTA, exist_ok=True)
        with open(MUNDO_SALVO, "wb") as f:
            pickle.dump(s, f)
        with open(CRONICA, "w", encoding="utf-8") as f:
            for d, h, tipo, txt in s.eventos:
                f.write(f"dia {d:3d} hora {h:3d}  [{tipo}]  {txt}\n")
        escrever_diarios(s, DIARIOS)

    visual.rodar(sim, salvar, quadros=args.teste)
    if args.teste:
        return 0
    salvar(sim)
    print(sim.resumo())


def main():
    p = argparse.ArgumentParser(description="VIDA — 4 seres autônomos")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("treinar", help="evolui os cérebros (sem tela)")
    t.add_argument("--geracoes", type=int, default=150)
    t.add_argument("--populacao", type=int, default=48)
    t.add_argument("--ticks", type=int, default=2400, help="duração de cada vida no treino")
    t.add_argument("--rodadas", type=int, default=2)
    t.add_argument("--sigma", type=float, default=0.04, help="força da mutação")
    t.add_argument("--continuar", action="store_true", help="continua de dados/cerebros.npz")
    t.add_argument("--semente", type=int, default=0)

    v = sub.add_parser("viver", help="coloca os 4 seres no mundo")
    v.add_argument("--dias", type=int, default=10)
    v.add_argument("--ver", action="store_true", help="mostra o mapa preto no terminal")
    v.add_argument("--rapido", action="store_true")
    v.add_argument("--sem-terreno", action="store_true", help="mapa totalmente preto, só seres e casas")
    v.add_argument("--continuar", action="store_true", help="continua o mundo salvo")
    v.add_argument("--semente", type=int, default=None)
    v.add_argument("--sem-internet", action="store_true", help="o Caio fica sem internet")

    w = sub.add_parser("visual", help="janela com tabuleiro + painel técnico (precisa de pygame)")
    w.add_argument("--continuar", action="store_true")
    w.add_argument("--teste", type=int, default=None, help="fecha sozinho após N quadros (teste)")
    w.add_argument("--semente", type=int, default=None)
    w.add_argument("--sem-internet", action="store_true", help="o Caio fica sem internet")

    u = sub.add_parser("auditar", help="mede se as decisões vêm da mente/personalidade (livre-arbítrio)")
    u.add_argument("--mundos", type=int, default=24)
    u.add_argument("--ticks", type=int, default=2400)

    a = p.parse_args()
    if a.cmd == "visual":
        return cmd_visual(a)
    if a.cmd == "auditar":
        from vida.auditoria import auditar
        os.makedirs(PASTA, exist_ok=True)
        auditar(mundos=a.mundos, ticks=a.ticks, caminho=os.path.join(PASTA, "auditoria.txt"))
        return 0
    if a.cmd == "treinar":
        treinar(geracoes=a.geracoes, populacao=a.populacao, ticks=a.ticks, rodadas=a.rodadas,
                sigma=a.sigma, continuar=a.continuar, semente=a.semente)
    else:
        cmd_viver(a)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()        # necessário para o treino funcionar dentro do .exe
    if len(sys.argv) == 1:                  # duplo clique: abre o visual
        sys.argv.append("visual")
    sys.exit(main())
