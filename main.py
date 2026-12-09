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

PASTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dados")
MUNDO_SALVO = os.path.join(PASTA, "mundo.pkl")
CRONICA = os.path.join(PASTA, "cronica.txt")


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


def cmd_viver(args):
    rng = np.random.default_rng(args.semente)
    if args.continuar and os.path.exists(MUNDO_SALVO):
        with open(MUNDO_SALVO, "rb") as f:
            sim = pickle.load(f)
        print(f"Mundo carregado: dia {sim.mundo.dia}")
    else:
        sim = Simulacao(escolher_genomas(rng), semente=args.semente, aprender=True, modo_vida=True)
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
    print(f"\nMundo salvo em {MUNDO_SALVO} (use --continuar). Crônica completa em {CRONICA}")


def main():
    p = argparse.ArgumentParser(description="VIDA — 4 seres autônomos")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("treinar", help="evolui os cérebros (sem tela)")
    t.add_argument("--geracoes", type=int, default=150)
    t.add_argument("--populacao", type=int, default=48)
    t.add_argument("--ticks", type=int, default=1200, help="duração de cada vida no treino")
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

    a = p.parse_args()
    if a.cmd == "treinar":
        treinar(geracoes=a.geracoes, populacao=a.populacao, ticks=a.ticks, rodadas=a.rodadas,
                sigma=a.sigma, continuar=a.continuar, semente=a.semente)
    else:
        cmd_viver(a)


if __name__ == "__main__":
    sys.exit(main())
