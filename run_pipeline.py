"""Pipeline orquestrado pelo Prefect: cada etapa é uma task, o pipeline é um flow.

Uso:
    uv run python run_pipeline.py                     # todas as etapas
    uv run python run_pipeline.py treino avaliacao    # só as etapas nomeadas
    uv run python run_pipeline.py robustez            # etapa opcional, só quando nomeada
    uv run prefect server start                       # histórico em http://127.0.0.1:4200

O grafo de etapas é declarado em `ETAPAS`. Cada etapa grava `outputs/execucoes/<etapa>.json`
(status, duração, sha256 das entradas e das saídas, semente, commit) e `<etapa>.log`. Se uma etapa
falha, as que dependem dela não rodam, e o flow termina como falho no Prefect.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from graphlib import TopologicalSorter
from itertools import chain
from pathlib import Path

from prefect import flow, task

RAIZ = Path(__file__).resolve().parent
REGISTROS = RAIZ / "outputs" / "execucoes"
SEMENTE = 42  # a mesma de pipeline.amostras.SEED, repetida para o orquestrador não importar o torch
MOABB = "MOABB BNCI2014_001 (baixado na 1ª execução para ~/mne_data)"
CBRAMOD = "Hugging Face braindecode/cbramod-pretrained (commit fixo em pipeline/embeddings.py)"


def dbt(*args):
    return ["-m", "dbt.cli.main", *args, "--project-dir", "dbt", "--profiles-dir", "dbt"]


ETAPAS = {
    "ingestao": {
        "comando": ["-m", "pipeline.ingestao"],
        "depende_de": [],
        "entradas": ["pipeline/ingestao.py"],
        "externas": [MOABB],
        "saidas": ["data/processed"],
    },
    "qualidade": {
        "comando": dbt("build", "--exclude", "source:predictions"),
        "depende_de": ["ingestao"],
        "entradas": ["dbt/dbt_project.yml", "dbt/models", "dbt/tests", "data/processed"],
        "saidas": ["data/gold"],
    },
    "treino": {
        "comando": ["-m", "pipeline.treino"],
        "depende_de": ["qualidade"],
        "entradas": ["pipeline/treino.py", "pipeline/amostras.py", "pipeline/ingestao.py",
                     "data/processed/fact_trial.parquet"],
        "externas": [MOABB],
        "saidas": ["models", "data/predictions"],
        "semente": SEMENTE,
    },
    "testes_predicoes": {
        "comando": dbt("test", "--select", "source:predictions"),
        "depende_de": ["treino"],
        "entradas": ["dbt/models", "data/processed/fact_trial.parquet", "data/predictions"],
        "saidas": [],
    },
    "embeddings": {
        "comando": ["-m", "pipeline.embeddings"],
        "depende_de": ["qualidade"],
        "entradas": ["pipeline/embeddings.py", "pipeline/amostras.py", "pipeline/ingestao.py",
                     "data/processed/fact_trial.parquet"],
        "externas": [MOABB, CBRAMOD],
        "saidas": ["data/embeddings", "figuras/pares_vizinhos.png"],
        "semente": SEMENTE,
    },
    "avaliacao": {
        "comando": ["-m", "pipeline.avaliacao"],
        "depende_de": ["testes_predicoes", "embeddings"],
        "entradas": ["pipeline/avaliacao.py", "pipeline/embeddings.py", "pipeline/amostras.py", "pipeline/ingestao.py",
                     "data/processed", "data/gold", "data/predictions",
                     "data/embeddings/fact_embedding.parquet",
                     "data/embeddings/fact_neighbor.parquet"],
        "externas": [MOABB],
        "saidas": ["outputs/metricas.json",
                   "figuras/sinal_c3_cz_c4.png",
                   "figuras/exemplos_acertos_erros.png",
                   "figuras/distribuicao_classes.png",
                   "figuras/curvas_treino.png",
                   "figuras/auc_por_pessoa.png",
                   "figuras/matriz_confusao.png",
                   "figuras/tsne.png",
                   "figuras/semelhanca_vizinhos.png"],
    },
    "robustez": {
        "comando": ["-m", "pipeline.robustez"],
        "depende_de": ["treino"],
        "entradas": ["pipeline/robustez.py", "pipeline/treino.py", "pipeline/amostras.py", "pipeline/ingestao.py",
                     "pipeline/avaliacao.py", "data/processed/fact_trial.parquet",
                     "data/predictions/fact_prediction.parquet"],
        "externas": [MOABB],
        "saidas": ["outputs/robustez.json", "figuras/robustez.png"],
        "semente": SEMENTE,
        "opcional": True,
    },
    "origem_do_sinal": {
        "comando": ["-m", "pipeline.origem_do_sinal"],
        "depende_de": ["embeddings"],
        "entradas": ["pipeline/origem_do_sinal.py", "pipeline/avaliacao.py", "pipeline/embeddings.py", "pipeline/treino.py", "pipeline/amostras.py",
                     "pipeline/ingestao.py", "data/processed/fact_trial.parquet",
                     "data/embeddings/embedding_vectors.parquet"],
        "externas": [MOABB],
        "saidas": ["outputs/origem_do_sinal.json", "figuras/origem_do_sinal.png"],
    },
}


def arquivos(caminho):
    """Arquivos de um caminho; pastas são percorridas."""
    alvo = RAIZ / caminho
    if alvo.is_dir():
        return sorted(item for item in alvo.rglob("*") if item.is_file())
    return [alvo] if alvo.is_file() else []


def sha256(caminhos):
    hashes = {}
    for arquivo in chain.from_iterable(map(arquivos, caminhos)):
        with arquivo.open("rb") as conteudo:
            digest = hashlib.file_digest(conteudo, "sha256").hexdigest()
        hashes[arquivo.relative_to(RAIZ).as_posix()] = f"sha256:{digest}"
    return hashes


def atualizada(saida, desde):
    """A saída tem ao menos um arquivo gravado depois de `desde`."""
    return any(arquivo.stat().st_mtime >= desde for arquivo in arquivos(saida))


def linha_de_comando(etapa):
    return " ".join(["python", *etapa["comando"]])


def commit():
    def git(*args):
        return subprocess.run(["git", *args], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    codigo = ["pipeline", "dbt", "run_pipeline.py", "pyproject.toml", "uv.lock"]
    alterado = git("status", "--porcelain", "--", *codigo)
    return git("rev-parse", "--short", "HEAD") + ("+alteracoes" if alterado else "")


def executar(nome):
    etapa = ETAPAS[nome]
    registro = {
        "etapa": nome, "status": "falhou", "inicio": datetime.now().isoformat(timespec="seconds"),
        "duracao_s": None, "comando": linha_de_comando(etapa),
        "depende_de": etapa["depende_de"], "entradas": sha256(etapa["entradas"]),
        "entradas_externas": etapa.get("externas", []), "saidas": {}, "semente": etapa.get("semente"),
        "commit": commit(), "python": platform.python_version(), "sistema": platform.platform(),
    }
    for saida in map(RAIZ.joinpath, etapa["saidas"]):
        (saida.parent if saida.suffix else saida).mkdir(parents=True, exist_ok=True)
    ambiente = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    inicio = time.time()
    with (
        (REGISTROS / f"{nome}.log").open("w", encoding="utf-8") as log,
        subprocess.Popen([sys.executable, *etapa["comando"]], cwd=RAIZ, env=ambiente,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace") as processo,
    ):
        for linha in processo.stdout:
            print(f"  {linha}", end="", flush=True)
            log.write(linha)
    registro["duracao_s"] = round(time.time() - inicio, 1)
    if processo.returncode == 0 and all(atualizada(saida, inicio) for saida in etapa["saidas"]):
        registro.update(status="ok", saidas=sha256(etapa["saidas"]))
    return registro


def gravar(registro):
    (REGISTROS / f"{registro['etapa']}.json").write_text(
        json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[{registro['etapa']}] {registro['status']} ({registro['duracao_s']} s)", flush=True)


@task(retry_delay_seconds=10)
def etapa(nome):
    """Uma etapa do pipeline como task do Prefect: roda, grava o registro e falha se não deu ok."""
    print(f"[{nome}] {linha_de_comando(ETAPAS[nome])}", flush=True)
    registro = executar(nome)
    gravar(registro)
    if registro["status"] != "ok":
        raise RuntimeError(f"etapa {nome}: {registro['status']}")


@flow(name="bci-iv-2a")
def rodar(selecionadas: list[str] | None = None):
    """Executa as etapas pedidas (as não opcionais, se nenhuma) na ordem do grafo e devolve o status."""
    selecionadas = selecionadas or []
    desconhecidas = set(selecionadas) - set(ETAPAS)
    if desconhecidas:
        raise ValueError(f"etapa desconhecida: {sorted(desconhecidas)}. Opções: {list(ETAPAS)}")
    REGISTROS.mkdir(parents=True, exist_ok=True)
    grafo = {nome: e["depende_de"] for nome, e in ETAPAS.items()}
    ordem = TopologicalSorter(grafo).static_order()
    status = {}
    pedidas = selecionadas or [n for n, e in ETAPAS.items() if not e.get("opcional")]
    # uma etapa por vez, na ordem do grafo: o painel acompanha a etapa em curso pela saída
    for nome in (n for n in ordem if n in pedidas):
        bloqueio = [d for d in ETAPAS[nome]["depende_de"] if status.get(d, "ok") != "ok"]
        if bloqueio:
            gravar({"etapa": nome, "status": "nao_rodou", "duracao_s": 0,
                    "inicio": datetime.now().isoformat(timespec="seconds"),
                    "motivo": f"depende de {bloqueio}"})
            status[nome] = "nao_rodou"
            continue
        # só repete quem baixa (sinal do MOABB, pesos do CBraMod): erro de código falharia de novo
        repeticoes = 1 if nome in ("ingestao", "embeddings") else 0
        estado = etapa.with_options(name=nome, retries=repeticoes)(nome, return_state=True)
        status[nome] = "ok" if estado.is_completed() else "falhou"
    if any(s != "ok" for s in status.values()):
        raise RuntimeError("pipeline incompleto: " + ", ".join(f"{n} {s}" for n, s in status.items()))
    return status


def main():
    sys.stdout.reconfigure(errors="replace")
    try:
        status = rodar(sys.argv[1:])
    except (ValueError, RuntimeError) as erro:
        sys.exit(str(erro))
    print("\n" + "\n".join(f"{nome:<17} {s}" for nome, s in status.items()))


if __name__ == "__main__":
    main()
