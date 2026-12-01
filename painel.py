"""Painel ao vivo do pipeline: o DAG desenhado no navegador e cada etapa acontecendo em tempo real.

Roda o `run_pipeline.py` de verdade e transmite cada linha que ele imprime para a página
(`painel.html`). A página roda tudo, só uma etapa, a partir de uma ou até uma, e pode parar a
execução; as etapas fora da escolha usam as saídas já gravadas.
Cada figura regravada em `figuras/` durante a execução também é avisada, para a página mostrá-la na hora.

Uso: `uv run python painel.py` e abrir http://localhost:8000.
"""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from run_pipeline import ETAPAS, RAIZ, REGISTROS, sha256

PORTA = 8000
FIGURAS = RAIZ / "figuras"
historico, ouvintes, trava = [], [], threading.Lock()
execucao = {"processo": None, "parado": False}


def transmitir(linha):
    with trava:
        historico.append(linha)
        for fila in ouvintes:
            fila.put(linha)


def vigiar_figuras(inicio, processo):
    """Avisa cada PNG gravado depois do início, quando o tamanho para de mudar (arquivo completo)."""
    visto, avisado = {}, {}
    while processo.poll() is None:
        for png in FIGURAS.glob("*.png"):
            estado = png.stat()
            marca = (estado.st_mtime, estado.st_size)
            if estado.st_mtime >= inicio and visto.get(png.name) == marca and avisado.get(png.name) != marca:
                avisado[png.name] = marca
                transmitir(f"[figura] {png.name}")
            visto[png.name] = marca
        time.sleep(0.4)


def executar(etapas):
    inicio = time.time()
    ambiente = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    with subprocess.Popen([sys.executable, "run_pipeline.py", *etapas], cwd=RAIZ, env=ambiente,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace", start_new_session=os.name != "nt") as processo:
        execucao["processo"] = processo
        threading.Thread(target=vigiar_figuras, args=(inicio, processo), daemon=True).start()
        em_curso = None  # (etapa, início) entre "[etapa] <comando>" e "[etapa] <status> (x s)"
        for linha in processo.stdout:
            linha = linha.rstrip("\n")
            nome = linha[1:].split("]")[0] if linha.startswith("[") else ""
            if nome in ETAPAS:
                em_curso = None if linha.endswith(" s)") else (nome, datetime.now())
            transmitir(linha)
    if execucao["parado"] and em_curso:
        marcar_interrompida(*em_curso)
    transmitir(f"[fim] {'parado' if execucao['parado'] else processo.returncode}")
    execucao.update(processo=None, parado=False)


def marcar_interrompida(nome, inicio):
    """O orquestrador morre antes de gravar o registro: sem isto, o registro antigo (talvez "ok") ficaria valendo."""
    arquivo = REGISTROS / f"{nome}.json"
    anterior = json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else {}
    ultima_ok = anterior.get("duracao_s") if anterior.get("status") == "ok" else anterior.get("ultima_ok_duracao_s")
    registro = {"etapa": nome, "status": "interrompido", "inicio": inicio.isoformat(timespec="seconds"),
                "duracao_s": round((datetime.now() - inicio).total_seconds(), 1), "ultima_ok_duracao_s": ultima_ok}
    arquivo.write_text(json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parar():
    """Encerra o orquestrador e a etapa que ele estiver rodando (a árvore de processos inteira)."""
    processo = execucao["processo"]
    if processo is None:
        return False
    execucao["parado"] = True
    transmitir("[parando]")
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(processo.pid)], capture_output=True)
    else:
        os.killpg(processo.pid, signal.SIGTERM)
    return True


def desatualizadas():
    """Etapas cujas entradas mudaram desde a última execução ok: {etapa: [arquivos que mudaram]}."""
    mudancas = {}
    for nome, etapa in ETAPAS.items():
        arquivo = REGISTROS / f"{nome}.json"
        registro = json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else {}
        if registro.get("status") != "ok":
            continue
        antes, agora = registro.get("entradas", {}), sha256(etapa["entradas"])
        mudaram = sorted(f for f in antes.keys() | agora.keys() if antes.get(f) != agora.get(f))
        if mudaram:
            mudancas[nome] = mudaram
    return mudancas


class Painel(BaseHTTPRequestHandler):
    def responder(self, corpo, tipo="application/json; charset=utf-8", codigo=200):
        dados = corpo if isinstance(corpo, bytes) else corpo.encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(dados)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(dados)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.responder((RAIZ / "painel.html").read_text(encoding="utf-8"), "text/html; charset=utf-8")
        elif url.path == "/dag":
            self.responder(json.dumps(ETAPAS, ensure_ascii=False))
        elif url.path == "/registro":
            etapa = parse_qs(url.query).get("etapa", [""])[0]
            arquivo = REGISTROS / f"{etapa}.json"
            if etapa in ETAPAS and arquivo.exists():
                self.responder(arquivo.read_text(encoding="utf-8"))
            else:
                self.responder("{}", codigo=404)
        elif url.path == "/log":
            etapa = parse_qs(url.query).get("etapa", [""])[0]
            arquivo = REGISTROS / f"{etapa}.log"
            if etapa in ETAPAS and arquivo.exists():
                self.responder(arquivo.read_text(encoding="utf-8", errors="replace"), "text/plain; charset=utf-8")
            else:
                self.responder("", "text/plain; charset=utf-8", 404)
        elif url.path == "/desatualizadas":
            self.responder(json.dumps(desatualizadas(), ensure_ascii=False))
        elif url.path == "/metricas":
            arquivo = RAIZ / "outputs" / "metricas.json"
            self.responder(arquivo.read_text(encoding="utf-8") if arquivo.exists() else "{}")
        elif url.path.startswith("/figuras/"):
            nome = url.path.removeprefix("/figuras/")
            arquivo = FIGURAS / nome
            if nome.endswith(".png") and "/" not in nome and "\\" not in nome and arquivo.is_file():
                self.responder(arquivo.read_bytes(), "image/png")
            else:
                self.responder("{}", codigo=404)
        elif url.path == "/eventos":
            self.eventos()
        else:
            self.responder("{}", codigo=404)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path == "/parar":
            return self.responder(json.dumps({"parado": parar()}))
        if url.path != "/rodar":
            return self.responder("{}", codigo=404)
        if execucao["processo"] is not None:
            return self.responder('{"erro": "já existe uma execução em andamento"}', codigo=409)
        pedidas = [e for e in parse_qs(url.query).get("etapas", [""])[0].split(",") if e]
        if not pedidas or set(pedidas) - set(ETAPAS):
            return self.responder('{"erro": "escolha ao menos uma etapa válida"}', codigo=400)
        etapas = [nome for nome in ETAPAS if nome in pedidas]
        with trava:
            historico.clear()
        transmitir(f"[inicio] {json.dumps(etapas)}")
        threading.Thread(target=executar, args=(etapas,), daemon=True).start()
        self.responder(json.dumps({"etapas": etapas}))

    def eventos(self):
        """Server-sent events: o histórico da execução atual e depois cada linha nova."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        fila = queue.Queue()
        with trava:
            for linha in historico:
                fila.put(linha)
            ouvintes.append(fila)
        try:
            while True:
                try:
                    mensagem = f"data: {fila.get(timeout=15)}\n\n"
                except queue.Empty:
                    mensagem = ": ainda aqui\n\n"
                self.wfile.write(mensagem.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            with trava:
                ouvintes.remove(fila)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    print(f"painel em http://localhost:{PORTA} (Ctrl+C para sair)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORTA), Painel).serve_forever()
