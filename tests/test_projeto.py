"""Testes do código que não depende do sinal: divisão, estatística, ingestão e orquestrador.

Uso: `uv run python -m unittest -v`.
"""
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from prefect.testing.utilities import prefect_test_harness

import run_pipeline
from pipeline.avaliacao import holm, to_json
from pipeline.ingestao import build_fact_table
from pipeline.amostras import SEED, SUBJECTS, folds


class TestDivisao(unittest.TestCase):
    def test_cada_pessoa_e_testada_uma_vez(self):
        self.assertEqual(sorted(test for test, _, _ in folds()), SUBJECTS)

    def test_conjuntos_nao_se_sobrepoem(self):
        for test, val, train in folds():
            self.assertNotEqual(test, val)
            self.assertNotIn(test, train)
            self.assertNotIn(val, train)
            self.assertEqual(len(train), 7)


class TestEstatistica(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])

    def test_holm_nao_passa_de_1(self):
        self.assertTrue((holm([0.6, 0.7, 0.9]) <= 1).all())

    def test_to_json(self):
        convertido = to_json({"a": np.float32(0.123456), "b": np.int64(3),
                              "c": [np.nan, np.bool_(True)]})
        self.assertEqual(json.loads(json.dumps(convertido)),
                         {"a": 0.1235, "b": 3, "c": [None, True]})


class TestIngestao(unittest.TestCase):
    def janela(self, run, starts):
        starts = np.array(starts)
        metadata = pd.DataFrame({"i_start_in_trial": starts, "i_stop_in_trial": starts + 1000,
                                 "i_trial_in_dataset": range(len(starts)), "target": 0})
        return SimpleNamespace(description={"subject": 4, "session": "0train", "run": run},
                               metadata=metadata, raw=SimpleNamespace(info={"sfreq": 250.0}))

    def test_fato_e_marcacao_de_ruido(self):
        windows = SimpleNamespace(datasets=[self.janela("1", [750, 2750]), self.janela("2", [500])])
        fact = build_fact_table(windows, {("0train", "1"): np.array([2750])})
        self.assertEqual(fact["trial_id"].tolist(),
                         ["A04_0train_run_1_t00", "A04_0train_run_1_t01", "A04_0train_run_2_t00"])
        self.assertEqual(fact["has_artifact"].tolist(), [False, True, False])
        self.assertEqual(fact["onset_s"].tolist(), [3.0, 11.0, 2.0])
        self.assertTrue((fact["duration_s"] == 4.0).all())


class TestCopias(unittest.TestCase):
    def test_copia_barra_os_embeddings(self):
        from pipeline.embeddings import copies
        nb = pd.DataFrame({"pool": ["todos", "todos", "todos", "treino"],
                           "same_trial": [True, False, False, False],
                           "cosine_sim": [0.999, 0.995, 0.5, 0.999]})
        # mesma tentativa e busca "treino" não contam; só o par 0,995 entre tentativas diferentes
        self.assertEqual(copies(nb, ["a", "b", "a"]), (1, 1))
        self.assertEqual(copies(nb.iloc[[0, 2, 3]], ["a", "b"]), (0, 0))


class TestReadme(unittest.TestCase):
    def test_numeros_do_readme_batem_com_as_saidas(self):
        """Se uma execução mudar algum destes números, o README desatualizado falha aqui."""
        def ler(nome):
            return json.loads((run_pipeline.RAIZ / "outputs" / nome).read_text(encoding="utf-8"))

        def br(valor, casas=2):
            return f"{valor:.{casas}f}".replace(".", ",")

        metricas, analises = ler("metricas.json"), ler("origem_do_sinal.json")
        resumo, vizinho = metricas["modelos"]["resumo_entre_pessoas"], metricas["embeddings"]["vizinho_da_mesma_pessoa"]
        esperados = [br(resumo[modelo]["auc"]["mean"]) for modelo in ("csp_lda", "eegnet", "knn")]
        esperados += [br(100 * vizinho[chave], 1) + "%" for chave in ("obtido", "acaso")]
        esperados += [br(analises[chave]["auc_media"]) for chave in
                      ("lateralidade_depois_da_seta", "lateralidade_antes_da_seta", "olhos_eog", "cbramod_sonda_linear")]
        readme = (run_pipeline.RAIZ / "README.md").read_text(encoding="utf-8")
        for valor in esperados:
            self.assertIn(valor, readme)


class TestOrquestrador(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.harness = prefect_test_harness()  # servidor do Prefect temporário, só para os testes
        cls.harness.__enter__()
        logging.getLogger("prefect").setLevel(logging.CRITICAL)  # as falhas aqui são de propósito

    @classmethod
    def tearDownClass(cls):
        cls.harness.__exit__(None, None, None)

    def rodar(self, etapas, selecionadas=None):
        """Roda o flow e devolve o status de cada etapa, lido dos registros gravados."""
        with (
            tempfile.TemporaryDirectory() as pasta,
            mock.patch.object(run_pipeline, "ETAPAS", etapas),
            mock.patch.object(run_pipeline, "REGISTROS", Path(pasta)),
        ):
            try:
                run_pipeline.rodar(selecionadas)
            except RuntimeError:
                pass  # o flow falha quando alguma etapa não dá ok; o status fica nos registros
            registros = {arquivo.stem: json.loads(arquivo.read_text(encoding="utf-8"))
                         for arquivo in Path(pasta).glob("*.json")}
        return {nome: r["status"] for nome, r in registros.items()}, registros

    @staticmethod
    def etapa(codigo, depende_de=()):
        return {"comando": ["-c", codigo], "depende_de": list(depende_de), "entradas": [], "saidas": []}

    def test_falha_bloqueia_so_as_dependentes(self):
        etapas = {"a": self.etapa("pass"), "b": self.etapa("import sys; sys.exit(1)", ["a"]),
                  "c": self.etapa("pass", ["b"]), "d": self.etapa("pass", ["a"])}
        status, registros = self.rodar(etapas)
        self.assertEqual(status, {"a": "ok", "b": "falhou", "c": "nao_rodou", "d": "ok"})
        self.assertEqual(registros["c"]["motivo"], "depende de ['b']")

    def test_saida_ausente_conta_como_falha(self):
        ausente = Path(tempfile.gettempdir()) / "saida_que_a_etapa_nao_gerou.parquet"
        status, _ = self.rodar({"a": {**self.etapa("pass"), "saidas": [str(ausente)]}})
        self.assertEqual(status, {"a": "falhou"})

    def test_saida_antiga_conta_como_falha(self):
        with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as arquivo:
            antiga = Path(arquivo.name)
        os.utime(antiga, (0, 0))
        try:
            status, _ = self.rodar({"a": {**self.etapa("pass"), "saidas": [str(antiga)]}})
        finally:
            antiga.unlink()
        self.assertEqual(status, {"a": "falhou"})

    def test_roda_so_as_etapas_pedidas(self):
        etapas = {"a": self.etapa("pass"), "b": self.etapa("pass", ["a"])}
        self.assertEqual(self.rodar(etapas, ["b"])[0], {"b": "ok"})

    def test_opcional_so_quando_pedida(self):
        etapas = {"a": self.etapa("pass"), "b": {**self.etapa("pass", ["a"]), "opcional": True}}
        self.assertEqual(self.rodar(etapas)[0], {"a": "ok"})
        self.assertEqual(self.rodar(etapas, ["b"])[0], {"b": "ok"})

    def test_etapa_desconhecida(self):
        with self.assertRaises(ValueError):
            self.rodar({"a": self.etapa("pass")}, ["x"])

    def test_dag_do_projeto_e_valido(self):
        grafo = {nome: etapa["depende_de"] for nome, etapa in run_pipeline.ETAPAS.items()}
        for dependencias in grafo.values():
            self.assertLessEqual(set(dependencias), set(grafo))
        self.assertCountEqual(run_pipeline.TopologicalSorter(grafo).static_order(), grafo)

    def test_semente_igual_a_do_treino(self):
        self.assertEqual(run_pipeline.SEMENTE, SEED)


if __name__ == "__main__":
    sys.exit(unittest.main())
