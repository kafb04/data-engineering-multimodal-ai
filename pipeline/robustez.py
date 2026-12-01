"""Robustez dos resultados de `pipeline.treino`: outras sementes e janela de intenção mais tardia.

- Sementes 43 e 44: o mesmo treino com outra inicialização e outra ordem dos lotes.
- Janela de 2,0 a 3,5 s depois da seta: a seta some 1,25 s depois de aparecer, e a resposta visual
  a isso cai no começo da janela original (1,5 a 3,0 s). Se a área ROC se mantém com a janela
  mais tardia, o acerto não vem dessa resposta.

Cada variante repete as 9 rodadas de `pipeline.treino` e é comparada pessoa a pessoa com as predições
dele. Grava `outputs/robustez.json` e `figuras/robustez.png`.

Uso: `python -m pipeline.robustez` (~2,5 h em CPU; fica fora da execução padrão do pipeline).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats

from pipeline.avaliacao import FIG_DIR, MODELS, OUT_DIR, PALETTE, per_subject, save, to_json
from pipeline.amostras import ROOT, SEED, folds, load_samples
from pipeline.treino import BAND, INTENTION, REST, SFREQ, run_fold

LATE = (2.0, 3.5)
VARIANTS = {"semente_43": (43, INTENTION), "semente_44": (44, INTENTION), "janela_tardia": (SEED, LATE)}


def run(seed, intention):
    X, y, meta, _ = load_samples(SFREQ, BAND, 1e6, REST, intention)
    return pd.concat([run_fold(X, y, meta, *fold, seed=seed)[0] for fold in folds()])


def fig_robustez(seeds, late):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
    left.vlines(seeds.index, seeds.min(axis=1), seeds.max(axis=1), color="lightgray", lw=6)
    for (column, values), marker in zip(seeds.items(), "o^s"):
        left.scatter(seeds.index, values, marker=marker, color=PALETTE[1], zorder=3,
                     label=column.replace("_", " "))
    left.set(ylim=(0.5, 1.0), ylabel="área ROC no teste", xlabel="pessoa deixada de fora",
             title="EEGNet com 3 sementes")
    left.legend(fontsize=8)
    for (model, table), color in zip(late.items(), PALETTE):
        right.plot([0, 1], table.T, color=color, alpha=0.35)
        right.plot([0, 1], table.mean(), color=color, lw=3, label=MODELS[model])
    right.set(xticks=[0, 1], xticklabels=["intenção de 1,5 a 3,0 s", "intenção de 2,0 a 3,5 s"],
              xlim=(-0.2, 1.2), ylim=(0.4, 1.0), ylabel="área ROC no teste",
              title="Janela depois da resposta visual à seta")
    right.axhline(0.5, ls="--", c="gray")
    right.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "robustez.png")


def main():
    original = pd.read_parquet(ROOT / "data" / "predictions" / "fact_prediction.parquet")
    preds = pd.concat([original.assign(variante="original"),
                       *(run(*args).assign(variante=name) for name, args in VARIANTS.items())])
    auc = pd.concat({name: per_subject(g)["auc"] for name, g in preds.groupby("variante")},
                    names=["variante"]).unstack("model")

    seeds = (auc["eegnet"].unstack("variante")[["original", "semente_43", "semente_44"]]
             .rename(columns={"original": f"semente_{SEED}"}))
    late = {model: auc[model].unstack("variante")[["original", "janela_tardia"]]
            for model in ["csp_lda", "eegnet"]}
    metrics = {
        "eegnet_sementes": {
            "auc_media_por_semente": seeds.mean().to_dict(),
            "desvio_entre_sementes_por_pessoa": seeds.std(axis=1).to_dict(),
            "maior_amplitude_entre_sementes": (seeds.max(axis=1) - seeds.min(axis=1)).max()},
        "janela_tardia": {model: {
            "janela": list(LATE),
            "auc_media_original": table["original"].mean(),
            "auc_media_tardia": table["janela_tardia"].mean(),
            "auc_por_pessoa_tardia": table["janela_tardia"].to_dict(),
            "pessoas_que_cairam": int((table["janela_tardia"] < table["original"]).sum()),
            "wilcoxon_p": stats.wilcoxon(table["original"], table["janela_tardia"]).pvalue}
            for model, table in late.items()},
    }
    (OUT_DIR / "robustez.json").write_text(
        json.dumps(to_json(metrics), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    FIG_DIR.mkdir(exist_ok=True)
    fig_robustez(seeds, late)
    print("área ROC média do EEGNet: " + ", ".join(
        f"{name.replace('_', ' ')} {value:.3f}" for name, value in seeds.mean().items()))
    print("janela de 2,0 a 3,5 s: " + ", ".join(
        f"{MODELS[m]} {t['original'].mean():.3f} -> {t['janela_tardia'].mean():.3f}"
        for m, t in late.items()))
    print("-> outputs/robustez.json e figuras/robustez.png", flush=True)


if __name__ == "__main__":
    main()
