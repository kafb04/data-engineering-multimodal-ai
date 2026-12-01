"""De onde vem o sinal que separa repouso de intenção, nas mesmas rodadas de `pipeline.treino`.

- Lateralidade: mão esquerda × mão direita com CSP + LDA. Atenção e expectativa são iguais para os
  dois lados, então separar os lados depois da seta indica informação motora. Antes da seta a
  pessoa ainda não sabe o lado, e o mesmo teste deve ficar no acaso.
- Olhos: repouso × intenção só com os 3 canais de EOG. Se eles separam bem, piscadas e movimento
  dos olhos podem explicar parte do acerto.
- Ritmos: variação da potência mu (8 a 13 Hz) e beta (13 a 30 Hz) da intenção em relação ao
  repouso, em cada eletrodo. A queda sobre C3, Cz e C4 é a marca conhecida da imaginação motora.
- Sonda linear: regressão logística sobre os embeddings do CBraMod, no lugar da votação dos vizinhos.

Treino só com as tentativas sem ruído das 7 pessoas de treino; teste com todas as tentativas da
pessoa deixada de fora. Grava `outputs/origem_do_sinal.json` e `figuras/origem_do_sinal.png`.

Uso: `python -m pipeline.origem_do_sinal` (~2 min; precisa de `data/embeddings/embedding_vectors.parquet`).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from braindecode.datasets import MOABBDataset
from braindecode.preprocessing import Preprocessor, create_windows_from_events, preprocess
from scipy import stats
from scipy.signal import welch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pipeline.avaliacao import FIG_DIR, OUT_DIR, PALETTE, holm, save, to_json
from pipeline.ingestao import CLASS_MAP, DATASET_NAME
from pipeline.amostras import ROOT, SUBJECTS, TRIAL_S, folds, load_samples
from pipeline.treino import BAND, INTENTION, REST, SFREQ, fit_csp_lda

BANDS = {"mu": (8.0, 13.0), "beta": (13.0, 30.0)}
LEFT, RIGHT = CLASS_MAP["left_hand"], CLASS_MAP["right_hand"]


def load_eog():
    """Os 3 canais de EOG nos mesmos trechos e na mesma ordem de `load_samples`."""
    dataset = MOABBDataset(dataset_name=DATASET_NAME, subject_ids=list(range(1, 10)))
    preprocess(dataset, [Preprocessor("pick", picks="eog"),
                         Preprocessor("filter", l_freq=BAND[0], h_freq=BAND[1], picks="eog"),
                         Preprocessor("resample", sfreq=SFREQ)])
    windows = create_windows_from_events(
        dataset, trial_start_offset_samples=round(REST[0] * SFREQ),
        trial_stop_offset_samples=round((INTENTION[1] - TRIAL_S) * SFREQ), preload=True, mapping=CLASS_MAP)
    X = np.stack([windows[i][0] for i in range(len(windows))]).astype(np.float64)

    def cut(begin, end):
        return X[:, :, round((begin - REST[0]) * SFREQ):round((end - REST[0]) * SFREQ)]

    return np.concatenate([cut(*REST), cut(*INTENTION)])


def by_subject(meta, idx, scores, y):
    """Área ROC de cada pessoa de teste."""
    frame = pd.DataFrame({"subject_id": meta["subject_id"].to_numpy()[idx], "y": y, "p": scores})
    return frame.groupby("subject_id").apply(lambda g: roc_auc_score(g["y"], g["p"]))


def loso(meta, fit_predict, mask=None):
    """Deixa uma pessoa de fora em cada rodada: treino nas 7 de treino sem ruído, teste na de fora."""
    subjects, clean = meta["subject_id"].to_numpy(), ~meta["has_artifact"].to_numpy()
    mask = np.ones(len(meta), bool) if mask is None else mask
    aucs = []
    for test, _, train in folds():
        train_idx = np.flatnonzero(mask & np.isin(subjects, train) & clean)
        test_idx = np.flatnonzero(mask & (subjects == test))
        y_test, scores = fit_predict(train_idx, test_idx)
        aucs.append(by_subject(meta, test_idx, scores, y_test))
    return pd.concat(aucs).reindex(SUBJECTS)


def laterality(X, meta, window):
    mask = (meta["window"] == window).to_numpy() & meta["class_id"].isin([LEFT, RIGHT]).to_numpy()
    y = (meta["class_id"] == RIGHT).to_numpy().astype(int)

    def fit_predict(train_idx, test_idx):
        model = fit_csp_lda(X, y, train_idx)
        return y[test_idx], model.predict_proba(X[test_idx].astype(np.float64))[:, 1]

    return loso(meta, fit_predict, mask)


def eyes(X_eog, meta):
    features = np.log(X_eog.var(axis=2))
    y = meta["y_true"].to_numpy()

    def fit_predict(train_idx, test_idx):
        model = LinearDiscriminantAnalysis().fit(features[train_idx], y[train_idx])
        return y[test_idx], model.predict_proba(features[test_idx])[:, 1]

    return loso(meta, fit_predict)


def linear_probe(meta):
    vectors = pd.read_parquet(ROOT / "data" / "embeddings" / "embedding_vectors.parquet",
                              columns=["sample_id", "embedding"]).set_index("sample_id")
    Z = np.stack(vectors.loc[meta["sample_id"], "embedding"].to_numpy())
    y = meta["y_true"].to_numpy()

    def fit_predict(train_idx, test_idx):
        model = LogisticRegression(max_iter=2000).fit(Z[train_idx], y[train_idx])
        return y[test_idx], model.predict_proba(Z[test_idx])[:, 1]

    return loso(meta, fit_predict)


def rhythms(X, meta):
    """Potência da intenção em relação ao repouso, em dB, por pessoa e eletrodo (média das tentativas)."""
    freqs, psd = welch(X, fs=SFREQ, nperseg=SFREQ)
    change = {}
    for name, (low, high) in BANDS.items():
        power = pd.DataFrame(psd[:, :, (freqs >= low) & (freqs < high)].mean(axis=2))
        power[["subject_id", "window"]] = meta[["subject_id", "window"]].to_numpy()
        mean = power.groupby(["subject_id", "window"]).mean()
        change[name] = 10 * np.log10(mean.xs("intencao", level="window") / mean.xs("repouso", level="window"))
    return change


def fig_origem(change, channels, aucs):
    info = mne.create_info(channels, SFREQ, "eeg").set_montage("standard_1020")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for ax, (name, table) in zip(axes, change.items()):
        values = table.mean().to_numpy()
        limit = np.abs(values).max()
        image, _ = mne.viz.plot_topomap(values, info, axes=ax, show=False, cmap="RdBu_r",
                                        vlim=(-limit, limit), names=channels)
        fig.colorbar(image, ax=ax, shrink=0.7, label="dB (intenção − repouso)")
        low, high = BANDS[name]
        ax.set_title(f"{name} ({low:.0f} a {high:.0f} Hz)".replace(".", ","))
    ax = axes[2]
    labels = list(aucs)
    for x, (label, table) in enumerate(aucs.items()):
        ax.scatter(np.full(len(table), x), table, color=PALETTE[x % len(PALETTE)], alpha=0.6, s=25)
        ax.hlines(table.mean(), x - 0.25, x + 0.25, color="black", lw=2.5)
    ax.axhline(0.5, ls="--", c="gray", label="acaso")
    ax.set_xticks(range(len(labels)), labels, fontsize=9)
    ax.set(ylabel="área ROC no teste (cada ponto é uma pessoa)", ylim=(0.2, 1.0),
           title="Média das 9 pessoas (traço)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "origem_do_sinal.png")


def main():
    mne.set_log_level("WARNING")
    X, _, meta, channels = load_samples(SFREQ, BAND, 1e6, REST, INTENTION)
    classes = pd.read_parquet(ROOT / "data" / "processed" / "fact_trial.parquet", columns=["trial_id", "class_id"])
    meta = meta.merge(classes, on="trial_id", how="left", validate="many_to_one")

    aucs = {"esquerda × direita\ndepois da seta": laterality(X, meta, "intencao"),
            "esquerda × direita\nantes da seta": laterality(X, meta, "repouso"),
            "só os olhos (EOG)\nrepouso × intenção": eyes(load_eog(), meta),
            "CBraMod + regressão\nrepouso × intenção": linear_probe(meta)}
    keys = ["lateralidade_depois_da_seta", "lateralidade_antes_da_seta", "olhos_eog", "cbramod_sonda_linear"]
    pvalues = [stats.wilcoxon(table - 0.5, alternative="greater").pvalue for table in aucs.values()]
    change = rhythms(X, meta)
    metrics = {
        **{key: {"auc_media": table.mean(), "auc_por_pessoa": table.to_dict(),
                 "pessoas_acima_do_acaso": int((table > 0.5).sum()), "wilcoxon_p": p, "wilcoxon_p_holm": p_holm}
           for key, table, p, p_holm in zip(keys, aucs.values(), pvalues, holm(pvalues))},
        "ritmos_db_intencao_menos_repouso": {
            name: {"media_entre_pessoas": dict(zip(channels, table.mean())),
                   "pessoas_com_queda_em_c3_e_c4": int(((table[channels.index("C3")] < 0)
                                                         & (table[channels.index("C4")] < 0)).sum())}
            for name, table in change.items()},
    }
    (OUT_DIR / "origem_do_sinal.json").write_text(
        json.dumps(to_json(metrics), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    FIG_DIR.mkdir(exist_ok=True)
    fig_origem(change, channels, aucs)
    for key, table, p in zip(keys, aucs.values(), pvalues):
        print(f"{key}: área ROC média {table.mean():.2f}, {(table > 0.5).sum()} de 9 acima do acaso, p = {p:.4f}")
    for name, table in change.items():
        mean = dict(zip(channels, table.mean()))
        print(f"{name}: " + ", ".join(f"{c} {mean[c]:.2f} dB" for c in ["C3", "Cz", "C4", "Pz", "POz"]))
    print("-> outputs/origem_do_sinal.json e figuras/origem_do_sinal.png", flush=True)


if __name__ == "__main__":
    main()
