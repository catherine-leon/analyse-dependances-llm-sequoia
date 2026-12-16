"""
Analyse des résultats : intervalles de confiance, erreurs de Qwen + LoRA et d'UDPipe 2.

Le script relit les prédictions enregistrées par run_experiment.py (results/full/*.jsonl) :
aucun modèle n'est relancé.

Usage :
  python analyse_erreurs.py

Les tableaux sont écrits dans results/full/analyse/.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from conllu import parse

from evaluation import LABELS, word_scores, words

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
pd.set_option("display.max_colwidth", 80)

UD_VERSION = "r2.15"
RESULTS = Path("results/full")
OUT = RESULTS / "analyse"
SYSTEMS = ["Qwen_LoRA", "UDPipe2"]
ALL_SYSTEMS = ["Qwen_zero-shot", "Qwen_few-shot", "Qwen_LoRA", "UDPipe2"]
SEED = 42


def load_split(split):
    """Télécharge une partie de Sequoia (train ou test) si besoin et la lit."""
    path = Path("data") / f"fr_sequoia-ud-{split}-{UD_VERSION}.conllu"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = (f"https://raw.githubusercontent.com/UniversalDependencies/UD_French-Sequoia/"
               f"{UD_VERSION}/fr_sequoia-ud-{split}.conllu")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
    return parse(path.read_text(encoding="utf-8"))


def base(rel):
    """Relation sans sous-type ; None si le modèle n'a rien prédit pour ce mot."""
    return rel.split(":")[0] if isinstance(rel, str) else None


def load_predictions(name):
    """Prédictions d'un système : {phrase : {"rows": [(mot, tête, relation)], "status": ...}}."""
    lines = (RESULTS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return {p["id"]: p for p in map(json.loads, lines)}


def save(table, name):
    print(f"\n=== {name} ===\n{table}")
    table.to_csv(OUT / f"{name}.csv")


# 1. Intervalles de confiance

def bootstrap(predictions, sentences, systems, label, n=10000):
    """Intervalles de confiance à 95 % pour l'UAS et le LAS, par bootstrap sur les phrases :
    on tire n fois au hasard (avec remise) autant de phrases que dans le test et on recalcule
    les scores. Le même tirage sert pour tous les systèmes, ce qui permet de comparer leurs écarts."""
    counts = {}
    for name in systems:
        per_sentence = []
        for s in sentences:
            scores = word_scores(predictions[name][s.metadata["sent_id"]]["rows"], s)
            per_sentence.append((len(scores), sum(u for _, u, _ in scores), sum(l for _, _, l in scores)))
        counts[name] = np.array(per_sentence)

    draws = np.random.default_rng(SEED).integers(0, len(sentences), size=(n, len(sentences)))
    samples, rows = {}, []
    for name, c in counts.items():
        n_words = c[draws, 0].sum(axis=1)
        samples[name] = {"UAS": 100 * c[draws, 1].sum(axis=1) / n_words,
                         "LAS": 100 * c[draws, 2].sum(axis=1) / n_words}
        for metric, col in [("UAS", 1), ("LAS", 2)]:
            low, high = np.percentile(samples[name][metric], [2.5, 97.5])
            rows.append({"système": name, "mesure": metric,
                         "score": round(100 * c[:, col].sum() / c[:, 0].sum(), 2),
                         "IC 95 % bas": round(low, 2), "IC 95 % haut": round(high, 2)})
    save(pd.DataFrame(rows), f"1_intervalles_confiance_{label}")

    if "UDPipe2" in systems and "Qwen_LoRA" in systems:
        gap = samples["UDPipe2"]["LAS"] - samples["Qwen_LoRA"]["LAS"]
        low, high = np.percentile(gap, [2.5, 97.5])
        print(f"Écart de LAS UDPipe 2 - Qwen + LoRA : IC 95 % [{low:.1f} ; {high:.1f}], "
              f"écart <= 0 dans {np.mean(gap <= 0):.2%} des tirages")


# Une ligne par mot

def word_table(test, predictions):
    """Une ligne par mot et par système : la référence, la prédiction,
    si la tête et la relation sont correctes, et la distance entre le mot et sa tête."""
    records = []
    for sent in test:
        sid = sent.metadata["sent_id"]
        forms = {t["id"]: t["form"] for t in words(sent)}
        forms[0] = "ROOT"
        for name in SYSTEMS:
            predicted = {}
            for i, h, rel in predictions[name][sid]["rows"]:
                predicted.setdefault(i, (h, rel))
            for t in words(sent):
                head, rel = predicted.get(t["id"], (None, None))
                records.append({
                    "system": name, "sent_id": sid, "text": sent.metadata["text"], "length": len(words(sent)),
                    "word_id": t["id"], "form": t["form"],
                    "gold_head": forms[t["head"]], "gold_rel": t["deprel"],
                    "pred_head": forms.get(head, "?"), "pred_rel": rel,
                    "head_ok": head == t["head"],
                    "rel_ok": base(rel) == base(t["deprel"]),
                    "distance": abs(t["id"] - t["head"]) if t["head"] != 0 else None,
                })
    df = pd.DataFrame(records)
    df["LAS"] = df.head_ok & df.rel_ok
    df["relation"] = df.gold_rel.map(base)
    df["pred_base"] = df.pred_rel.map(base)
    return df


# 2. Erreurs de tête et de relation

def error_type(row):
    if row.head_ok and row.rel_ok:
        return "tête et relation correctes"
    if row.head_ok:
        return "relation fausse seulement"
    if row.rel_ok:
        return "tête fausse seulement"
    return "tête et relation fausses"


def error_types(df):
    """Part des erreurs qui viennent de la tête, de la relation ou des deux."""
    df["error_type"] = df.apply(error_type, axis=1)
    table = pd.crosstab(df.system, df.error_type, normalize="index") * 100
    save(table.round(1), "2_types_erreurs")


# 3 et 4. Distance et longueur

def las_by_distance(df):
    """LAS selon le nombre de mots entre un mot et sa tête (la racine n'est pas comptée)."""
    with_head = df[df.distance.notna()].copy()
    with_head["distance_bin"] = pd.cut(with_head.distance, [0, 1, 3, 7, 1000], labels=["1", "2-3", "4-7", "8+"])
    table = with_head.groupby(["distance_bin", "system"], observed=True).LAS.mean().unstack() * 100
    table["n"] = with_head[with_head.system == SYSTEMS[0]].groupby("distance_bin", observed=True).size()
    save(table.round(1), "3_LAS_par_distance")


def las_by_length(df):
    """LAS selon la longueur de la phrase (en mots)."""
    df["length_bin"] = pd.cut(df.length, [0, 10, 20, 30, 50, 1000],
                              labels=["1-10", "11-20", "21-30", "31-50", "51+"])
    table = df.groupby(["length_bin", "system"], observed=True).LAS.mean().unstack() * 100
    table["phrases"] = df[df.system == SYSTEMS[0]].groupby("length_bin", observed=True).sent_id.nunique()
    save(table.round(1), "4_LAS_par_longueur")


# 5. Relations et fréquence dans le train

def las_by_relation(df, train):
    """LAS pour chaque relation présente au moins 20 fois dans le test, avec sa fréquence dans le train.
    La corrélation de Spearman indique si les relations fréquentes sont mieux prédites."""
    train_counts = Counter(base(t["deprel"]) for s in train for t in words(s))
    table = df.groupby(["relation", "system"]).LAS.mean().unstack() * 100
    table["n_test"] = df[df.system == SYSTEMS[0]].groupby("relation").size()
    table["n_train"] = table.index.map(train_counts)
    table = table[table.n_test >= 20].sort_values("Qwen_LoRA", ascending=False)
    save(table.round(1), "5_LAS_par_relation")
    rho = table.n_train.corr(table.Qwen_LoRA, method="spearman")
    print(f"Corrélation de Spearman entre fréquence dans le train et LAS de Qwen : {rho:.2f} "
          f"({len(table)} relations)")


# 6. Confusions de relations

def confusions(df):
    """Relations les plus souvent confondues par Qwen (référence -> prédiction),
    et combien de ces confusions ont malgré tout la bonne tête."""
    qwen = df[(df.system == "Qwen_LoRA") & df.pred_base.notna()]
    wrong = qwen[~qwen.rel_ok]
    pairs = wrong.groupby([wrong.relation, wrong.pred_base])
    table = pd.DataFrame({"n": pairs.size(), "dont_tête_correcte": pairs.head_ok.sum()})
    save(table.sort_values("n", ascending=False).head(12), "6_confusions_qwen")


# 7. Typologie des erreurs de Qwen

def typology(df):
    """Classe les erreurs de Qwen en types définis par des règles sur les relations,
    compte chaque type et enregistre, pour chacun, les phrases les plus courtes
    où UDPipe 2 a raison et Qwen se trompe (pour choisir les exemples à la main).
    Les comptes sont approximatifs et les types peuvent se recouper."""
    qwen = df[df.system == "Qwen_LoRA"].set_index(["sent_id", "word_id"])
    udpipe_ok = df[df.system == "UDPipe2"].set_index(["sent_id", "word_id"]).LAS
    qwen["udpipe_ok"] = udpipe_ok
    errors = qwen[~qwen.LAS]

    rules = {
        "A1. Rattachement du groupe prépositionnel":
            (qwen.relation.isin(["obl", "nmod"]),
             errors.relation.isin(["obl", "nmod"]) & errors.pred_base.isin(["obl", "nmod"])
             & (errors.relation != errors.pred_base) & ~errors.head_ok),
        "A2. Portée de la coordination":
            (qwen.relation == "conj", errors.relation == "conj"),
        "B1. Expressions figées":
            (qwen.relation == "fixed", errors.relation == "fixed"),
        "B2. Causative faire + infinitif":
            (qwen.gold_rel.isin(["nsubj:caus", "aux:caus"]), errors.gold_rel.isin(["nsubj:caus", "aux:caus"])),
        "B3. Copule être":
            (qwen.relation == "cop", errors.relation == "cop"),
        "C. Il personnel ou impersonnel":
            (qwen.form.str.lower() == "il",
             (errors.form.str.lower() == "il") & errors.relation.isin(["nsubj", "expl"])
             & errors.pred_base.isin(["nsubj", "expl"]) & (errors.relation != errors.pred_base)),
    }

    counts, examples = [], []
    for name, (in_test, is_error) in rules.items():
        type_errors = errors[is_error]
        counts.append({"type": name, "erreurs de Qwen": len(type_errors), "occurrences dans le test": int(in_test.sum())})
        shortest = type_errors[type_errors.udpipe_ok].sort_values("length").head(5).reset_index()
        shortest.insert(0, "type", name)
        examples.append(shortest)
    save(pd.DataFrame(counts).set_index("type"), "7_typologie")
    columns = ["type", "text", "form", "gold_head", "gold_rel", "pred_head", "pred_rel"]
    pd.concat(examples)[columns].to_csv(OUT / "7_typologie_exemples.csv", index=False)

    long_errors = (errors.distance >= 4).sum()
    print(f"Erreurs sur des dépendances de 4 mots ou plus : {long_errors} sur {len(errors)} "
          f"({100 * long_errors / len(errors):.0f} %)")


# 8. Arbres invalides

def invalid_trees(test, predictions):
    """Liste les arbres invalides de Qwen + LoRA avec la raison et, pour les cycles,
    les mots qui forment le cycle."""
    by_id = {s.metadata["sent_id"]: s for s in test}
    rows = []
    for sid, p in predictions["Qwen_LoRA"].items():
        if p["status"] == "ok":
            continue
        sent = by_id[sid]
        forms = {t["id"]: t["form"] for t in words(sent)}
        detail = ""
        if p["status"] == "cycle":
            heads = {i: h for i, h, _ in p["rows"]}
            for start in heads:
                path, i = [], start
                while i != 0 and i not in path:
                    path.append(i)
                    i = heads[i]
                if i != 0:
                    detail = " -> ".join(forms[j] for j in path[path.index(i):])
                    break
        elif p["status"] == "relation inconnue":
            detail = ", ".join(rel for _, _, rel in p["rows"] if base(rel) not in LABELS)
        rows.append({"raison": p["status"], "mots": len(forms), "détail": detail, "phrase": sent.metadata["text"]})
    save(pd.DataFrame(rows).sort_values(["raison", "mots"]).reset_index(drop=True), "8_arbres_invalides")


# 9. Erreurs dans les deux sens

def examples(df):
    """Mots où un seul des deux systèmes se trompe (ponctuation exclue, phrases les plus courtes en premier)."""
    wide = df.pivot_table(index=["sent_id", "word_id"], columns="system", values="LAS", aggfunc="first")
    only_qwen_wrong = wide[(wide.UDPipe2 == 1) & (wide.Qwen_LoRA == 0)].index
    only_udpipe_wrong = wide[(wide.UDPipe2 == 0) & (wide.Qwen_LoRA == 1)].index
    both_wrong = wide[(wide.UDPipe2 == 0) & (wide.Qwen_LoRA == 0)].index
    print(f"\nSeul Qwen se trompe : {len(only_qwen_wrong)} mots ; seul UDPipe 2 : {len(only_udpipe_wrong)} ; "
          f"les deux : {len(both_wrong)}")

    columns = ["sent_id", "text", "form", "gold_head", "gold_rel", "pred_head", "pred_rel"]
    indexed = df.set_index(["sent_id", "word_id"])
    for filename, index, wrong_system in [("9a_exemples_qwen_faux", only_qwen_wrong, "Qwen_LoRA"),
                                          ("9b_exemples_udpipe_faux", only_udpipe_wrong, "UDPipe2")]:
        rows = indexed.loc[index]
        rows = rows[(rows.system == wrong_system) & (rows.relation != "punct")]
        rows.reset_index().sort_values("length")[columns].to_csv(OUT / f"{filename}.csv", index=False)


def main():
    OUT.mkdir(exist_ok=True)
    test = load_split("test")
    train = load_split("train")
    predictions = {name: load_predictions(name) for name in ALL_SYSTEMS}
    common_ids = set(json.loads((RESULTS / "config.json").read_text())["common_test_ids"])

    bootstrap(predictions, test, SYSTEMS, "test_complet")
    bootstrap(predictions, [s for s in test if s.metadata["sent_id"] in common_ids], ALL_SYSTEMS, "100_phrases")

    df = word_table(test, predictions)
    error_types(df)
    las_by_distance(df)
    las_by_length(df)
    las_by_relation(df, train)
    confusions(df)
    typology(df)
    invalid_trees(test, predictions)
    examples(df)


if __name__ == "__main__":
    main()
