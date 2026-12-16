"""
Lecture des réponses de Qwen et vérification des arbres de dépendances.

Ces fonctions sont utilisées par run_experiment.py et testées dans tests/test_evaluation.py.
"""

LABELS = set("acl advcl advmod amod appos aux case cc ccomp clf compound conj cop csubj dep det "
             "discourse dislocated expl fixed flat goeswith iobj list mark nmod nsubj nummod obj obl "
             "orphan parataxis punct reparandum root vocative xcomp".split())


def words(sent):
    """Mots de la phrase, sans les lignes de mots composés (par exemple « du » pour « de le »)."""
    return [t for t in sent if isinstance(t["id"], int)]


def base_label(rel):
    """Relation sans sous-type : obl:arg devient obl."""
    return rel.split(":")[0]


def read_answer(text):
    """Extrait de la réponse de Qwen le numéro, la tête et la relation de chaque mot.
    Seule la partie DEPENDENCIES est lue ; les lignes mal formées sont ignorées."""
    if "DEPENDENCIES:" in text:
        text = text.split("DEPENDENCIES:", 1)[1]
    rows = []
    for line in text.strip().splitlines():
        cols = line.strip().split("\t") if "\t" in line else line.split()
        if len(cols) >= 3 and cols[0].isdigit() and cols[-2].isdigit():
            rows.append((int(cols[0]), int(cols[-2]), cols[-1]))
    return rows


def check_tree(rows, sent):
    """Vérifie que l'analyse prédite est un arbre correct.
    Renvoie "ok" ou la première erreur trouvée : mots manquants ou en trop,
    nombre de racines, tête inexistante, relation inconnue ou cycle."""
    if [i for i, _, _ in rows] != [t["id"] for t in words(sent)]:
        return "IDs incorrects"
    heads = {i: h for i, h, _ in rows}
    if sum(h == 0 for h in heads.values()) != 1:
        return "nombre de racines"
    for i, h, rel in rows:
        if (h != 0 and h not in heads) or h == i:
            return "tête invalide"
        if base_label(rel) not in LABELS:
            return "relation inconnue"
        if (h == 0) != (rel == "root"):
            return "racine mal étiquetée"
    # Depuis chaque mot, on suit les têtes jusqu'à la racine :
    # si on repasse par un mot déjà vu, il y a un cycle.
    for i in heads:
        seen = set()
        while i != 0:
            if i in seen:
                return "cycle"
            seen.add(i)
            i = heads[i]
    return "ok"


def word_scores(rows, sent):
    """Pour chaque mot de la phrase : (relation de référence, tête correcte, tête et relation correctes).
    Si un mot apparaît plusieurs fois dans la prédiction, seule la première ligne compte."""
    predicted = {}
    for i, h, rel in rows:
        predicted.setdefault(i, (h, rel))
    scores = []
    for t in words(sent):
        ph, prel = predicted.get(t["id"], (None, None))
        uas = ph == t["head"]
        las = uas and prel is not None and base_label(prel) == base_label(t["deprel"])
        scores.append((t["deprel"], uas, las))
    return scores
