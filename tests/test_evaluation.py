"""
Tests des fonctions de evaluation.py.

Usage :
  pytest tests/

Les petits exemples vérifient chaque règle sur un cas dont on connaît la réponse.
Le dernier test vérifie que tous les arbres de référence de Sequoia sont jugés valides
(il télécharge le corpus s'il n'est pas déjà dans data/).
"""

import sys
from pathlib import Path

import pytest
import requests
from conllu import parse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluation import check_tree, read_answer, word_scores  # noqa: E402

# « Le chat dort . »
SENTENCE = [
    {"id": 1, "form": "Le", "head": 2, "deprel": "det"},
    {"id": 2, "form": "chat", "head": 3, "deprel": "nsubj"},
    {"id": 3, "form": "dort", "head": 0, "deprel": "root"},
    {"id": 4, "form": ".", "head": 3, "deprel": "punct"},
]
CORRECT = [(1, 2, "det"), (2, 3, "nsubj"), (3, 0, "root"), (4, 3, "punct")]


# Validité des arbres

def test_correct_tree():
    assert check_tree(CORRECT, SENTENCE) == "ok"


def test_no_root():
    rows = [(1, 2, "det"), (2, 3, "nsubj"), (3, 2, "obj"), (4, 3, "punct")]
    assert check_tree(rows, SENTENCE) == "nombre de racines"


def test_two_roots():
    rows = [(1, 2, "det"), (2, 0, "root"), (3, 0, "root"), (4, 3, "punct")]
    assert check_tree(rows, SENTENCE) == "nombre de racines"


def test_cycle():
    rows = [(1, 2, "det"), (2, 0, "root"), (3, 4, "obj"), (4, 3, "punct")]
    assert check_tree(rows, SENTENCE) == "cycle"


def test_missing_word():
    rows = [(1, 2, "det"), (2, 3, "nsubj"), (3, 0, "root")]
    assert check_tree(rows, SENTENCE) == "IDs incorrects"


def test_unknown_relation():
    rows = [(1, 2, "det"), (2, 3, "nsubj"), (3, 0, "root"), (4, 3, "noun")]
    assert check_tree(rows, SENTENCE) == "relation inconnue"


def test_word_is_its_own_head():
    rows = [(1, 1, "det"), (2, 3, "nsubj"), (3, 0, "root"), (4, 3, "punct")]
    assert check_tree(rows, SENTENCE) == "tête invalide"


# Lecture de la réponse du modèle

def test_read_answer():
    answer = ("UPOS:\n1\tLe\tDET\n2\tchat\tNOUN\n3\tdort\tVERB\n4\t.\tPUNCT\n\nDEPENDENCIES:\n"
              "1\tLe\tDET\t2\tdet\n2\tchat\tNOUN\t3\tnsubj\n3\tdort\tVERB\t0\troot\n4\t.\tPUNCT\t3\tpunct")
    assert read_answer(answer) == CORRECT


def test_malformed_line_is_ignored():
    # ligne réellement produite par Qwen après « n' » : numéro et mot collés
    assert read_answer("3'en\tPRON\t4\tiobj") == []


# UAS / LAS

def percentages(rows):
    scores = word_scores(rows, SENTENCE)
    return (100 * sum(uas for _, uas, _ in scores) / len(scores),
            100 * sum(las for _, _, las in scores) / len(scores))


def test_scores_correct():
    assert percentages(CORRECT) == (100, 100)


def test_scores_wrong_relation():
    rows = [(1, 2, "det"), (2, 3, "obj"), (3, 0, "root"), (4, 3, "punct")]
    assert percentages(rows) == (100, 75)


def test_scores_wrong_head():
    rows = [(1, 3, "det"), (2, 3, "nsubj"), (3, 0, "root"), (4, 3, "punct")]
    assert percentages(rows) == (75, 75)


def test_scores_subtype_ignored():
    rows = [(1, 2, "det"), (2, 3, "nsubj:pass"), (3, 0, "root"), (4, 3, "punct")]
    assert percentages(rows) == (100, 100)


def test_scores_missing_word():
    rows = [(1, 2, "det"), (2, 3, "nsubj"), (3, 0, "root")]
    assert percentages(rows) == (75, 75)


# Arbres de référence de Sequoia

@pytest.mark.parametrize("split", ["train", "dev", "test"])
def test_gold_trees_are_valid(split):
    path = Path("data") / f"fr_sequoia-ud-{split}-r2.15.conllu"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        url = f"https://raw.githubusercontent.com/UniversalDependencies/UD_French-Sequoia/r2.15/fr_sequoia-ud-{split}.conllu"
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
    for sent in parse(path.read_text(encoding="utf-8")):
        rows = [(t["id"], t["head"], t["deprel"]) for t in sent if isinstance(t["id"], int)]
        assert check_tree(rows, sent) == "ok", sent.metadata["sent_id"]
