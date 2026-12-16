# Évaluation d'un LLM pour l'analyse syntaxique en dépendances du français : comparaison du prompting et du fine-tuning LoRA


Projet du cours *Syntaxe et sémantique* (M2 Industries de la langue, Université Grenoble Alpes, 2026).
Auteure : Ekaterina Leonova.

## Objectif

Dans quelle mesure le prompting et le fine-tuning permettent-ils à un LLM généraliste de réaliser une analyse syntaxique en dépendances du français ? Quelles difficultés subsistent par rapport à un analyseur spécialisé ?

Le projet reprend la méthode de Matsuda et al. (2025), qui adaptent des LLM par fine-tuning LoRA pour l'analyse en dépendances, dans un cadre un peu différent : un autre corpus français (Sequoia), un modèle plus petit (Qwen2.5-1.5B) et peu de données d'entraînement (environ 2 200 phrases). On compare **le même modèle** avant et après fine-tuning à un analyseur spécialisé.

| Système | Description |
|---|---|
| UDPipe 2 | Analyseur spécialisé, modèle `french-sequoia-ud-2.15-241121` (API LINDAT) |
| Qwen zero-shot | Qwen2.5-1.5B-Instruct, consigne seule |
| Qwen few-shot | Même consigne + 3 phrases annotées du train |
| Qwen + LoRA | Même consigne sans exemples, après fine-tuning LoRA sur la partie train de Sequoia (2 190 phrases après filtrage) |

Toutes les variantes de Qwen reçoivent la même consigne, inspirée de Matsuda et al. : d'abord les parties du discours (UPOS), puis les têtes et les relations, dans un tableau `ID FORM UPOS HEAD DEPREL`.

## Données

[UD French-Sequoia](https://github.com/UniversalDependencies/UD_French-Sequoia), version 2.15, téléchargé automatiquement par le script.

- train : 2 231 phrases (2 190 utilisées ; 41 exemples dont la séquence d'entrée et de sortie dépasse 2 048 tokens sont exclus de l'entraînement) ;
- dev : 100 phrases tirées au hasard, seulement pour suivre la perte pendant l'entraînement ;
- test : 456 phrases. Un sous-ensemble aléatoire de 100 phrases (graine 42) est évalué par tous les systèmes ; le test complet n'est évalué que pour UDPipe 2 et Qwen + LoRA, afin de limiter le temps de calcul.

Tous les systèmes reçoivent la tokenisation de référence (gold).

Exemple simplifié de l'entrée et de la sortie attendues (phrase illustrative, hors corpus) :

Entrée :

```
1   Le
2   chat
3   dort
4   .
```

Sortie :

```
UPOS:
1   Le     DET
2   chat   NOUN
3   dort   VERB
4   .      PUNCT

DEPENDENCIES:
1   Le     DET     2   det
2   chat   NOUN    3   nsubj
3   dort   VERB    0   root
4   .      PUNCT   3   punct
```

La colonne `HEAD` contient l'identifiant du gouverneur syntaxique (0 pour la racine), et `DEPREL` indique le type de dépendance.

## Installation

```bash
pip install -r requirements.txt
```

Les versions des bibliothèques de l'expérience sont celles utilisées sur le serveur (Python 3.9). L'analyse, les graphiques et les tests ont été exécutés avec Python 3.13.

Les scripts téléchargent Sequoia depuis GitHub, Qwen depuis Hugging Face et utilisent l'API en ligne d'UDPipe 2 : un accès à Internet est nécessaire.

## Matériel et paramètres

L'expérience principale a été exécutée sur un serveur de l'UGA :

| | |
|---|---|
| GPU | NVIDIA RTX A6000 (48 Go) |
| Logiciels | Python 3.9, PyTorch 2.8.0 (CUDA 12.8), transformers 4.57.6, peft 0.17.1 |
| Durée totale | environ 1 h, dont 29 min de fine-tuning |
| UDPipe 2 | exécuté par l'API LINDAT (serveurs de l'Université Charles de Prague) |

Paramètres du fine-tuning (proches de ceux de Matsuda et al., 2025) :

| Paramètre | Valeur |
|---|---|
| Modèle | Qwen2.5-1.5B-Instruct |
| LoRA | rang 16, alpha 32, dropout 0,05, toutes les couches linéaires |
| Paramètres entraînés | 18,5 M (1,2 % du modèle) |
| Époques | 3 (411 mises à jour) |
| Taux d'apprentissage | 2e-4, décroissance cosinus, 3 % de warm-up |
| Taille de lot effective | 16 (4 × 4 avec accumulation de gradient) |
| Précision | bfloat16 |
| Longueur maximale | 2 048 tokens |
| Perte | calculée seulement sur la réponse, pas sur la consigne |
| Génération | déterministe (greedy) |

La perte sur le dev diminue jusqu'à la fin de l'entraînement (0,059 à la mise à jour 50, 0,019 à la mise à jour 400) : aucun signe apparent de surapprentissage selon cet indicateur (`results/full/train_log.csv`).

![Perte pendant le fine-tuning](results/full/figures/4_perte.png)

## Utilisation

```bash
python run_experiment.py --quick   # test technique : quelques minutes
python run_experiment.py           # expérience complète : environ 1 h sur une A6000
python analyse_erreurs.py          # intervalles de confiance et analyse des erreurs
python figures.py                  # graphiques
pytest tests/                      # tests de la lecture des réponses, de la validité des arbres et des scores
```

Les paramètres (version d'UD, modèle, nombre d'époques, taux d'apprentissage, rang LoRA, etc.) sont regroupés au début de `run_experiment.py`. Seul ce script demande un GPU ; les autres travaillent à partir des prédictions sauvegardées dans `results/full/`.

Les résultats sont écrits dans `results/full/` (ou `results/quick/`). Si le script est interrompu, il suffit de le relancer : les prédictions déjà calculées et les checkpoints d'entraînement sont réutilisés.

## Évaluation

- **UAS / LAS** : proportion de mots dont la tête (UAS), ou la tête et la relation (LAS), sont correctes. Comme dans l'évaluation CoNLL 2018, les sous-types (`obl:arg`, `nsubj:pass`...) sont ignorés pour le LAS. La ponctuation est comptée.
- **Score par mot** : chaque dépendance prédite compte, même si l'arbre est invalide.
- **Score strict** : un arbre invalide (mauvais nombre de mots, plusieurs racines, cycle, relation inconnue...) compte zéro pour toute la phrase.
- **Arbres valides** : proportion de phrases pour lesquelles les dépendances extraites de la sortie forment un arbre bien construit. Cette mesure porte sur les arbres reconstruits, et non sur la conformité exacte du texte généré au format demandé. Les identifiants des mots, les têtes et les relations sont extraits des réponses, puis vérifiés (couverture des mots, validité des têtes et des relations, unicité de la racine et absence de cycles).
- **Intervalles de confiance** : intervalles à 95 % obtenus par bootstrap sur les phrases (10 000 tirages avec remise ; le même tirage sert pour tous les systèmes, ce qui permet de comparer leurs écarts).

Les fonctions de lecture des réponses, de vérification des arbres et de calcul des scores (`evaluation.py`) sont testées dans `tests/test_evaluation.py` : chaque règle est vérifiée sur un petit exemple dont la réponse est connue, et tous les arbres de référence de Sequoia (train, dev et test) sont bien jugés valides.

## Résultats

100 phrases test communes (2 406 mots), intervalles de confiance à 95 % entre crochets :

| Système | UAS (%) | LAS (%) | LAS strict (%) | Arbres valides |
|---|---|---|---|---|
| Qwen zero-shot | 0,6 [0,2–1,0] | 0,1 [0,0–0,2] | 0,0 | 2 % |
| Qwen few-shot | 15,8 [12,9–19,0] | 7,5 [5,8–9,6] | 1,3 | 14 % |
| Qwen + LoRA | 85,3 [81,2–88,8] | 81,4 [77,5–84,9] | 79,5 | 97 % |
| UDPipe 2 | 95,4 [94,0–96,7] | 94,1 [92,7–95,5] | 94,1 | 100 % |

Test complet (456 phrases, 10 044 mots) :

| Système | UAS (%) | LAS (%) | LAS strict (%) | Arbres valides |
|---|---|---|---|---|
| Qwen + LoRA | 86,9 [85,4–88,2] | 83,4 [81,9–84,8] | 79,7 | 97,2 % |
| UDPipe 2 | 95,75 [95,1–96,3] | 94,49 [93,8–95,1] | 94,49 | 100 % |

Sans fine-tuning, Qwen produit peu d'arbres valides (2 % en zero-shot et 14 % en few-shot). Après fine-tuning LoRA (29 minutes d'entraînement), 97 % des arbres sont valides et le LAS atteint 83 %. L'écart de LAS avec UDPipe 2 sur le test complet est de 11,1 points, avec un intervalle de confiance à 95 % de [9,9 ; 12,3] : il est nettement supérieur à zéro.

![LAS des quatre systèmes](results/full/figures/1_LAS_systemes.png)

## Analyse des erreurs

Tous les tableaux de cette section sont produits par `analyse_erreurs.py` (dossier `results/full/analyse/`), sur le test complet.

**Arbres invalides.** Sur les 100 phrases communes, les erreurs de correspondance des identifiants sont la première cause d'invalidité relevée en zero-shot (90 phrases). En few-shot, les problèmes concernent notamment les identifiants (31), le nombre de racines (28) et les relations inconnues (14). Après fine-tuning, seuls 13 arbres sur 456 restent invalides : 6 cycles entre deux ou trois mots, tous dans des phrases de 26 à 60 mots (par exemple *tels → ACT → tels* dans *les paramètres de la coagulation tels que l'ACT*, *peu → plus → peu* dans *un peu plus de 150 millions*) ; 3 relations inconnues, dont deux parties du discours utilisées comme relations (`noun`, `sym`) dans des titres sans verbe ; 2 lignes mal formées après une élision (*n'en*, *s'en* : le modèle écrit `3'en` au lieu de `3 en`) ; 2 mots rattachés à eux-mêmes. Ces nombres correspondent à la première cause d'invalidité détectée pour chaque phrase.

**Erreurs de tête et erreurs de relation.** La plupart des erreurs de Qwen portent sur le choix de la tête, pas sur l'étiquette :

| | Qwen + LoRA | UDPipe 2 |
|---|---|---|
| Tête et relation correctes | 83,4 % | 94,5 % |
| Relation fausse seulement | 3,5 % | 1,3 % |
| Tête fausse seulement | 6,9 % | 2,7 % |
| Tête et relation fausses | 6,2 % | 1,5 % |

**Relations et fréquence dans le train.** Les scores sont élevés pour plusieurs relations généralement locales (`det` 96,9, `case` 95,7, `aux` 94,9, `amod` 92,6) et plus faibles pour celles qui demandent de choisir où rattacher un constituant (`obl` 70,2, `conj` 62,5, `acl` 56,6, `advcl` 34,2). Sur les 26 relations présentes au moins 20 fois dans le test, la corrélation de Spearman entre la fréquence de la relation dans le train et le LAS de Qwen est de 0,59 : les relations fréquentes sont en général mieux prédites, mais la fréquence n'explique pas tout. L'écart le plus important concerne `fixed` (expressions figées) : 13,1 pour Qwen contre 92,9 pour UDPipe 2, alors que la relation apparaît 410 fois dans le train.

![LAS par relation](results/full/figures/3_LAS_relations.png)

**Distance entre le mot et sa tête.** La distance est mesurée par la différence absolue entre les positions du mot et de son gouverneur de référence (`abs(ID - HEAD)` pour une dépendance non racine). L'écart avec UDPipe 2 est de 6 points de LAS pour les mots voisins et de 23 points à partir de 4 mots de distance ; 44 % des erreurs de Qwen portent sur des dépendances de 4 mots ou plus.

| Distance | Dépendances | Qwen + LoRA | UDPipe 2 |
|---|---|---|---|
| 1 mot | 4 066 | 91,5 | 97,7 |
| 2–3 mots | 3 565 | 84,7 | 95,4 |
| 4–7 mots | 1 084 | 63,1 | 86,3 |
| 8 mots et plus | 873 | 60,8 | 83,7 |

![LAS selon la distance](results/full/figures/2_LAS_distance.png)

On observe également une baisse du LAS avec la longueur de la phrase : le LAS de Qwen passe de 93,7 (1–10 mots) à 78,7 (plus de 50 mots), celui d'UDPipe 2 de 97,3 à 93,0. Ces tendances sont descriptives : le type de relation, sa fréquence et la distance peuvent être liés.

**Typologie des erreurs.** Les types d'erreurs ont été identifiés à partir des résultats : les relations les moins bien prédites, les confusions les plus fréquentes entre relations et la distinction entre erreurs de tête et de relation, puis l'examen manuel des phrases où UDPipe 2 est correct et Qwen se trompe. Les erreurs ont ensuite été classées automatiquement à l'aide de règles portant sur les relations de référence et prédites (par exemple, `obl` prédit `nmod` avec une tête erronée pour le rattachement prépositionnel). Pour chaque type, les exemples ont été choisis manuellement parmi les phrases les plus courtes où UDPipe 2 est correct et Qwen se trompe. Les effectifs sont donc approximatifs et les types peuvent se recouper.

| Type | Erreurs de Qwen | Occurrences dans le test | Exemple |
|---|---|---|---|
| A1. Rattachement du groupe prépositionnel | 91 | 1 682 | *à conserver au réfrigérateur (entre 2 °C et 8 °C)* : *°C* rattaché à *réfrigérateur* (`nmod`) au lieu de *conserver* (`obl`) |
| A2. Portée de la coordination | 102 | 272 | *Précautions particulières d'élimination et manipulation* : *manipulation* coordonné à *Précautions* au lieu d'*élimination* |
| B1. Expressions figées | 86 | 99 | *A partir de ce moment* : *partir* analysé comme une subordonnée (`advcl`) au lieu d'un élément de l'expression figée (`fixed`) |
| B2. Causative *faire* + infinitif | 7 | 13 | *Le comédien a fait participer les enfants* : *fait* analysé comme racine, au lieu de *participer* avec *fait* comme auxiliaire causatif |
| B3. Copule *être* | 17 | 89 | *C'est dans une aisance toute naturelle que les élèves ont joué* : *est* rattaché à *joué* comme auxiliaire (`aux:tense`) au lieu de copule de *aisance* (`cop`) |
| C. *Il* personnel ou impersonnel | 14 | 43 | *Il sera donc limité de mars à octobre* : *il* analysé comme impersonnel (`expl:subj`) au lieu de sujet (`nsubj:pass`) |

Les types A correspondent à des ambiguïtés de rattachement connues de l'analyse syntaxique, les types B à des conventions propres à UD, le type C à une interprétation qui dépend du contexte. Dans les types B, Qwen produit souvent une structure plus proche de l'analyse traditionnelle (*faire* comme verbe principal, *joué* comme racine de la clivée) que de celle d'UD. Les causatives sont rares dans le train (7 `nsubj:caus`, 18 `aux:caus`), mais ces effectifs ne suffisent pas à établir la cause de l'erreur.

**Dans l'autre sens.** Selon le LAS, UDPipe 2 se trompe seul sur 135 mots, Qwen seul sur 1 250 ; les deux systèmes se trompent sur 418 mots. Exemples où Qwen a raison : *Nous ne pouvons nous demander…* (*nous* → `expl:pv`, UDPipe 2 : `iobj`) ; *ce qu'il adviendra* (*il* → `expl:subj`, UDPipe 2 : `nsubj`).

## Structure du dépôt

```
run_experiment.py        expérience complète : données, UDPipe 2, Qwen, LoRA, évaluation
evaluation.py            lecture des réponses, vérification des arbres, scores par mot
analyse_erreurs.py       intervalles de confiance et analyse des erreurs
figures.py               graphiques
tests/                   tests de evaluation.py
requirements.txt
results/full/            résultats de l'expérience principale (UD 2.15)
    summary_*.csv          UAS / LAS / arbres valides
    by_relation_*.csv      LAS par relation
    validity_*.csv         raisons d'invalidité des arbres
    words_*.csv            un score par mot
    *.jsonl                sorties brutes de chaque système
    train_log.csv          perte d'entraînement et de validation
    config.json            paramètres et identifiants des phrases test
    analyse/               tableaux produits par analyse_erreurs.py
    figures/               graphiques produits par figures.py
```

Les données et les poids de l'adaptateur LoRA ne sont pas versionnés (voir `.gitignore`) : ils sont recréés par les scripts.

## Reproductibilité et limites

- Graine 42 pour tous les tirages, génération déterministe (greedy). De petites différences restent possibles selon le GPU et les versions des bibliothèques.
- Une seule exécution par configuration : pas de mesure de la variance entre graines. Les intervalles de confiance portent sur l'échantillon de phrases, pas sur l'entraînement.
- Sequoia étant un corpus public, sa présence dans les données de pré-entraînement de Qwen ne peut être exclue. Les faibles performances sans fine-tuning ne permettent pas de trancher cette question.
- Les 41 phrases d'entraînement les plus longues sont ignorées pendant le fine-tuning (aucune phrase test n'est exclue).
- L'évaluation utilise la tokenisation de référence : elle ne mesure donc pas la capacité des systèmes à segmenter eux-mêmes un texte brut.
- Les difficultés de format et les erreurs syntaxiques ne peuvent pas toujours être distinguées dans les sorties sans fine-tuning.

## Conclusion

Dans les conditions étudiées, le prompting seul, même accompagné de trois exemples annotés, ne suffit pas à obtenir une analyse en dépendances fiable avec Qwen2.5-1.5B-Instruct. Le fine-tuning LoRA améliore nettement les performances : le LAS passe de 0,1 % en zero-shot et de 7,5 % en few-shot à 81,4 % sur les 100 phrases communes. Sur le test complet, le modèle adapté atteint un LAS de 83,4 %, contre 94,5 % pour UDPipe 2.

L'analyse des erreurs montre que le choix du gouverneur reste une difficulté importante, notamment pour les dépendances à longue distance et le rattachement des constituants. Le modèle obtient de bons résultats pour plusieurs relations locales, mais reste en retrait par rapport à UDPipe 2 pour des relations telles que `obl`, `conj` et `acl`, ainsi que pour certaines conventions propres à UD comme les expressions figées. Le fine-tuning rend donc l'analyse en dépendances réalisable avec le LLM étudié, sans pour autant atteindre les performances de l'analyseur spécialisé.

## Référence

Matsuda, H., Ma, C. & Asahara, M. (2025). Step-by-step Instructions and a Simple Tabular Output Format Improve the Dependency Parsing Accuracy of LLMs. *Proceedings of the 18th International Conference on Parsing Technologies (IWPT, SyntaxFest 2025)*, 11–19.
