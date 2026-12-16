"""
Analyse en dépendances du français : Qwen2.5-1.5B (zero-shot, few-shot, LoRA) et UDPipe 2
sur UD French-Sequoia 2.15.

Usage :
  python run_experiment.py --quick   # test technique sur quelques phrases
  python run_experiment.py           # expérience complète

Les résultats sont écrits dans results/quick/ ou results/full/.
Si le script s'arrête, on peut le relancer : il reprend là où il s'était arrêté.
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import requests
import torch
from conllu import parse
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

from evaluation import LABELS, base_label, check_tree, read_answer, word_scores, words


# Paramètres

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="test technique sur quelques phrases")
QUICK = parser.parse_args().quick

UD_VERSION = "r2.15"
UDPIPE_MODEL = "french-sequoia-ud-2.15-241121"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42
K_SHOTS = 3

N_COMMON = 5 if QUICK else 100      # phrases test évaluées par tous les systèmes
N_FULL = 10 if QUICK else None      # None : tout le test
N_TRAIN = 50 if QUICK else None     # None : tout le train
N_DEV = 10 if QUICK else 100

EPOCHS = 1 if QUICK else 3
LR = 2e-4
LORA_R = 16
LORA_ALPHA = 32
BATCH_SIZE = 4
GRAD_ACCUM = 4
MAX_LEN = 2048
GEN_BATCH = 16

DATA = Path("data")
OUT = Path("results") / ("quick" if QUICK else "full")
DATA.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)


# 1. Données

def load_split(split):
    """Télécharge une partie de Sequoia (train, dev ou test) si besoin et la lit."""
    path = DATA / f"fr_sequoia-ud-{split}-{UD_VERSION}.conllu"
    if not path.exists():
        url = (f"https://raw.githubusercontent.com/UniversalDependencies/UD_French-Sequoia/"
               f"{UD_VERSION}/fr_sequoia-ud-{split}.conllu")
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_text(response.text, encoding="utf-8")
    return parse(path.read_text(encoding="utf-8"))


def sent_id(sent):
    return sent.metadata["sent_id"]


train = load_split("train")
dev = load_split("dev")
test = load_split("test")

# Les 100 premières phrases du test mélangé sont évaluées par tous les systèmes.
shuffled_test = random.Random(SEED).sample(test, len(test))
common_test = shuffled_test[:N_COMMON]
full_test = test if N_FULL is None else shuffled_test[:N_FULL]

# Exemples pour le few-shot : trois phrases courtes du train.
short_train = [s for s in train if 6 <= len(words(s)) <= 15]
shots = random.Random(SEED).sample(short_train, K_SHOTS)

if N_TRAIN is not None:
    train = random.Random(SEED).sample(train, N_TRAIN)
dev = random.Random(SEED).sample(dev, N_DEV)

print(f"train {len(train)} | dev {len(dev)} | test commun {len(common_test)} | test complet {len(full_test)}")


# Consigne et format des réponses

UPOS = "ADJ ADP ADV AUX CCONJ DET INTJ NOUN NUM PART PRON PROPN PUNCT SCONJ SYM VERB X"

SYSTEM = f"""You are a French dependency parser following Universal Dependencies v2.
The input is a sentence already split into words, one per line: ID<TAB>FORM. Never merge, split or change words.
Work in two steps.
Step 1. Write "UPOS:" then, for each word, a line ID<TAB>FORM<TAB>UPOS (UPOS among: {UPOS}).
Step 2. Write "DEPENDENCIES:" then, for each word, a line ID<TAB>FORM<TAB>UPOS<TAB>HEAD<TAB>DEPREL.
HEAD is the ID of the governor, 0 for the root. Exactly one word has HEAD 0 and DEPREL root. No cycles.
DEPREL is a UD relation (optionally with a subtype, e.g. obl:arg): {', '.join(sorted(LABELS))}.
Output nothing else."""


def user_message(sent):
    """Phrase donnée au modèle : un mot par ligne avec son numéro."""
    return "\n".join(f"{t['id']}\t{t['form']}" for t in words(sent))


def expected_answer(sent):
    """Réponse correcte en deux étapes : parties du discours, puis têtes et relations.
    Sert d'exemple pour le few-shot et de cible pour le fine-tuning."""
    step1 = "\n".join(f"{t['id']}\t{t['form']}\t{t['upos']}" for t in words(sent))
    step2 = "\n".join(f"{t['id']}\t{t['form']}\t{t['upos']}\t{t['head']}\t{t['deprel']}" for t in words(sent))
    return f"UPOS:\n{step1}\n\nDEPENDENCIES:\n{step2}"


def chat(sent, k=0):
    """Messages envoyés à Qwen : la consigne, k exemples corrigés (few-shot), puis la phrase."""
    messages = [{"role": "system", "content": SYSTEM}]
    for example in shots[:k]:
        messages.append({"role": "user", "content": user_message(example)})
        messages.append({"role": "assistant", "content": expected_answer(example)})
    messages.append({"role": "user", "content": user_message(sent)})
    return messages


# Sauvegarde des prédictions (une ligne par phrase, pour pouvoir reprendre un calcul interrompu)

def load_predictions(name):
    path = OUT / f"{name}.jsonl"
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {p["id"]: p for p in map(json.loads, lines)}


def save_prediction(name, sid, raw, rows, status):
    with open(OUT / f"{name}.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"id": sid, "raw": raw, "rows": rows, "status": status}, ensure_ascii=False) + "\n")


# 2. UDPipe 2

def udpipe_input(sent):
    """Phrase au format CoNLL-U avec seulement les mots : UDPipe 2 ne voit pas l'annotation de référence."""
    lines = [f"# sent_id = {sent_id(sent)}"]
    for t in sent:
        if isinstance(t["id"], tuple):
            lines.append(f"{t['id'][0]}-{t['id'][2]}\t{t['form']}" + "\t_" * 8)
        else:
            lines.append(f"{t['id']}\t{t['form']}" + "\t_" * 8)
    return "\n".join(lines) + "\n\n"


def run_udpipe(sentences):
    """Envoie les phrases à l'API d'UDPipe 2 en une seule requête et enregistre les analyses."""
    name = "UDPipe2"
    done = load_predictions(name)
    todo = [s for s in sentences if sent_id(s) not in done]
    if todo:
        response = requests.post(
            "https://lindat.mff.cuni.cz/services/udpipe/api/process",
            data={"model": UDPIPE_MODEL, "input": "conllu", "tagger": "", "parser": ""},
            files={"data": ("test.conllu", "".join(udpipe_input(s) for s in todo))},
            timeout=600)
        response.raise_for_status()
        by_id = {sent_id(s): s for s in parse(response.json()["result"])}
        for s in todo:
            rows = [(t["id"], t["head"], t["deprel"]) for t in words(by_id[sent_id(s)])]
            save_prediction(name, sent_id(s), "", rows, check_tree(rows, s))
    return load_predictions(name)


# 3 et 5. Analyse avec Qwen

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"


@torch.inference_mode()
def run_qwen(model, name, sentences, k=0):
    """Fait analyser les phrases par Qwen, par lots de GEN_BATCH phrases.
    k = nombre d'exemples dans la consigne (0 : zero-shot, 3 : few-shot).
    Les phrases déjà analysées lors d'un lancement précédent sont sautées."""
    done = load_predictions(name)
    todo = sorted([s for s in sentences if sent_id(s) not in done], key=lambda s: len(words(s)))
    model.eval()
    for start in range(0, len(todo), GEN_BATCH):
        batch = todo[start:start + GEN_BATCH]
        prompts = [tokenizer.apply_chat_template(chat(s, k), tokenize=False, add_generation_prompt=True)
                   for s in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        longest = max(len(words(s)) for s in batch)
        outputs = model.generate(**inputs, do_sample=False, max_new_tokens=30 * longest + 64,
                                 pad_token_id=tokenizer.pad_token_id)
        for s, out in zip(batch, outputs):
            raw = tokenizer.decode(out[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            rows = read_answer(raw)
            save_prediction(name, sent_id(s), raw, rows, check_tree(rows, s))
        print(f"{name} : {min(start + GEN_BATCH, len(todo))}/{len(todo)}", flush=True)
    return load_predictions(name)


# 4. Fine-tuning LoRA

def encode(sent):
    """Transforme une phrase du train en exemple d'entraînement.
    Le modèle voit la consigne et la phrase, puis la réponse correcte.
    Seule la réponse compte dans la perte (-100 = position ignorée)."""
    prompt = tokenizer.apply_chat_template(chat(sent), tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(expected_answer(sent) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return {"input_ids": prompt_ids + answer_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch):
    """Met les exemples d'un lot à la même longueur en ajoutant du remplissage à la fin."""
    length = max(len(e["input_ids"]) for e in batch)

    def pad(seq, value):
        return seq + [value] * (length - len(seq))

    return {
        "input_ids": torch.tensor([pad(e["input_ids"], tokenizer.pad_token_id) for e in batch]),
        "labels": torch.tensor([pad(e["labels"], -100) for e in batch]),
        "attention_mask": torch.tensor([pad([1] * len(e["input_ids"]), 0) for e in batch]),
    }


def fine_tune(model):
    """Entraîne un adaptateur LoRA sur le train de Sequoia.
    Les poids d'origine de Qwen ne changent pas : seules de petites matrices ajoutées
    aux couches linéaires sont entraînées. La perte sur le dev est mesurée tous les 50 pas.
    Si l'adaptateur existe déjà, il est simplement chargé."""
    adapter_dir = OUT / "lora_adapter"
    if (adapter_dir / "adapter_config.json").exists():
        print("Adaptateur LoRA déjà entraîné : chargement.")
        return PeftModel.from_pretrained(model, str(adapter_dir))

    assert not {sent_id(s) for s in test} & {sent_id(s) for s in train}

    train_data = [e for e in map(encode, train) if len(e["input_ids"]) <= MAX_LEN]
    dev_data = [e for e in map(encode, dev) if len(e["input_ids"]) <= MAX_LEN]
    print(f"Exemples d'entraînement : {len(train_data)} ({len(train) - len(train_data)} trop longs ignorés)")

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=str(OUT / "checkpoints"),
        num_train_epochs=EPOCHS, learning_rate=LR, lr_scheduler_type="cosine", warmup_ratio=0.03,
        per_device_train_batch_size=BATCH_SIZE, per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM, bf16=True, group_by_length=True,
        logging_steps=10, eval_strategy="steps", eval_steps=50,
        save_strategy="steps", save_steps=50, save_total_limit=2,
        report_to="none", seed=SEED, remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train_data,
                      eval_dataset=dev_data, data_collator=collate)
    trainer.train(resume_from_checkpoint=get_last_checkpoint(args.output_dir))

    model.save_pretrained(str(adapter_dir))
    pd.DataFrame(trainer.state.log_history).to_csv(OUT / "train_log.csv", index=False)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    return model


# 6. Évaluation

def score(name, predictions, sentences):
    """Compare chaque mot prédit à la référence. Renvoie une ligne par mot avec :
    UAS et LAS « par mot » (chaque dépendance compte, même si l'arbre est invalide),
    et UAS et LAS « stricts » (un arbre invalide compte zéro pour toute la phrase)."""
    records = []
    for s in sentences:
        p = predictions[sent_id(s)]
        valid = p["status"] == "ok"
        for rel, uas, las in word_scores(p["rows"], s):
            records.append({"system": name, "id": sent_id(s), "relation": base_label(rel),
                            "valid": valid, "UAS": uas, "LAS": las,
                            "UAS_strict": uas and valid, "LAS_strict": las and valid})
    return pd.DataFrame(records)


def summary(df):
    """Scores moyens par système (en %) et part des arbres valides."""
    table = df.groupby("system")[["UAS", "LAS", "UAS_strict", "LAS_strict"]].mean() * 100
    table["valid_trees_%"] = df.groupby(["system", "id"]).valid.first().groupby("system").mean() * 100
    return table.round(2)


def report(predictions_by_system, sentences, label):
    """Calcule et enregistre les tableaux de résultats : scores globaux, LAS par relation,
    raisons d'invalidité des arbres et scores par mot."""
    df = pd.concat([score(n, p, sentences) for n, p in predictions_by_system.items()])
    table = summary(df)
    print(f"\n=== {label} ({len(sentences)} phrases, {len(df) // len(predictions_by_system)} mots) ===")
    print(table)
    table.to_csv(OUT / f"summary_{label}.csv")

    relations = ["nsubj", "obj", "obl", "nmod", "amod", "det", "case", "advmod",
                 "conj", "mark", "acl", "cop", "aux"]
    by_rel = df[df.relation.isin(relations)].groupby(["relation", "system"]).LAS.mean().unstack() * 100
    by_rel["n"] = df[df.system == next(iter(predictions_by_system))].groupby("relation").size()
    print(by_rel.round(1))
    by_rel.round(1).to_csv(OUT / f"by_relation_{label}.csv")

    errors = {n: pd.Series([predictions[sent_id(s)]["status"] for s in sentences]).value_counts()
              for n, predictions in predictions_by_system.items()}
    pd.DataFrame(errors).fillna(0).astype(int).to_csv(OUT / f"validity_{label}.csv")
    df.to_csv(OUT / f"words_{label}.csv", index=False)


def main():
    """Déroulement de l'expérience :
    UDPipe 2, puis Qwen sans entraînement (zero-shot et few-shot),
    puis fine-tuning LoRA et analyse avec le modèle entraîné, puis tableaux de résultats."""
    udpipe = run_udpipe(full_test)

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16).cuda()
    zero_shot = run_qwen(model, "Qwen_zero-shot", common_test, k=0)
    few_shot = run_qwen(model, "Qwen_few-shot", common_test, k=K_SHOTS)

    model = fine_tune(model)
    # L'adaptateur est fusionné dans le modèle pour que la génération soit plus rapide.
    model = model.merge_and_unload()
    lora = run_qwen(model, "Qwen_LoRA", full_test, k=0)

    report({"UDPipe2": udpipe, "Qwen_zero-shot": zero_shot, "Qwen_few-shot": few_shot, "Qwen_LoRA": lora},
           common_test, "common")
    report({"UDPipe2": udpipe, "Qwen_LoRA": lora}, full_test, "full_test")

    config = {"ud_version": UD_VERSION, "udpipe_model": UDPIPE_MODEL, "model": MODEL_ID, "seed": SEED,
              "epochs": EPOCHS, "lr": LR, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
              "batch": BATCH_SIZE * GRAD_ACCUM, "max_len": MAX_LEN, "train_sentences": len(train),
              "common_test_ids": [sent_id(s) for s in common_test]}
    with open(OUT / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(f"\nTerminé. Résultats dans {OUT}/")


if __name__ == "__main__":
    main()
