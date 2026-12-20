import glob
import json
import os
import random
import re
import sys
import urllib.request
from collections import Counter

import nltk

MIN_LONGUEUR_TOKEN = 2   
MIN_TOKENS = 100         
TEST_SIZE = 1 / 3        
SEED = 42

#liste de mots pour garder de nltk et le fichier github

THEMATIC_WORDS_TO_KEEP = {
    # Mots pour le theme Policier
    "جريمه", "جريم", "محقق", "شرطه", "شرط", "قتل", "قاتل", "سرق", "سر", "جاسوس", 
    "مخبر", "تحقيق", "دليل", "سلاح", "مسدس", "رصاصه", "دم", "جثه", "هروب", "سجن",
    
    # Mots pour le theme Roman
    "حب", "عشق", "قلب", "عاطفه", "زواج", "طلاق", "عائله", "ام", "اب", "ابن", 
    "بنت", "رجل", "امراه", "طفل", "بيت", "مدينه", "قريه", "حياه", "موت", "فرح", 
    "حزن", "دموع", "ابتسامه", "لقاء", "فراق",
    
    # Verbes de narration très fréquents (cruciaux pour le style)
    "قال", "قالت", "كان", "كانت", "ذهب", "ذهبت", "رأى", "رأت", "نظر", "نظرت"
}

STOPWORDS_URL = "https://raw.githubusercontent.com/mohataher/arabic-stop-words/master/list.txt"
STOPWORDS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stopwords_ar.txt")

tokenizer = nltk.RegexpTokenizer(r"[\u0621-\u064A]+") #\u0621 : C'est le code Unicode de la lettre (Hamza) et \u064A pour yaa

def nettoyer_texte(text):
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)   # diacritiques
    text = text.replace("\u0640", "")                                  # tatweel
    text = re.sub(r"[أإآٱؤئ]", "ا", text)                              # alef et hamza -> alef
    text = text.replace("ى", "ي")                                       # alef maqsura
    text = text.replace("ک", "ك").replace("ی", "ي").replace("ے", "ي")   # lettres persanes
    text = text.replace("ہ", "ه").replace("ھ", "ه")
    text = text.replace("ة", "ه")  # On normalise aussi le taa marbuta pour correspondre à la liste
    return text

def charger_stopwods():
    if not os.path.exists(STOPWORDS_FILE):
        try:
            print("telechargemenr de la liste stopwords ...")
            urllib.request.urlretrieve(STOPWORDS_URL, STOPWORDS_FILE)
        except Exception as e :
            sys.exit(f"telechargement impossible ({e}).")
    with open(STOPWORDS_FILE, encoding="utf-8-sig") as f:
            liste_github = f.read().split()    
    try:
            nltk.data.find("corpora/stopwords")
    except LookupError:
            nltk.download("stopwords", quiet=True)

    stopwords = set()
    for mot in set(liste_github) | set(nltk.corpus.stopwords.words("arabic")):
          stopwords.update(tokenizer.tokenize(nettoyer_texte(mot)))

    stopwords_final = stopwords - THEMATIC_WORDS_TO_KEEP

    print(f"Total de stopwords bruts : {len(stopwords)}")
    print(f"Mots thématiques protégés : {len(THEMATIC_WORDS_TO_KEEP)}")
    print(f"Total de stopwords finaux : {len(stopwords_final)}")

    return stopwords_final


def preprocess(text, stopwords):
    tokens = tokenizer.tokenize(nettoyer_texte(text))
    tokens = [t for t in tokens if len(t) >= MIN_LONGUEUR_TOKEN]
    return [t for t in tokens if t not in stopwords]

def decouper_train_test(livres):
    ids_par_theme = {}
    for livre in livres:
          ids_par_theme.setdefault(livre["theme"],[]).append(livre["id"])

    split = {}
    for theme , ids in ids_par_theme.items():
        ids.sort()
        random.Random(SEED).shuffle(ids)
        n_test = max(1, round(len(ids) * TEST_SIZE))
        for i, id_livre in enumerate(ids):
                    split[id_livre] = "test" if i < n_test else "train"
    return split

def traiter_fichier(entree, stopwords):
    nom = os.path.basename(entree).replace("_books.jsonl", "").replace(".jsonl", "")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, '..', '..'))
    dossier_sortie = os.path.join(project_root, "data", "processed")
    os.makedirs(dossier_sortie, exist_ok=True)
    
    sortie = os.path.join(dossier_sortie, nom + "_preprocessed.jsonl")

    with open(entree, encoding="utf-8") as f:
        livres = [json.loads(ligne) for ligne in f if ligne.strip()]
        
    split = decouper_train_test(livres)

    resultats = []
    for livre in livres:
        tokens = preprocess(livre.get("text", ""), stopwords)
        if len(tokens) == 0:
            status = "empty"
        elif len(tokens) < MIN_TOKENS:
            status = "too_short"
        else:
            status = "ok"
            
        resultat = dict(livre)
        resultat.pop("text", None) 
        
        resultat.update({
            "split": split[livre["id"]], 
            "text_clean": " ".join(tokens), 
            "tokens": tokens,
            "n_tokens": len(tokens), 
            "status": status
        })
        resultats.append(resultat)

    with open(sortie, "w", encoding="utf-8") as f:
        for resultat in resultats:
            f.write(json.dumps(resultat, ensure_ascii=False) + "\n")

    print(f"\n {entree} : {len(resultats)} livres écrits dans {sortie}")
    print("  Statuts :", dict(Counter(r["status"] for r in resultats)))
    print("  Theme / split :", dict(Counter((r["theme"], r["split"]) for r in resultats)))

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(base_dir, '..', '..'))
    dossier_raw = os.path.join(project_root, "data", "raw")

    fichiers = sys.argv[1:] or sorted(glob.glob(os.path.join(dossier_raw, "*.jsonl")))
    fichiers = [f for f in fichiers if "books" in os.path.basename(f) and "processed" not in f]

    if not fichiers:
        sys.exit(f"Aucun fichier 'books.jsonl' trouvé dans {dossier_raw}/")
        
    stopwords = charger_stopwods()
    
    for fichier in fichiers:
        traiter_fichier(fichier, stopwords)

if __name__ == "__main__":
    main()