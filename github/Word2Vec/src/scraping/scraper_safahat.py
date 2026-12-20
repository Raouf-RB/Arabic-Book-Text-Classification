import argparse
import csv
import json
import random
import time
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

THEMES = {
    "politique": "https://www.safahat.org/books/categories/politics/",
    "critique_litteraire": "https://www.safahat.org/books/categories/literary.criticism/",
}

LIENS_LIVRES = "li.bookCover > a[href]"
TITRE = "article.book div.details > h2"
AUTEUR = "article.book div.details div.author a"
DESCRIPTION = "article.book div.details div.content p"
LIENS_CHAPITRES = "div.bookIndex ul.list a[href]"
TEXTE = "article.chapterContent"
BRUIT = "div.footnote, sup, h2.drafts"

FICHIER = Path("data/raw/student_3_books.jsonl")
METADATA = Path("data/metadata/student_3_books.csv")
USER_AGENT = "Mozilla/5.0 (compatible; USTHB-M2-HPC-NLP-student-project)"
MIN_CARACTERES = 500


def get_page(url):
    for essai in range(1, 4):
        try:
            response = requests.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=(10, 30),
            )
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.RequestException(f"HTTP {response.status_code}")
            response.raise_for_status()
            if not response.encoding or response.encoding.lower() == "iso-8859-1":
                response.encoding = response.apparent_encoding
            time.sleep(random.uniform(1.5, 3.5))
            return BeautifulSoup(response.text, "lxml")
        except requests.RequestException as exc:
            print(f"Erreur sur {url} (essai {essai}/3) : {exc}")
            time.sleep(2 * essai)
    return None


def robots_ok(url):
    parser = RobotFileParser()
    parser.set_url("https://www.safahat.org/robots.txt")
    try:
        parser.read()
        return parser.can_fetch(USER_AGENT, url)
    except Exception as exc:
        print(f"Impossible de lire robots.txt : {exc}. Vérifiez les règles du site avant de continuer.")
        return False


def get_book_links(theme_url, max_books):
    links = []
    for page_number in range(1, 51):
        page_url = theme_url if page_number == 1 else f"{theme_url}{page_number}/"
        soup = get_page(page_url)
        if soup is None:
            break
        before = len(links)
        for anchor in soup.select(LIENS_LIVRES):
            href = anchor.get("href")
            if href:
                link = urljoin(page_url, href)
                if link not in links:
                    links.append(link)
        if len(links) >= max_books:
            return links[:max_books]
        if len(links) == before:
            break
    return links


def texte(soup, selector):
    element = soup.select_one(selector)
    return element.get_text(" ", strip=True) if element else ""


def get_book(url, theme):
    soup = get_page(url)
    if soup is None:
        return None

    title = texte(soup, TITRE)
    chapter_links = []
    for anchor in soup.select(LIENS_CHAPITRES):
        href = anchor.get("href")
        if href:
            link = urljoin(url, href)
            if link not in chapter_links:
                chapter_links.append(link)

    if not title or not chapter_links:
        print("Titre ou sommaire introuvable :", url)
        return None

    chapters_text = []
    for chapter_url in chapter_links:
        page = get_page(chapter_url)
        if page is None:
            print("Chapitre inaccessible, livre ignoré :", chapter_url)
            return None
        for article in page.select(TEXTE):
            for noise in article.select(BRUIT):
                noise.decompose()
            chapter_text = article.get_text("\n", strip=True)
            if chapter_text:
                chapters_text.append(chapter_text)

    full_text = "\n".join(chapters_text).strip()
    if len(full_text) < MIN_CARACTERES:
        print("Texte trop court, livre ignoré :", url)
        return None

    return {
        "id": url.rstrip("/").split("/")[-1],
        "title": title,
        "author": texte(soup, AUTEUR),
        "theme": theme,
        "url": url,
        "text": full_text,
        "student_id": "student_3",
        "description": "\n".join(
            p.get_text(" ", strip=True) for p in soup.select(DESCRIPTION)
        ),
        "n_chapters": len(chapter_links),
    }


def livres_deja_faits():
    urls, counts = set(), {}
    if FICHIER.exists():
        with FICHIER.open(encoding="utf-8") as file:
            for line in file:
                try:
                    book = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "url" not in book or "theme" not in book:
                    continue
                urls.add(book["url"])
                counts[book["theme"]] = counts.get(book["theme"], 0) + 1
    return urls, counts


def exporter_metadata():
    rows = []
    if FICHIER.exists():
        with FICHIER.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    book = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows.append({
                    "id": book.get("id", ""),
                    "title": book.get("title", ""),
                    "author": book.get("author", ""),
                    "theme": book.get("theme", ""),
                    "url": book.get("url", ""),
                    "student_id": book.get("student_id", "student_3"),
                    "n_chapters": book.get("n_chapters", 0),
                    "n_words": len((book.get("text") or "").split()),
                })
    METADATA.parent.mkdir(parents=True, exist_ok=True)
    with METADATA.open("w", encoding="utf-8-sig", newline="") as file:
        columns = ["id", "title", "author", "theme", "url", "student_id", "n_chapters", "n_words"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Métadonnées écrites : {METADATA} ({len(rows)} livres)")


def main():
    parser = argparse.ArgumentParser(description="Collecter les livres de politique et de critique littéraire.")
    parser.add_argument("--limit", type=int, default=25, help="nombre de livres à collecter par thème")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit doit être supérieur à zéro")

    urls, counts = livres_deja_faits()
    FICHIER.parent.mkdir(parents=True, exist_ok=True)
    if FICHIER.exists() and not FICHIER.read_bytes().endswith(b"\n"):
        with FICHIER.open("a", encoding="utf-8") as file:
            file.write("\n")

    for theme, category_url in THEMES.items():
        if not robots_ok(category_url):
            print(f"Collecte ignorée pour {theme} : robots.txt ne permet pas la collecte ou n'est pas accessible.")
            continue

        already = counts.get(theme, 0)
        remaining = args.limit - already
        if remaining <= 0:
            print(f"[{theme}] objectif déjà atteint ({already}/{args.limit})")
            continue

        links = get_book_links(category_url, args.limit * 3)
        added = 0
        for book_url in links:
            if added >= remaining:
                break
            if book_url in urls:
                continue
            book = get_book(book_url, theme)
            if not book:
                continue
            with FICHIER.open("a", encoding="utf-8") as file:
                file.write(json.dumps(book, ensure_ascii=False) + "\n")
            urls.add(book_url)
            added += 1
            print(f"[{theme}] {already + added}/{args.limit} — {book['title'][:70]}")

        if added < remaining:
            print(f"[{theme}] seulement {already + added}/{args.limit} livres récupérés. Relancez après vérification du site.")

    exporter_metadata()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Collecte interrompue. Relancez la même commande pour reprendre.")
