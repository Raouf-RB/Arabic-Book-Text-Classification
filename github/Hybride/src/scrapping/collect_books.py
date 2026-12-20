import argparse
import json
import re
import sys
import time
from datetime import timedelta
from pathlib import Path
from urllib.parse import urljoin


import requests
from bs4 import BeautifulSoup


BASE_URL = "https://www.safahat.org"
BOOK_URL_RE = re.compile(r"^https://www\.safahat\.org/books/(\d+)/?$")
IMG_TITLE_RE = re.compile(r"^كتاب بعنوان\s+(.+)$")
HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}


DELAY  = 1.5

THEMES = {
    "economie":        {"label_ar": "اقتصاد",    "cat": f"{BASE_URL}/books/categories/economics/",       "out": Path("results/economy")},
    "science_fiction": {"label_ar": "خيال علمي", "cat": f"{BASE_URL}/books/categories/science.fiction/", "out": Path("results/sci-fi")},
}

BOOKS_PER_THEME = 25



# Fetching Data
def fetch(url):
    time.sleep(DELAY)
    r = requests.get(url, headers=HEADERS, timeout=30)
    # Checking the request status
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "utf-8"
    
    # Returning the webpage content
    return r.text

# converting seconds into readable time format
def fmt_secs(s:float) -> str:
    return str(timedelta(seconds=int(s)))

# progress bar
def progress_bar(done:int, total:int, width: int = 20) -> str:
    filled = int(width * done / total) if total else 0
    return "█" * filled + "░" * (width - filled)

# turning messy book titles into a filename
def slugify(text: str, maxlen: int = 60) -> str:
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return re.sub(r"[\s_-]+", "_", text).strip("_")[:maxlen] or "book"


class Logger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = path.open("w", encoding="utf-8")
        
    def __call__(self, msg:str) -> None:
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()
        
        
    def close(self) -> None:
        self.f.close()
        
        
# Parsing category page ---------------------

def list_book_on_page(cat_page_url: str) -> list[tuple[str, str]]:
    """
    Return [(title, book_url), .....] from a category page.
    selector html class: li.bookCover > a[href] + img[alt="كتاب بعنوان ..."]
    """
    
    soup = BeautifulSoup(fetch(cat_page_url), "html.parser")
    books = []
    
    for li in soup.select("li.bookCover"):
        a = li.find("a", href=True)
        if not a: 
            continue 
        book_url = urljoin(BASE_URL, a["href"])
        if not BOOK_URL_RE.match(book_url):
            continue
        img = li.find("img", alt=True)
        title = ""
        if img: 
            m = IMG_TITLE_RE.match(img["alt"].strip())
            if m:
                title = m.group(1).strip()
        if not title: 
            title = f"book_{BOOK_URL_RE.match(book_url).group(1)}"
        books.append((title, book_url))
    return books



def list_all_books(theme_cfg: dict, max_books: int) -> list[tuple[str, str]]:
    """
    Go through the pagination pages, page 1 without suffix then /2/ then /3/ ....
    Stop when we reach max_books
    """
    base = theme_cfg["cat"].rstrip("/")
    found, seen, page = [], set(), 1
    
    while len(found) < max_books and page <= 20: # there is 20 books per page
        page_url = base + "/" if page == 1 else f"{base}/{page}/"
        try:
            page_books = list_book_on_page(page_url)
        except Exception as e:
            print(f"  ✗ page {page} : {e}")
            break
        if not page_books: 
            break
        new = [(t, u) for t, u in page_books if u not in seen]
        if not new:
            break
        for t, u in new:
            if len(found) >= max_books:
                break
            seen.add(u)
            found.append((t, u))
            
        print(f"  page {page} → {len(page_books)} books (total: {len(found)})")  
        page += 1
    return found


# Parsing the book page ---------------------------------

def find_read_links(book_url:str) -> dict:
    """
    return {
        "title":    str,
        "author":   str,
        "chapters": [url, url, ...]   # URLs of each chapter (HTML)
      }
    """
    
    soup = BeautifulSoup(fetch(book_url), "html.parser")
    
    title = ""
    for sel in ("article.book h2", "[class*='bookTitle']", "[class*='book-title']", "meta[property='og:title']"):
        el = soup.select_one(sel)
        if el:
            title = (el.get("content") if el.name == "meta" else el.get_text(" ", strip=True)) or ""
            if title: 
                break
    author = "غير معروف"
    for sel in ("article.book .author a", "a[href*='/authors/']", "[class*='author']"):
        el = soup.select_one(sel)
        if el:
            author = el.get_text(" ", strip=True)
            break

    # Collect chapter URLs from the book index
    chapters = []
    for a in soup.select("div.bookIndex ul.list li a[href]"):
        abs_url = urljoin(BASE_URL, a["href"])
        if abs_url not in chapters:
            chapters.append(abs_url)

    return {"title": title, "author": author, "chapters": chapters}



# scraping chapter text (HTML) ----------------------
def scrape_chapter_text(chapter_url: str) -> str:
    """
    Fetch a chapter page and return the text inside article.chapterContent,
    removing footnotes/superscripts/drafts.
    """
    try:
        soup = BeautifulSoup(fetch(chapter_url), "html.parser")
        article = soup.select_one("article.chapterContent")
        if not article:
            return ""
        # Remove noise
        for bruit in article.select("div.footnote, sup, h2.drafts"):
            bruit.decompose()
        return article.get_text("\n", strip=True)
    except Exception as e:
        print(f"    ✗ chapter {chapter_url} : {e}")
        return ""


# Orchestration --------------------------


def main() -> None: 
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-theme", type=int, default=BOOKS_PER_THEME)
    ap.add_argument("--output", default="data/raw/books.jsonl") 
    ap.add_argument("--log",       default="data/raw/collect_student_4.log")
    ap.add_argument("--dry-run", action="store_true",
                    help="List all the 25 books, didn't download yet")
    args = ap.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    log = Logger(Path(args.log))
    
    
    total_target = args.per_theme * len(THEMES)
    global_done = 0 
    global_failed = 0
    t0 = time.time()
    
    log(f"=== Collecting — {total_target} Books ===")
    log(f"JSONL output: {out}")
    log(f"Log          : {args.log}\n")

    with out.open("w", encoding="utf-8") as f:
        for theme_key, cfg in THEMES.items():
            log(f"\n── Theme {theme_key} ({cfg['label_ar']}) ──")
            log(f"   Category : {cfg['cat']}")
            log(f"   Folder : {cfg['out']}")
            
            books = list_all_books(cfg, args.per_theme)
            log(f"   → {len(books)} Collected books URLs")
            
            if args.dry_run:
                for t, u in books:
                    log(f"      {u}   |   {t[:70]}")
                continue
            
            
            cfg["out"].mkdir(parents=True, exist_ok=True)
            kept = 0
            for title_page, book_url in books:
                if kept >= args.per_theme:
                    break
                try:
                    info = find_read_links(book_url)
                    title = info["title"] or title_page
                    author = info["author"]
                    chapters = info["chapters"]
                    
                    if not chapters: 
                        log(f"   ⊘ {title[:50]} — No chapters found")
                        global_failed += 1
                        continue
                    
                    # Scrape each chapter and concatenate the text
                    parts = []
                    chapter_failed = False
                    for c_url in chapters:
                        c_text = scrape_chapter_text(c_url)
                        if not c_text:
                            chapter_failed = True
                            break
                        parts.append(c_text)
                    
                    if chapter_failed:
                        log(f"   ⊘ {title[:50]} — Incomplete chapters, skipped")
                        global_failed += 1
                        continue
                    
                    text = "\n".join(parts).strip()
                    if len(text) < 500:
                        log(f"   ⊘ {title[:50]} — Too short ({len(text)} chars)")
                        global_failed += 1
                        continue
                    
                    record = {
                        "id":         f"{theme_key}_{kept:03d}_{slugify(title)}",
                        "title":      title,
                        "author":     author,
                        "theme":      theme_key,
                        "url":        book_url,
                        "n_chapters": len(chapters),
                        "text":       text,
                        "student_id": "student_4",
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    
                    kept += 1
                    global_done += 1
                    elapsed = time.time() - t0
                    rate = global_done / elapsed if elapsed > 0 else 0
                    eta = (total_target - global_done) / rate if rate > 0 else 0
                    log(f"   ✓ [{global_done:02d}/{total_target}] "
                        f"[{kept:02d}/{args.per_theme}] "
                        f"{progress_bar(global_done, total_target)} "
                        f"{title[:45]:<45} ({len(chapters)} chapters, {len(text)} chars) "
                        f"| {fmt_secs(elapsed)} elapsed, ETA {fmt_secs(eta)}")
                except Exception as e:
                    global_failed += 1
                    log(f"   ✗ {book_url} : {e}")
            log(f"   → theme {theme_key} : {kept}/{args.per_theme} books collected")
            
            
    elapsed = time.time() - t0
    log(f"\n=== Finished ===")
    log(f"  Books          : {global_done}/{total_target}")
    log(f"  Failed          : {global_failed}")
    log(f"  Total Time     : {fmt_secs(elapsed)}")
    log(f"  JSONL           : {out}")
    log.close()
    if global_done < total_target:
        sys.exit(1)

                        
  
if __name__ == "__main__":
    main()