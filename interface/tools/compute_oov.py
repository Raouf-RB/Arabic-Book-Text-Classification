"""Calcule le taux OOV de chaque étudiant dont le fichier prétraité est présent en local.

À lancer par un étudiant qui possède ses données (elles ne sont pas sur GitHub) :
    python interface/tools/compute_oov.py            # tous les étudiants trouvés
    python interface/tools/compute_oov.py 4          # seulement l'étudiant 4
Écrit interface/oov_snapshots/student_N.json (à commiter dans le dépôt de l'interface pour que les autres le voient).
Lecture seule sur les données de l'étudiant : rien n'y est modifié.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import REPOS  # noqa: E402
from utils import oov  # noqa: E402


def main(only: list[int]):
    oov.SNAPSHOT_DIR.mkdir(exist_ok=True)
    for s in (only or [1, 2, 3, 4]):
        f = REPOS[s] / oov.PROCESSED[s]
        if not f.exists():
            print(f"S{s} : fichier absent ({f})")
            continue
        res = oov.compute_from_file(f)
        if not res:
            print(f"S{s} : pas de livres train/test exploitables")
            continue
        json.dump(res, open(oov.SNAPSHOT_DIR / f"student_{s}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"S{s} : vocabulaire {res['vocabulary_size']:,} ; OOV tokens {res['oov_token_rate']:.2%} ; "
              f"moyenne par livre {res['oov_doc_mean']:.2%}")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
