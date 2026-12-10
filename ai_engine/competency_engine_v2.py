
import re
import time
import sqlite3
import unicodedata

from pathlib import Path
from contextlib import closing
from collections import defaultdict

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class CompetencyEngineV2:

    VERSION = "2.0"

    EQUIVALENTS = [
        ("JavaScript", "JS",
         "JavaScript programming"),
        ("Python", "Python programming",
         "Python programming language"),
        ("Java", "Java programming",
         "Java programming language"),
        ("HTML", "Hypertext Markup Language"),
        ("CSS", "Cascading Style Sheets"),
        ("SQL", "Structured Query Language"),
        ("Git", "Git version control"),
        ("React", "React.js", "ReactJS"),
        ("Node.js", "NodeJS"),
        ("AWS", "Amazon Web Services"),
        ("Azure", "Microsoft Azure"),
        ("Machine Learning", "ML"),
        ("Artificial Intelligence", "AI"),
        ("API", "Application Programming Interface"),
        ("REST API", "RESTful API"),
        ("PostgreSQL", "Postgres")
    ]

    def __init__(self, db_path=DB_PATH):

        self.db_path = Path(db_path)
        self.model = None

        if not self.db_path.exists():
            raise FileNotFoundError(self.db_path)

        self.alias_map = {}

        for group in self.EQUIVALENTS:

            canonical = self.normalize(group[0])

            for alias in group:

                self.alias_map[
                    self.normalize(alias)
                ] = canonical

    @staticmethod
    def normalize(text):

        text = unicodedata.normalize(
            "NFKC", str(text or "")
        ).casefold()

        return re.sub(r"\s+", " ", text).strip()

    def canonical(self, text):

        value = self.normalize(text)

        return self.alias_map.get(
            value, value
        )

    def get_required_skills(self, occupation_uri):

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            conn.row_factory = sqlite3.Row

            rows = conn.execute("""
                SELECT
                    s.conceptUri AS skill_uri,
                    s.preferredLabel AS skill,
                    s.altLabels AS aliases,
                    s.description,
                    r.relationType AS importance
                FROM occupation_skill_relations r
                JOIN esco_skills s
                ON r.skillUri = s.conceptUri
                WHERE r.occupationUri = ?
                ORDER BY s.preferredLabel
            """, (occupation_uri,)).fetchall()

        unique = {}

        for row in rows:

            item = dict(row)
            uri = item["skill_uri"]

            if (
                uri not in unique
                or item["importance"] == "essential"
            ):
                unique[uri] = item

        return list(unique.values())

    def split_evidence(self, text):

        return [
            item.strip()
            for item in re.split(
                r"[\n,;]+|(?<=[!?])\s+|(?<=\.)\s+",
                str(text or "")
            )
            if item.strip()
        ]

    def get_alias_index(self, required_skills):

        index = defaultdict(set)

        for item in required_skills:

            names = [item["skill"]]

            names.extend(
                str(
                    item.get("aliases") or ""
                ).splitlines()
            )

            for name in names:

                canonical = self.canonical(name)

                if len(canonical) >= 2:

                    index[canonical].add(
                        item["skill_uri"]
                    )

        return index

    def get_global_alias_index(self):

        index = defaultdict(set)

        with closing(
            sqlite3.connect(self.db_path)
        ) as conn:

            rows = conn.execute("""
                SELECT conceptUri,
                       preferredLabel,
                       altLabels
                FROM esco_skills
            """).fetchall()

        for uri, label, aliases in rows:

            names = [label]

            names.extend(
                str(aliases or "").splitlines()
            )

            for name in names:

                key = self.canonical(name)

                if len(key) >= 2:
                    index[key].add(uri)

        return index

    def load_model(self):

        if self.model is None:

            from sentence_transformers import (
                SentenceTransformer
            )

            self.model = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2",
                device="cpu"
            )

        return self.model

    def match(
        self,
        text,
        occupation_uri,
        use_semantic=True,
        threshold=0.65,
        margin=0.05,
        evidence_source="Self-reported"
    ):

        started = time.perf_counter()

        required = self.get_required_skills(
            occupation_uri
        )

        if not required:

            raise ValueError(
                "No occupational competencies found."
            )

        required_map = {
            item["skill_uri"]: item
            for item in required
        }

        aliases = self.get_alias_index(required)
        global_aliases = self.get_global_alias_index()

        phrases = self.split_evidence(text)

        direct = {}
        ambiguous = []
        semantic_candidates = []
        unmatched = []

        pending = []

        for phrase in phrases:

            normalized = self.canonical(phrase)

            matches = aliases.get(
                normalized, set()
            )

            global_matches = global_aliases.get(
                normalized, set()
            )

            # Do not interpret explicit negation as
            # positive competency evidence.
            negated = re.search(
                r"\b(no|not|never|without|lack|lacking)\b",
                normalized
            )

            if negated:

                unmatched.append({
                    "evidence": phrase,
                    "reason": "Negated or uncertain evidence"
                })

                continue

            if len(matches) == 1 and len(global_matches) == 1:

                uri = next(iter(matches))

                direct[uri] = {
                    **required_map[uri],
                    "evidence": phrase,
                    "evidence_source": evidence_source,
                    "method": "Normalized exact alias",
                    "semantic_similarity": None
                }

            elif len(matches) > 1 or (
                matches and len(global_matches) > 1
            ):

                ambiguous.append({
                    "evidence": phrase,
                    "candidate_uris": sorted(matches),
                    "global_candidate_uris":
                        sorted(global_matches)
                })

            else:

                pending.append(phrase)

        if use_semantic and pending:

            model = self.load_model()

            documents = [
                item["skill"] + ": " +
                str(item.get("description") or "")
                for item in required
            ]

            document_vectors = model.encode(
                documents,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            phrase_vectors = model.encode(
                pending,
                normalize_embeddings=True,
                show_progress_bar=False
            )

            similarities = (
                np.asarray(phrase_vectors)
                @ np.asarray(document_vectors).T
            )

            for phrase, scores in zip(
                pending, similarities
            ):

                ranking = np.argsort(scores)[::-1]

                best_index = int(ranking[0])
                best_score = float(scores[best_index])

                second_score = (
                    float(scores[ranking[1]])
                    if len(ranking) > 1
                    else None
                )

                separation = (
                    best_score - second_score
                    if second_score is not None
                    else None
                )

                if (
                    best_score >= threshold
                    and (
                        separation is None
                        or separation >= margin
                    )
                ):

                    item = required[best_index]

                    semantic_candidates.append({
                        **item,
                        "evidence": phrase,
                        "evidence_source": evidence_source,
                        "method": "Occupation-specific MiniLM",
                        "semantic_similarity":
                            round(best_score, 4),
                        "score_margin": (
                            round(separation, 4)
                            if separation is not None
                            else None
                        ),
                        "status": "Requires human verification"
                    })

                else:

                    unmatched.append({
                        "evidence": phrase,
                        "best_similarity":
                            round(best_score, 4),
                        "reason":
                            "Low or ambiguous semantic similarity"
                    })

        else:

            unmatched.extend(
                {
                    "evidence": phrase,
                    "reason": "No direct alias match"
                }
                for phrase in pending
            )

        return {
            "engine_version": self.VERSION,
            "occupation_uri": occupation_uri,
            "total_required_skills": len(required),
            "required_skills": required,
            "direct_matches": list(direct.values()),
            "semantic_candidates": semantic_candidates,
            "ambiguous_matches": ambiguous,
            "unmatched_evidence": unmatched,
            "semantic_threshold": threshold,
            "semantic_margin": margin,
            "execution_time": round(
                time.perf_counter() - started, 4
            )
        }


if __name__ == "__main__":

    engine = CompetencyEngineV2()

    print("=" * 60)
    print("SKILLBRIDGEAI COMPETENCY ENGINE V2")
    print("=" * 60)

    tests = [
        ("JS", "JavaScript", True),
        ("Python programming", "Python", True),
        ("CSS", "Cascading Style Sheets", True),
        ("React.js", "React", True),
        ("AWS", "Amazon Web Services", True),
        ("Java", "JavaScript", False),
        ("SQL", "MySQL", False),
        ("Git", "GitHub", False),
        ("API", "REST API", False)
    ]

    passed = 0

    for first, second, expected in tests:

        actual = (
            engine.canonical(first)
            == engine.canonical(second)
        )

        success = actual == expected

        passed += int(success)

        print(
            first, "|", second, "|",
            "PASS" if success else "FAIL"
        )

    print("\nTests passed:", passed, "/", len(tests))

    assert passed == len(tests)

    print("COMPETENCY ENGINE NORMALIZATION TEST COMPLETE")
