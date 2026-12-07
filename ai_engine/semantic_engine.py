
import sqlite3
import numpy as np
import pandas as pd
import re

from pathlib import Path
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent.parent

DB_PATH = ROOT / "database" / "skillbridge.db"

CACHE_DIR = ROOT / "ai_engine" / "cache"

CACHE_DIR.mkdir(exist_ok=True)

EMBEDDING_FILE = CACHE_DIR / "esco_embeddings.npy"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class SemanticEngine:

    def __init__(self):

        print("Loading transformer model...")

        self.model = SentenceTransformer(
            MODEL_NAME,
            device="cpu"
        )

        print("Loading ESCO competencies...")

        with sqlite3.connect(DB_PATH) as conn:

            self.skills = pd.read_sql_query("""
                SELECT conceptUri,
                       preferredLabel,
                       description
                FROM esco_skills
                WHERE preferredLabel IS NOT NULL
                ORDER BY conceptUri
            """, conn)

        self.skills = self.skills.fillna("")

        self.documents = (
            self.skills["preferredLabel"] +
            ": " +
            self.skills["description"]
        ).tolist()

        if EMBEDDING_FILE.exists():

            print("Loading cached embeddings...")

            self.embeddings = np.load(
                EMBEDDING_FILE,
                allow_pickle=False
            )

            if self.embeddings.shape != (
                len(self.documents), 384
            ):
                self.create_embeddings()

        else:

            self.create_embeddings()

        print("Semantic AI engine ready.")


    def create_embeddings(self):

        print("Generating ESCO embeddings...")

        self.embeddings = self.model.encode(
            self.documents,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        np.save(
            EMBEDDING_FILE,
            self.embeddings
        )

        print("Embeddings saved successfully.")


    def split_text(self, text):

        phrases = re.split(
            r"[\n,;]+|(?<=[.!?])\s+",
            text
        )

        return [
            phrase.strip()
            for phrase in phrases
            if len(phrase.strip()) >= 5
        ]


    def match_phrase(
        self,
        phrase,
        top_k=5,
        threshold=0.55
    ):

        vector = self.model.encode(
            [phrase],
            normalize_embeddings=True
        )[0]

        similarities = self.embeddings @ vector

        indices = np.argsort(
            similarities
        )[::-1][:top_k]

        results = []

        for index in indices:

            score = float(similarities[index])

            if score < threshold:
                continue

            row = self.skills.iloc[index]

            results.append({
                "skill": row["preferredLabel"],
                "skill_uri": row["conceptUri"],
                "description": row["description"],
                "matched_phrase": phrase,
                "similarity": round(score, 4),
                "method": "MiniLM"
            })

        return results


    def extract(
        self,
        text,
        threshold=0.55,
        top_k=3
    ):

        phrases = self.split_text(text)

        combined = {}

        for phrase in phrases:

            matches = self.match_phrase(
                phrase,
                top_k=top_k,
                threshold=threshold
            )

            for item in matches:

                uri = item["skill_uri"]

                if (
                    uri not in combined
                    or item["similarity"] >
                    combined[uri]["similarity"]
                ):

                    combined[uri] = item

        return sorted(
            combined.values(),
            key=lambda item: item["similarity"],
            reverse=True
        )


if __name__ == "__main__":

    engine = SemanticEngine()

    test_phrases = [
        "Built interactive websites",
        "Created relational database tables",
        "Developed secure login systems",
        "Created backend endpoints",
        "Worked with other developers",
        "Identified and fixed software bugs"
    ]

    print("\nSEMANTIC MATCHING TEST")
    print("=" * 60)

    for phrase in test_phrases:

        print("\nInput:", phrase)

        matches = engine.match_phrase(
            phrase,
            top_k=3,
            threshold=0.40
        )

        for match in matches:

            print(
                match["skill"],
                "| Similarity:",
                match["similarity"]
            )

    print("\nSEMANTIC AI TEST COMPLETE")
