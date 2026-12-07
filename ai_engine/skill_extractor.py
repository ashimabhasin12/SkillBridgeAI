
import sqlite3
import re
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


class SkillExtractor:

    def __init__(self):

        print("Loading ESCO knowledge base...")

        with sqlite3.connect(DB_PATH) as conn:

            self.skills = pd.read_sql_query(
                """
                SELECT conceptUri, preferredLabel, altLabels
                FROM esco_skills
                """,
                conn
            )

        self.skills = self.skills.dropna(
            subset=["preferredLabel"]
        ).reset_index(drop=True)

        self.skills["altLabels"] = (
            self.skills["altLabels"].fillna("")
        )

        self.labels = (
            self.skills["preferredLabel"].tolist()
        )

        self.documents = (
            self.skills["preferredLabel"] + " " +
            self.skills["altLabels"]
        ).tolist()

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w+#.-]*"
        )

        self.skill_vectors = (
            self.vectorizer.fit_transform(
                self.documents
            )
        )

        print(
            f"Loaded {len(self.skills)} ESCO competencies"
        )

        print("AI extraction engine initialized.")


    # Method 1: Traditional keyword matching

    def keyword_extract(self, text):

        results = []

        for _, row in self.skills.iterrows():

            label = row["preferredLabel"]

            if len(label.strip()) < 3:
                continue

            pattern = (
                r"(?<!\w)" +
                re.escape(label) +
                r"(?!\w)"
            )

            if re.search(
                pattern,
                text,
                flags=re.IGNORECASE
            ):

                results.append({
                    "skill": label,
                    "skill_uri": row["conceptUri"],
                    "method": "keyword",
                    "score": 1.0
                })

        return results


    # Method 2: TF-IDF text similarity

    def similarity_extract(
        self,
        text,
        threshold=0.35,
        top_n=20
    ):

        text_vector = self.vectorizer.transform(
            [text]
        )

        similarities = cosine_similarity(
            text_vector,
            self.skill_vectors
        ).flatten()

        indices = similarities.argsort()[::-1]

        results = []

        for index in indices[:top_n]:

            score = float(similarities[index])

            if score < threshold:
                continue

            row = self.skills.iloc[index]

            results.append({
                "skill": row["preferredLabel"],
                "skill_uri": row["conceptUri"],
                "method": "tfidf",
                "score": round(score, 4)
            })

        return results


    # Combine candidate skills from both methods

    def extract_skills(self, text):

        keyword_results = self.keyword_extract(text)

        similarity_results = (
            self.similarity_extract(text)
        )

        combined = {}

        for result in (
            keyword_results + similarity_results
        ):

            key = result["skill_uri"]

            if key not in combined:

                combined[key] = result

            elif (
                result["score"] >
                combined[key]["score"]
            ):

                combined[key] = result

        return sorted(
            combined.values(),
            key=lambda item: item["score"],
            reverse=True
        )


# Test the extraction engine

if __name__ == "__main__":

    extractor = SkillExtractor()

    sample_resume = """
    Computing Science student with experience
    in Python programming, JavaScript, HTML,
    CSS, SQL and database design.

    Developed web applications using Node.js
    and MongoDB.

    Experience in software testing,
    network security and software development.
    """

    print("\nSAMPLE RESUME")
    print(sample_resume)

    print("\nKEYWORD MATCHING RESULTS")
    print("-" * 50)

    for skill in extractor.keyword_extract(
        sample_resume
    ):
        print(skill["skill"])

    print("\nTF-IDF SIMILARITY RESULTS")
    print("-" * 50)

    for skill in extractor.similarity_extract(
        sample_resume
    ):
        print(
            skill["skill"],
            "| Score:",
            skill["score"]
        )

    print("\nCOMBINED EXTRACTION RESULTS")
    print("-" * 50)

    results = extractor.extract_skills(
        sample_resume
    )

    for skill in results:
        print(
            skill["skill"],
            "| Method:",
            skill["method"],
            "| Score:",
            skill["score"]
        )

    print("\nTotal candidate skills:", len(results))

    print("\nSKILL EXTRACTION TEST COMPLETE")
