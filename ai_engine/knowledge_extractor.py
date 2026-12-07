
import sqlite3
import re
import unicodedata
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"


def normalize(text):
    return unicodedata.normalize(
        "NFKC", str(text)
    ).casefold().strip()


class KnowledgeExtractor:

    def __init__(self):

        self.aliases = {}

        with sqlite3.connect(DB_PATH) as conn:

            rows = conn.execute("""
                SELECT conceptUri,
                       preferredLabel,
                       altLabels
                FROM esco_skills
            """).fetchall()

        for uri, label, alternatives in rows:

            if not label:
                continue

            names = [label]

            if alternatives:
                names.extend(
                    alternatives.splitlines()
                )

            for name in names:

                name = normalize(name)

                if len(name) < 3:
                    continue

                self.aliases.setdefault(
                    name, {}
                )[uri] = label

        print(
            "ESCO skill aliases loaded:",
            len(self.aliases)
        )

        # Supplementary technical vocabulary
        # Not every technology has its own ESCO concept.

        self.technical_skills = [
            "Python", "Java", "JavaScript",
            "TypeScript", "HTML", "CSS",
            "SQL", "MongoDB", "Node.js",
            "React", "Angular", "Vue.js",
            "FastAPI", "Flask", "Django",
            "PHP", "MySQL", "PostgreSQL",
            "SQLite", "Docker", "Kubernetes",
            "Git", "GitHub", "REST API",
            "AJAX", "XML", "JSON",
            "Machine Learning",
            "Artificial Intelligence",
            "Software Testing",
            "Software Development",
            "Network Security",
            "Database Design",
            "Data Structures",
            "Algorithms",
            "Cloud Computing",
            "Web Development"
        ]

        self.patterns = {}

        for alias in self.aliases:

            self.patterns[alias] = re.compile(
                r"(?<!\w)" +
                re.escape(alias) +
                r"(?!\w)"
            )


    def extract(self, text):

        text = normalize(text)
        results = {}

        # ESCO preferred labels and aliases

        for alias, pattern in self.patterns.items():

            if not pattern.search(text):
                continue

            concepts = self.aliases[alias]

            for uri, label in concepts.items():

                results[uri] = {
                    "skill": label,
                    "skill_uri": uri,
                    "matched_text": alias,
                    "source": "ESCO",
                    "ambiguous": len(concepts) > 1
                }

        # Supplementary technology matching

        detected = {
            normalize(item["matched_text"])
            for item in results.values()
        }

        for skill in self.technical_skills:

            alias = normalize(skill)

            pattern = (
                r"(?<!\w)" +
                re.escape(alias) +
                r"(?!\w)"
            )

            if re.search(pattern, text):

                if alias not in detected:

                    results["technical:" + alias] = {
                        "skill": skill,
                        "skill_uri": None,
                        "matched_text": alias,
                        "source": "Technical vocabulary",
                        "ambiguous": False
                    }

        return sorted(
            results.values(),
            key=lambda item: item["skill"].lower()
        )


if __name__ == "__main__":

    extractor = KnowledgeExtractor()

    sample_resume = """
    Computing Science student with experience
    in Python programming, JavaScript, HTML,
    CSS, SQL and database design.

    Developed web applications using Node.js
    and MongoDB.

    Experience in software testing,
    network security and software development.
    """

    results = extractor.extract(sample_resume)

    print("\nKNOWLEDGE-AWARE EXTRACTION")
    print("=" * 50)

    for item in results:

        print(
            item["skill"],
            "| Source:",
            item["source"],
            "| Matched:",
            item["matched_text"]
        )

    print("\nTotal candidate skills:", len(results))

    print("\nKNOWLEDGE EXTRACTION COMPLETE")
