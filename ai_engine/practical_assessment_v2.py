
import re
import sqlite3
import time


class PracticalAssessmentV2:

    VERSION = "2.0"

    TASKS = {
        "python": {
            "title": "Python data processing",
            "instructions": (
                "Given the list [12, 5, 18, 3, 20], "
                "write the resulting list after filtering "
                "values greater than 10 and doubling them. "
                "Separate the values with commas."
            ),
            "type": "output_prediction",
            "max_score": 100
        },

        "sql": {
            "title": "SQL query construction",
            "instructions": (
                "Write a SELECT query that returns name "
                "from the students table for students "
                "whose score is at least 80."
            ),
            "type": "query_construction",
            "max_score": 100
        },

        "html": {
            "title": "Semantic HTML structure",
            "instructions": (
                "Which semantic HTML element represents "
                "the main content of a webpage?"
            ),
            "type": "concept_application",
            "max_score": 100
        },

        "javascript": {
            "title": "JavaScript array processing",
            "instructions": (
                "Given [2, 4, 6], provide the resulting "
                "array after map(x => x * 3). "
                "Separate values with commas."
            ),
            "type": "output_prediction",
            "max_score": 100
        },

        "git": {
            "title": "Git branch management",
            "instructions": (
                "Write a single Git command to create "
                "and switch to a branch named feature."
            ),
            "type": "command_construction",
            "max_score": 100
        }
    }

    def get_tasks(self):

        return [
            {"skill": skill, **task}
            for skill, task in self.TASKS.items()
        ]

    def normalize(self, answer):

        return re.sub(
            r"\s+", " ", answer.strip()
        ).casefold()

    def parse_numbers(self, answer):

        text = answer.strip()

        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]

        if not re.fullmatch(
            r"\s*-?\d+(?:\s*,\s*-?\d+)*\s*",
            text
        ):
            return None

        return [
            int(value.strip())
            for value in text.split(",")
        ]

    def evaluate_sql(self, answer):

        query = answer.strip().rstrip(";").strip()

        # Restrict execution to a single SELECT query.
        if not re.match(
            r"^SELECT\b", query, re.IGNORECASE
        ):
            return False

        if ";" in query:
            return False

        datasets = [
            [
                ("Alice", 90),
                ("Bob", 75),
                ("Carol", 80),
                ("David", 60)
            ],
            [
                ("Emma", 79),
                ("Frank", 80),
                ("Grace", 100),
                ("Henry", 81)
            ]
        ]

        for rows in datasets:

            conn = sqlite3.connect(":memory:")

            try:

                conn.execute("""
                    CREATE TABLE students (
                        name TEXT,
                        score INTEGER
                    )
                """)

                conn.executemany(
                    "INSERT INTO students VALUES (?, ?)",
                    rows
                )

                conn.execute("PRAGMA query_only = ON")

                # Limit SQLite operations.
                def progress_limit():

                    return 1

                conn.set_progress_handler(
                    progress_limit, 10000
                )

                expected = sorted(
                    (name,)
                    for name, score in rows
                    if score >= 80
                )

                actual = sorted(
                    conn.execute(query).fetchmany(100)
                )

                if actual != expected:
                    return False

            except (
                sqlite3.Error,
                TypeError,
                ValueError
            ):

                return False

            finally:

                conn.close()

        return True

    def evaluate(self, skill, answer):

        started = time.perf_counter()

        skill = self.normalize(skill)

        if skill not in self.TASKS:
            raise ValueError("Unsupported competency.")

        if not isinstance(answer, str):
            raise ValueError("Answer must be text.")

        if len(answer) > 1000:
            raise ValueError("Answer is too long.")

        normalized = self.normalize(answer)

        if skill == "python":

            passed = (
                self.parse_numbers(answer)
                == [24, 36, 40]
            )

        elif skill == "javascript":

            passed = (
                self.parse_numbers(answer)
                == [6, 12, 18]
            )

        elif skill == "sql":

            passed = self.evaluate_sql(answer)

        elif skill == "html":

            passed = normalized in {
                "main", "<main>", "<main></main>"
            }

        elif skill == "git":

            passed = normalized in {
                "git switch -c feature",
                "git checkout -b feature"
            }

        score = 100 if passed else 0

        return {
            "engine_version": self.VERSION,
            "skill": skill,
            "assessment_title":
                self.TASKS[skill]["title"],
            "assessment_type":
                self.TASKS[skill]["type"],
            "score": score,
            "passed": passed,
            "evaluation_method":
                "Deterministic evaluation",
            "evidence_status": (
                "Task-level assessment passed"
                if passed
                else "Task-level assessment not passed"
            ),
            "feedback": (
                "Your answer meets the task criteria."
                if passed
                else "Review the competency and try again."
            ),
            "execution_time": round(
                time.perf_counter() - started, 4
            ),
            "limitations": [
                "One task does not establish proficiency.",
                "Assessment difficulty is not calibrated.",
                "Repeated attempts may reflect memorization."
            ]
        }


if __name__ == "__main__":

    engine = PracticalAssessmentV2()

    tests = [
        ("python", "24, 36, 40", True),
        ("python", "12, 18, 20", False),

        (
            "sql",
            "SELECT name FROM students WHERE score >= 80",
            True
        ),
        (
            "sql",
            "SELECT name FROM students",
            False
        ),

        ("html", "<main>", True),
        ("html", "<footer>", False),

        ("javascript", "6, 12, 18", True),
        ("javascript", "2, 4, 6", False),

        ("git", "git switch -c feature", True),
        ("git", "git status", False)
    ]

    passed_tests = 0

    print("=" * 60)
    print("SKILLBRIDGEAI PRACTICAL ASSESSMENT V2")
    print("=" * 60)

    for skill, answer, expected in tests:

        result = engine.evaluate(skill, answer)

        success = result["passed"] == expected

        passed_tests += int(success)

        print(
            skill,
            "| Expected:", expected,
            "| Actual:", result["passed"],
            "|", "PASS" if success else "FAIL"
        )

    print(
        "\nTests passed:",
        passed_tests, "/", len(tests)
    )

    assert passed_tests == len(tests)

    print("ASSESSMENT ENGINE V2 TEST COMPLETE")
