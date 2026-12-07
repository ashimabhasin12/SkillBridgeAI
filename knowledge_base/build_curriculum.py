
import sqlite3
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "skillbridge.db"

courses = [
    (
        "COMP 1130",
        "Computer Programming I",
        "Introduction to computer programming",
        "Java, Programming, Variables, Functions, Problem Solving"
    ),
    (
        "COMP 1230",
        "Computer Programming II",
        "Further programming concepts",
        "Object-Oriented Programming, Classes, Debugging"
    ),
    (
        "COMP 2130",
        "Introduction to Computer Systems",
        "Computer architecture and system fundamentals",
        "Computer Architecture, Computer Systems"
    ),
    (
        "COMP 2230",
        "Data Structure, Algorithm Analysis and Design",
        "Data structures and computational algorithms",
        "Data Structures, Algorithms, Complexity Analysis"
    ),
    (
        "COMP 2160",
        "Mobile-I",
        "Mobile application development",
        "Mobile Development, Application Programming"
    ),
    (
        "COMP 2680",
        "Website Design and Development",
        "Fundamentals of website development",
        "HTML, CSS, JavaScript, Web Design"
    ),
    (
        "COMP 2210",
        "Programming Methods",
        "Software programming methodologies",
        "Programming, Debugging, Software Development"
    ),
    (
        "COMP 2920",
        "Software Architecture and Design",
        "Software structure and architectural principles",
        "Software Architecture, Design Patterns, UML"
    ),
    (
        "COMP 3260",
        "Computer Network Security",
        "Security principles and network protection",
        "Network Security, Cryptography, Access Control"
    ),
    (
        "COMP 3270",
        "Computer Networks",
        "Computer networking fundamentals",
        "TCP/IP, Network Protocols, Networking"
    ),
    (
        "COMP 3410",
        "Operating Systems",
        "Operating system principles and resource management",
        "Operating Systems, Process Management, Memory Management"
    ),
    (
        "COMP 3450",
        "Human Computer Interaction Design",
        "Human-centered interaction and interface design",
        "UI Design, UX Design, Usability, Prototyping"
    ),
    (
        "COMP 3540",
        "Advanced Web Design and Programming",
        "Advanced web application development",
        "Web Development, JavaScript, Web Applications"
    ),
    (
        "COMP 3610",
        "Database Systems",
        "Database design and management",
        "SQL, Database Design, Relational Databases"
    ),
    (
        "COMP 3710",
        "Artificial Intelligence",
        "Artificial intelligence methods and applications",
        "Artificial Intelligence, Search Algorithms, Reasoning"
    ),
    (
        "COMP 3520",
        "Software Engineering",
        "Software engineering processes and methodologies",
        "Software Engineering, Software Testing, Requirements Analysis, Teamwork"
    ),
    (
        "COMP 4621",
        "Web-Based Information Systems",
        "Data-driven web information systems",
        "Node.js, MongoDB, AJAX, JavaScript, XML, AngularJS"
    ),
    (
        "COMP 4910",
        "Computer Science Project",
        "Supervised computing science capstone project",
        "Project Management, Research, Software Development, Documentation"
    ),
    (
        "COMP 4931",
        "Professional and Ethical Issues in Computing Science",
        "Professional responsibilities and computing ethics",
        "Professional Ethics, Privacy, Professional Responsibility"
    )
]

df = pd.DataFrame(
    courses,
    columns=[
        "course_code",
        "course_name",
        "description",
        "competencies"
    ]
)

df["university"] = "Thompson Rivers University"

df["mapping_status"] = "provisional"

df["source"] = "https://www.tru.ca/programs/courses.html?letter=C"

output = ROOT / "knowledge_base" / "tru_curriculum.csv"

df.to_csv(output, index=False)

conn = sqlite3.connect(DB_PATH)

conn.executemany("""
    INSERT INTO university_courses (
        course_code,
        course_name,
        description,
        competencies
    )
    VALUES (?, ?, ?, ?)

    ON CONFLICT(course_code) DO UPDATE SET
        course_name = excluded.course_name,
        description = excluded.description,
        competencies = excluded.competencies
""", courses)

conn.commit()

count = conn.execute(
    "SELECT COUNT(*) FROM university_courses"
).fetchone()[0]

conn.close()

print("=" * 50)
print("TRU KNOWLEDGE BASE CREATED")
print("=" * 50)

print("Courses available:", count)
print("Curriculum dataset:", output)
print("Database updated successfully.")
