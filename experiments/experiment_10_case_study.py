"""Illustrative case study: re-run the original intermediate web developer scenario.
Does not alter prior experiment results. Run from the SkillBridgeAI project.
"""
import csv
import json
import sqlite3
import sys
from pathlib import Path
from contextlib import closing

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ai_engine.gap_analyzer_v2 import GapAnalyzerV2
from ai_engine.recommender_v2 import RecommendationEngineV2

PROFILE = {
    'id': 'SYN-WEB-001', 'synthetic': True,
    'career': 'web developer',
    'resume': 'HTML, CSS, JavaScript, SQL, Node.js, MongoDB, Git',
    'courses': ['COMP 2680', 'COMP 3610', 'COMP 4621'],
    'weekly_hours': 10,
}

def main():
    db = ROOT / 'database' / 'skillbridge.db'
    if not db.is_file():
        raise FileNotFoundError(db)
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute('SELECT conceptUri FROM esco_occupations WHERE LOWER(preferredLabel)=LOWER(?)', (PROFILE['career'],)).fetchall()
    if len(rows) != 1:
        raise RuntimeError(f'Expected one occupation, found {len(rows)}')
    report = GapAnalyzerV2().analyze(resume_text=PROFILE['resume'], occupation_uri=rows[0][0], course_codes=PROFILE['courses'], use_semantic=True)
    engine = RecommendationEngineV2()
    result = engine.generate(report)
    recommendations = result['recommendations']
    roadmap = engine.create_roadmap(recommendations, hours_per_week=PROFILE['weekly_hours'])
    groups = ['matched_skills', 'academic_only_skills', 'pending_verification', 'missing_skills']
    ids = [item['skill_uri'] for group in groups for item in report[group]]
    expected = {item['skill_uri'] for group in groups[1:] for item in report[group]}
    actual = [item['skill_uri'] for item in recommendations]
    checks = {
        'classification_complete': len(ids) == len(set(ids)) == report['total_required_skills'],
        'recommendations_cover_gaps': set(actual) == expected and len(actual) == len(set(actual)),
        'weekly_hours_respected': all(w['total_hours'] <= PROFILE['weekly_hours'] for w in roadmap['weeks']),
        'hours_reconciled': sum(x['estimated_hours'] for x in recommendations) == roadmap['total_estimated_hours'],
    }
    fields = ['total_required_skills', 'matched_count', 'academic_only_count', 'pending_verification_count', 'missing_count', 'resume_match_score', 'combined_coverage_score', 'candidate_inclusive_coverage', 'unresolved_courses']
    summary = {k: report[k] for k in fields}
    summary.update(recommendations=len(recommendations), estimated_hours=roadmap['total_estimated_hours'], weeks=roadmap['total_weeks'], checks=checks)
    out = ROOT / 'results' / 'case_study_web_developer'
    out.mkdir(parents=True, exist_ok=True)
    payload = {'profile': PROFILE, 'summary': summary, 'analysis': report, 'recommendation_output': result, 'roadmap': roadmap}
    (out / 'case_study_full.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    (out / 'case_study_summary.json').write_text(json.dumps(summary, indent=2, default=str), encoding='utf-8')
    with (out / 'competency_evidence.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['group','skill','skill_uri','importance','evidence_json'])
        writer.writeheader()
        for group in groups:
            for item in report[group]:
                writer.writerow({'group': group, 'skill': item['skill'], 'skill_uri': item['skill_uri'], 'importance': item['importance'], 'evidence_json': json.dumps(item, ensure_ascii=False, default=str)})
    print(json.dumps(summary, indent=2, default=str))
    print('Saved to:', out)
    if not all(checks.values()):
        raise RuntimeError('One or more consistency checks failed; inspect saved outputs.')

if __name__ == '__main__':
    main()
