# Proposed manuscript revisions — SkillBridgeAI

## Curriculum comparison and sensitivity analysis
The curriculum analysis compared two representations of the same 18 computing course outlines: learning outcomes alone and learning outcomes combined with descriptions and topics. The set of 61 industry competencies and their job-advertisement frequency weights were held fixed. A competency was counted once if at least one included course field provided a match. Demand-weighted coverage was calculated as the sum of the advertisement-frequency weights of matched competencies divided by the sum of the weights of all 61 competencies, multiplied by 100. Because an advertisement may mention multiple competencies, this metric is not the percentage of advertisements covered.

To examine sensitivity to matching rules, the original V4 results were compared with case-insensitive literal competency-label matching bounded by non-word characters, excluding aliases and semantic inference. The original V4 pipeline incorporates existing V3 extraction rules and a narrow equivalent-phrase audit; related expressions alone are not added by V4.

| Matching rule | Outcomes only (count; weighted %) | Full text (count; weighted %) | Weighted difference (percentage points) |
|---|---:|---:|---:|
| Original V4 | 13/61; 38.34 | 23/61; 67.17 | 28.83 |
| Exact label only | 9/61; 20.37 | 21/61; 62.52 | 42.15 |

Including descriptions and topics increased measured demand-weighted coverage under both matching rules. The magnitude varied with the rule, suggesting that the representation of curriculum evidence and the extraction method both influence measured alignment. These are documentary coverage measures, not direct measures of student competence or curriculum quality.

## Evidence audit (draft; do not describe as completed independent validation)
Twelve purposively selected examples comprise four clear matches, four borderline cases and four unmatched competencies. The first author confirmed the four clear matches. Eight additional examples received AI-assisted evidence assessments; these are not independent faculty or author judgments. The audit records course fields, excerpts, system decisions and assessment provenance. The Web Development and Scrum examples illustrate the distinction between equivalent activities and merely related terminology (Figure X). Network security as evidence for cybersecurity and SQLite as course-level evidence for SQL remain scope-dependent and were flagged as uncertain. For unmatched competencies, absence of queried evidence in the available course records does not establish absence from actual instruction.

## Figure caption
Figure X. Illustrative course-evidence mapping for an equivalent activity phrase (Web Development) and a related but non-equivalent phrase (Scrum). Decisions shown reflect the original V4 matching rule; exact-label evidence is distinguished from equivalent-phrase support.

## Limitations
The study uses extracted course-outline records, including records marked for review, rather than independent observations of teaching or assessed student mastery. The demand weights reflect the existing historical job-advertisement corpus, which is not a representative sample of all computing occupations. Literal matching can miss synonyms and can count contextually irrelevant mentions. The purposive evidence audit is illustrative rather than an estimate of precision or recall; eight assessments remain AI-assisted and should not be represented as author-validated. No causal effect of curriculum changes or learning gains is established.

## Authorship
Ashima Bhasin (first author); Sukhchandan (second author). Department of Computing Science, Thompson Rivers University, Kamloops, BC, Canada. Final contribution statements require agreement of both authors. Disclose AI assistance as required by the target journal.
