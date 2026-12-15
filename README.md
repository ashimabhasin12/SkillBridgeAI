
# SkillBridge AI

### AI-Driven Academic and Industry Competency Gap Analysis

## Overview

SkillBridge AI is a full-stack research application designed
to identify potential gaps between academic knowledge
and industry-required competencies.

The system integrates natural language processing,
semantic embeddings, structured knowledge bases,
hybrid artificial intelligence, large language models
and Retrieval-Augmented Generation (RAG).

## Research Question

Can artificial intelligence identify and help bridge
the gap between knowledge acquired through university
education and competencies required by employers?

## Objectives

- Extract competencies from student profiles and resumes.
- Map academic knowledge to standardized occupational skills.
- Identify potential academic-industry competency gaps.
- Generate personalized learning recommendations.
- Compare traditional, semantic and hybrid AI approaches.
- Evaluate three LLMs with and without RAG.
- Investigate factual grounding and recommendation quality.

## Key Features

### Student Dashboard

- User registration and authentication
- Resume uploading and text extraction
- University course selection
- Career and occupation selection
- AI-powered competency gap analysis
- Personalized learning roadmaps
- Competency assessments
- Saved reports and analysis history

### University Dashboard

- Academic curriculum analysis
- Occupational competency alignment
- Potential curriculum gap identification

### Employer Dashboard

- Historical job advertisement analysis
- Industry competency demand
- Academic-industry comparison

### AI Career Assistant

- Career guidance
- Personalized learning recommendations
- AI tutoring
- Practical learning exercises
- Interview preparation
- Three-LLM model selection
- RAG-enabled recommendations
- Retrieved knowledge preview
- Canadian occupational evidence retrieval

### Research Dashboard

- Experimental results
- Model performance comparisons
- Research statistics
- CSV exports

## AI Models and Methods

### Competency Detection and Matching

1. Keyword Matching
2. TF-IDF
3. Knowledge-based Matching
4. all-MiniLM-L6-v2
5. SkillBridge Hybrid AI

### Generative Language Models

| Model | Ollama Identifier |
|-------|-------------------|
| Qwen3 4B Instruct | qwen3:4b-instruct-2507-q4_K_M |
| Llama 3.2 3B | llama3.2:3b |
| Gemma 3 4B | gemma3:4b |

Generative models run locally through Ollama.

## Knowledge Sources and Datasets

| Dataset | Purpose |
|---------|---------|
| ESCO v1.2.1 | Standardized occupational competencies |
| Canadian OaSIS 2025 | Canadian occupational skills and requirements |
| Web Developer Dataset | Historical employer competency demand |
| Student Skill Gap Dataset | Self-reported student competency analysis |
| TRU Curriculum | Provisional academic competency mappings |
| SkillSpan | Competency detection evaluation |
| Skill Extraction Benchmark | Standardized competency matching |

Canadian OaSIS retrieval has been implemented as an
extended application configuration. Its effectiveness
requires separate validation.

## System Architecture

    Student Profile / Resume / Academic Courses
                       |
                       v
           Competency Extraction Engine
                       |
                       v
             MiniLM + Knowledge Matching
                       |
                       v
              Hybrid SkillBridge AI
                       |
                       v
                Skill Gap Analysis
                       |
                       v
             Knowledge Retrieval (RAG)
                       |
        --------------------------------
        |              |               |
       ESCO        Curriculum      Employer Data
                       |
                 Canadian OaSIS
              (Extended Configuration)
                       |
        --------------------------------
        |              |               |
       Qwen          Llama           Gemma
        --------------------------------
                       |
                       v
          Personalized Recommendations
                       |
                       v
             Student Learning Roadmap

## Technology Stack

### Frontend

- HTML5
- CSS3
- JavaScript

### Backend

- Python
- FastAPI
- Uvicorn
- JWT authentication

### Database

- SQLite

### Artificial Intelligence

- Scikit-learn
- PyTorch
- Sentence Transformers
- MiniLM
- Semantic similarity
- Knowledge-based matching
- Hybrid AI
- Ollama
- Qwen
- Llama
- Gemma
- Retrieval-Augmented Generation

### Research and Visualization

- Pandas
- NumPy
- Matplotlib

## Experimental Evaluation

| Experiment | Research objective | Results |
|---|---|---|
| 1 | Competency detection | Hybrid skill detection evaluation |
| 2 | Semantic competency ranking | 48.47% Accuracy@1; 76.18% Recall@5 |
| 3 | Curriculum alignment | 45.90% competency coverage; 68.51% demand-weighted coverage |
| 4 | ESCO and OaSIS competency mapping | 500 student profiles evaluated |
| 5 | Recommendation consistency | 184/184 automated checks passed |
| 6 | System functionality | 51/51 tests passed |
| 7 | CareerCorpus résumé analysis | 302 records evaluated |
| 8 | Comparative LLM evaluation | Three locally hosted models evaluated |
| 9 | RAG ablation analysis | 204/204 generations completed |

## Extended Research Contributions

- Supervised competency reranking.
- Integration of European ESCO and Canadian OaSIS occupational knowledge.
- Academic curriculum and historical employer demand alignment.
- Résumé analysis using CareerCorpus.
- Comparative evaluation of Qwen3, Llama 3.2 and Gemma 3.
- Baseline, ESCO, OaSIS and combined RAG configurations.
- Citation identifier auditing and computational performance analysis.

## Latest Research Findings

- Full résumé evidence increased the number of records with mapped competencies from 272 to 298 out of 302.
- The expanded curriculum analysis identified evidence for 28 of 61 industry competencies.
- All 204 LLM generation requests completed successfully.
- The expanded citation audit detected recognizable source identifiers in 85.62% of RAG responses.
- All 14 recommendation test scenarios passed automated structural validation.

## Research Status

The experimental framework has been implemented and evaluated. Full recommendation-quality scoring, independent occupational mapping validation and educational effectiveness evaluation remain pending.

Competency coverage represents available matching evidence rather than demonstrated proficiency. Citation identifier validity does not establish factual correctness.
## Verified Results

### Experiment 1: SkillSpan Detection

Evaluation dataset: 3,569 samples.

| Model | Precision | Recall | F1 | Accuracy |
|-------|-----------|--------|----|----------|
| Keyword | 54.52% | 21.05% | 30.37% | 73.66% |
| TF-IDF | 32.54% | 16.84% | 22.19% | 67.78% |
| Knowledge | 55.32% | 42.20% | 47.87% | 74.92% |
| MiniLM | 45.23% | 13.14% | 20.37% | 71.95% |
| Hybrid AI | 51.53% | 50.00% | 50.76% | 73.52% |

The hybrid approach achieved the highest recall
and F1-score among the evaluated methods.

Knowledge matching achieved the highest precision
and accuracy.

### Experiment 6: Backend Functionality

- Executed API tests: 33
- Passed: 33
- Failed: 0
- Test pass rate: 100%
- Mean response time: 2.467 seconds
- Median response time: 0.112 seconds

These results apply to the tested API scenarios,
before the extended Canadian RAG integration.

### LLM Evaluation

The initial pilot successfully generated responses
for all six model and RAG configurations.

The full comparative evaluation and manual
quality assessment must be finalized before
reporting comparative quality conclusions.

## Project Structure

    SkillBridgeAI/
    |
    |-- ai_engine/
    |-- backend/
    |-- database/
    |-- datasets/
    |-- experiments/
    |-- frontend/
    |-- knowledge_base/
    |-- research/
    |-- results/
    |-- README.md
    |-- requirements.txt
    |-- .gitignore

## Installation

Clone the repository and create a virtual environment:

    python -m venv .venv

Activate on Windows:

    .venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements.txt

Install Ollama from its official website.

Download the required models:

    ollama pull qwen3:4b-instruct-2507-q4_K_M
    ollama pull llama3.2:3b
    ollama pull gemma3:4b

Generate a private JWT secret:

    python -c "import secrets; print(secrets.token_hex(32))"

Create a .env file containing:

    JWT_SECRET=your_generated_secret

Never publish the actual secret.

## Dataset Preparation

Download the required datasets from their original
sources and review their usage licenses.

Run the initialization scripts for a fresh installation:

    python datasets/preprocess.py
    python database/init_db.py
    python knowledge_base/build_curriculum.py

Do not rerun database initialization against an
existing research database without a backup.

## Running the Application

    python -m uvicorn backend.main:app

Open the student dashboard:

    http://127.0.0.1:8000/app

### Application Pages

| Page | Route |
|------|-------|
| Student Dashboard | /app |
| AI Career Assistant | /assistant |
| University Dashboard | /university |
| Employer Dashboard | /employer |
| Competency Assessments | /assessments |
| Research Dashboard | /research |
| API Documentation | /docs |

## Running Experiments

### Competency Detection

    python experiments/experiment_1.py --limit 0

### Semantic Matching

    python experiments/experiment_2.py

### Curriculum Alignment

    python experiments/experiment_3.py

### Student Competency Coverage

    python experiments/experiment_4.py

### Recommendation Evaluation

    python experiments/experiment_5.py

### System Functionality

Start the backend before running:

    python experiments/experiment_6.py

### LLM Comparison

    python experiments/experiment_llm.py --limit 10

### Reference Evidence

    python experiments/build_reference_evidence.py

### LLM Evaluation

Complete the manual evaluation sheets before
calculating recommendation quality scores.

    python experiments/evaluate_llms.py

### Research Graphs

    python experiments/generate_graphs.py

### Result Verification

    python experiments/verify_results.py

## Research Contributions

- Comparative evaluation of five competency
  detection and matching methods.

- Integration of semantic embeddings with
  structured occupational knowledge.

- Academic and industry competency alignment.

- Personalized competency gap recommendations.

- Three-model comparative LLM evaluation
  with and without knowledge grounding.

- Integration of Canadian and European
  occupational knowledge frameworks.

- Full-stack research prototype combining
  AI analysis and competency development tools.

## Research Limitations

- Self-reported knowledge is not verified proficiency.
- Academic curriculum mappings require validation.
- Historical job advertisements do not establish
  universal or current employer requirements.
- Occupational mappings may use proxy occupations.
- LLM responses may contain unsupported claims.
- Local hardware influences execution time.
- Recommendation consistency does not demonstrate
  actual student learning improvement.
- Independent evaluation is required to establish
  recommendation quality and educational impact.
- The extended Canadian RAG configuration requires
  separate experimental validation.

## Privacy and Responsible AI

The application uses local language model inference.

Private databases, authentication secrets,
individual student information and restricted
datasets must not be published.

SkillBridge AI provides decision-support guidance,
not employment guarantees or formal competency
certification.

## Future Work

- Expanded occupational coverage
- Improved curriculum verification
- Larger independent benchmark evaluations
- Expert-reviewed learning recommendations
- Longitudinal student learning studies
- Improved semantic retrieval
- Production deployment and scalability testing

## Author

Ashima Bhasin

Bachelor of Computing Science

Thompson Rivers University

## Project Status

Research prototype under experimental evaluation.

## Research Manuscript

**Title:** SkillBridgeAI: Linking Computing Curriculum
Evidence to Industry Competencies

**Authors:** Ashima Bhasin and Sukhchandan

Department of Computing Science,
Thompson Rivers University, Canada.

## End-to-End Case Study

Run the synthetic web developer case study:

python experiments/experiment_10_case_study.py

## Supplementary Materials

Supplementary research materials are prepared under
research/supplementary/:

- Supplementary A: Curriculum course inventory
- Supplementary B: 12-case mapping audit
- Supplementary C: Paired benchmark predictions

The framework measures documented competency evidence,
not individual proficiency or employment readiness.

