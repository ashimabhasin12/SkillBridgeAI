\# SkillBridgeAI — Research Reproducibility



\## 1. Research Environment



\- Python

\- FastAPI

\- SQLite

\- Sentence Transformers

\- Scikit-learn

\- PyTorch

\- Pandas and NumPy

\- Ollama



\## 2. Knowledge Sources and Datasets



\- ESCO occupational and competency taxonomy

\- Canadian OaSIS occupational database

\- SkillSpan dataset

\- ESCO Skill Extraction Benchmark

\- Web Developer Job Advertisement Dataset

\- Student Skill Gap Analysis Dataset

\- Thompson Rivers University course outlines

\- CareerCorpus résumé dataset



Datasets must be obtained from their original sources according to applicable licensing and privacy requirements.



\## 3. Experimental Framework



| Experiment | Evaluation |

|---|---|

| 1 | Competency detection |

| 2 | Supervised semantic competency ranking |

| 3 | Curriculum and industry alignment |

| 4 | Student competency mapping |

| 5 | Recommendation consistency |

| 6 | System functionality |

| 7 | CareerCorpus résumé evidence analysis |

| 8 | Comparative LLM evaluation |

| 9 | Retrieval-augmented generation ablation |



Versioned experimental scripts are maintained in the `experiments/` directory.



\## 4. Language Models



\- Qwen3 4B

\- Llama 3.2 3B

\- Gemma 3 4B



Four configurations were evaluated:



\- Baseline

\- ESCO

\- OaSIS

\- Combined ESCO and OaSIS



The exploratory evaluation includes 17 scenarios and 204 completed generations.



\## 5. Evaluation Metrics



\- Precision

\- Recall

\- F1-score

\- Accuracy@1

\- Recall@K

\- Mean Reciprocal Rank

\- Competency coverage

\- Demand-weighted coverage

\- Generation latency

\- Citation identifier validity

\- Recommendation consistency



\## 6. Experimental Outputs



Experimental results, prediction records, summary statistics and evaluation evidence are maintained in the results directory, subject to data redistribution restrictions.



Earlier experimental versions are retained for comparison and methodological transparency.



\## 7. Research Limitations



Competency matching does not establish individual proficiency. Occupational mappings require independent validation. Automated structural checks do not establish educational effectiveness.



LLM citation identifier validity does not establish factual grounding. Independent recommendation-quality evaluation remains necessary.



\## 8. Research Integrity



Authentication credentials, private student records, restricted datasets and local environment files must not be committed.



Experimental findings should be interpreted within the documented dataset, model and evaluation scope.

