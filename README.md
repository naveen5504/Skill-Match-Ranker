# SkillMatch Ranker

## 1. Project Overview

This repository implements a **CPU-only, network-free candidate ranking system** for the Redrob AI Hackathon. Given a pool of 100,000 candidates, the engine streams candidate data, applies multi-component scoring heuristics, filters out malicious trap profiles, and generates a ranked top-100 CSV with distinct, high-quality reasoning.

**The job description (JD) target:** *Senior AI Engineer (Founding Team)* at Redrob AI — a Series A, AI-native talent intelligence platform. Core requirements include:
- Production experience with **embeddings-based retrieval** (FAISS, Milvus, Pinecone, Weaviate, Qdrant, OpenSearch, etc.)
- **Hybrid/dense search** + vector database infrastructure
- **Evaluation framework** design (NDCG, MRR, MAP, A/B testing)
- Strong Python coding and shipping experience
- 5–9 years experience, product-company background preferred

**Trap mitigation built directly into the engine:**

| Target Trap | Mitigation Strategy |
|---|---|
| **Keyword Stuffers** | 3-layer trust engine (endorsements × duration × platform assessments) |
| **Title-hopping Mismatches** | Coherence gating: non-technical titles discounted by up to 88% |
| **Behavioral Ghosts** | Active login, response rates, and completion rates act as availability gates |
| **Consulting-only CVs** | Recency/duration-weighted history penalizes pure-services firms (TCS, Infosys, etc.) |
| **Honeypot Profiles** | 5 rule-based sanity checks skip impossible candidate records entirely |

---

## 2. Repository Structure

```
SkillMatch2.0/
├── rank.py                      ← Main ranking engine script (contains all scoring logic)
├── README.md                    ← Project documentation
├── requirements.txt             ← dependencies
└── Resources/
    ├── candidates.jsonl         ← Full candidate pool dataset (100,000 candidates, 487 MB)
    └── validate_submission.py   ← Submission format validation script
```

---

## 3. Quick Start & Setup

**Requirements:** Python 3.10+

```bash
# 1. Install project dependencies
pip install -r requirements.txt

# 2. Run the ranking script against the dataset
python rank.py --candidates ./Resources/candidates.jsonl --out ./submission.csv

# 3. Validate the generated output
python ./Resources/validate_submission.py ./submission.csv
```

---

## 4. Reproduce the Submission

To reproduce the submission, use the single-command CLI interface:

```bash
python rank.py --candidates ./Resources/candidates.jsonl --out ./submission.csv
```

**Features & Performance:**
- **Zero Pre-computation/Pre-training:** Runs end-to-end dynamically.
- **Efficient Memory Footprint:** Streams candidate records line-by-line using standard JSON libraries. Operates in $O(1)$ memory.
- **Fast Execution:** Scores and ranks all 100,000 profiles in **~3 to 4 minutes** on a standard CPU.
- **No Network / GPU Required:** Operates fully offline to adhere to Stage 3 sandboxed compute environments.

To adjust the output rank count (default is `100` as specified by the rules):
```bash
python rank.py --candidates ./Resources/candidates.jsonl --out ./submission.csv --top 100
```

---

## 5. Architecture & Methodology

Candidate scores are computed in the range $[0, 1]$ across six distinct components, then modified by soft filters and availability multipliers.

```
Final Score = clamp(Base Score × Avail Multiplier × Location Multiplier × Salary Multiplier × Work Mode Multiplier, 0.0, 1.0)
```

### 5.1 Scoring Components

The base score is weighted as follows:

| Component | Weight | Target Signal |
|---|---|---|
| **Skills** | 33% | Multi-keyword relevance with 3-layer anti-stuffing validation |
| **Title / Trajectory** | 22% | Current title match + duration-weighted career trajectory |
| **Career Descriptions** | 18% | NLP frequency scan of job history text (targets real-world deployment terms) |
| **Experience Fit** | 10% | Optimal years of experience profile curve (peak at 5–9 years) |
| **Education Quality** | 5% | Academic tier rating + CS/STEM program bonuses |
| **Behavioral Signals** | 12% | Weighted sum of all 23 platform interaction signals |

---

### 5.2 Anti-Keyword-Stuffing System (3 Layers)

Candidates who copy-paste skill lists without real work experience are detected and demoted using a three-tier defense system:

1. **Skill Trust Multiplier:** A listed skill's weight is scaled by active endorsements and usage duration:
   $$\text{Trust} = 0.5 \times \text{sigmoid}(\text{endorsements} - 3, k=0.5) + 0.5 \times \text{sigmoid}(\text{duration} - 6, k=0.25) + \text{Assessment Score Bonus}$$
   *(A skill listed as "expert" with 0 endorsements and 0 months is scaled down to $\approx 0.06$ weight).*

2. **Career-Evidence Gate:** The engine scans the text of the candidate's career history. If a must-have skill keyword is claimed but never mentioned in their actual role descriptions, its score is cut in half.

3. **Title-Coherence Gate:** If the candidate's current title is classified as a red-flag role (e.g. Marketing Manager, Accountant, HR Manager), their entire skill score is scaled by **0.12**.

---

### 5.3 Honeypot Detection Heuristics

The dataset embeds subtly impossible profiles (honeypots). The engine detects and ignores these candidates entirely to prevent disqualification (rules permit $< 10\%$ honeypots in the top 100):

- **Timeline Contradiction:** Stated years of experience exceeds their current company's age by more than 15 years.
- **Expert Stuffing:** Candidate claims "expert" proficiency in 5 or more skills with 0 months of usage.
- **Ghost Profile:** Candidate claims $>10$ years of experience but has 0 profile views, 0 search appearances, and registered $< 60$ days ago.
- **Skill Density Check:** More than 30 technical skills listed with $< 2$ years of total experience.
- **Duration Mismatch:** Sum of career history durations exceeds stated years of experience by more than 2.5×.

---

### 5.4 Behavioral Signal Scoring (23 Signals)

Interaction signals from `redrob_signals` are assessed individually. The availability/response metrics act as a second-pass **multiplicative availability gate**:

$$\text{Avail Multiplier} = 0.60 + (0.40 \times \text{Behavioral Score})$$

This limits inactive profiles from ranking high, even with a strong skills match. Key signals include:
- **`open_to_work_flag` (20%):** Immediate availability signal.
- **`last_active_date` (18%):** Recency curve (decays to 0 if inactive over 270 days).
- **`recruiter_response_rate` (15%)** & **`interview_completion_rate` (10%)**: Reliability indicators.
- **`notice_period_days` (8%):** Peak score at $\le 30$ days; steep penalty for $\ge 90$ days.

---

### 5.5 Reasoning Builder

To pass Stage 4 manual review, the script builds a non-templated reasoning sentence dynamically for each candidate using only verified facts from their JSON profile:
- Incorporates specific names, titles, and exact companies.
- Highlights technical skills where the candidate has verified platform assessments.
- Honestly notes deficiencies (e.g., long notice periods, inactive status, low response rates).
- Adapts the tone based on rank (positive highlights for top picks, neutral explanations of gaps for lower ranks).

---

## 6. Evaluation Metrics

Submissions are scored using a composite of ranking quality metrics:
$$\text{Final Composite} = 0.50 \times \text{NDCG@10} + 0.30 \times \text{NDCG@50} + 0.15 \times \text{MAP} + 0.05 \times \text{P@10}$$

- **Top-Heavy Focus:** Because NDCG@10 represents 50% of the score, our system prioritizes precision at the absolute top of the deck.
- **Tiebreaking:** P@5 $\rightarrow$ P@10 $\rightarrow$ Earlier submission timestamp.

---

## 7. Compute Constraints

The engine conforms strictly to the hackathon's Stage 3 sandboxed execution parameters:

| Constraint | Limit | Our Usage |
|---|---|---|
| **Runtime** | $\le 5$ minutes | ~3–4 minutes for 100K profiles |
| **Memory** | $\le 16$ GB RAM | $O(1)$ streaming memory footprint |
| **Compute** | CPU Only | Standard Python math (no GPUs) |
| **Network** | Off | Fully offline scoring (no API calls) |
| **Disk** | $\le 5$ GB | Writes only the final 10 KB CSV file |

---

## 8. Validate Your Submission

Before uploading, always run the validation script located in the `Resources/` folder to check compliance with the server auto-validator formatting rules:

```bash
python ./Resources/validate_submission.py ./submission.csv
```

The script verifies:
- Exactly 100 data rows (excluding the header).
- Valid header matching `candidate_id,rank,score,reasoning`.
- Ranks 1 through 100 used exactly once.
- Scores are monotonically non-increasing as rank increases.
- Correct candidate ID formatting (`CAND_XXXXXXX`).

---

## 9. Dependencies

Standard libraries are utilized. Only one dependency is specified in `requirements.txt` for progress feedback:

- `tqdm` (progress bar rendering; ranker falls back gracefully to a built-in output loop if unavailable)

---

## 10. AI Tools Declaration

In accordance with the hackathon's transparency guidelines:
- **Gemini / Antigravity** was used for formatting structures, optimization brainstorms, and documentation cleanups.
- Core scoring logic, anti-stuffing rules, and honeypot checks were manually designed and engineered. All computations run locally on-device.
