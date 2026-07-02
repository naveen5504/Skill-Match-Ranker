#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  SkillMatch Ranker  —  India.runs × Redrob AI Hackathon                    ║
║  Job: Senior AI Engineer (Founding Team) @ Redrob AI, Pune/Noida           ║
║  Dataset: 100,000 candidates (JSONL)                                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Evaluation (from submission_spec):                                         ║
║    Final = 0.50×NDCG@10 + 0.30×NDCG@50 + 0.15×MAP + 0.05×P@10           ║
║  → Top-10 quality is paramount. Top-50 also matters.                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Key anti-traps (explicitly called out in job_description.docx):            ║
║    1. Keyword stuffers — skill name match ≠ real skill                      ║
║    2. Title/career mismatch — "Marketing Manager" with AI keywords ≠ fit   ║
║    3. Behavioral ghosts — perfect profile, never logs in/responds           ║
║    4. Consulting-only backgrounds (TCS/Infosys/Wipro/Accenture, etc.)       ║
║    5. Honeypots — impossible profiles (8yr exp at 3yr company, etc.)        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Local CLI Usage:                                                            ║
║    python rank.py \                                                          ║
║        --candidates ./candidates.jsonl \                                     ║
║        --out        ./submission.csv                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path
# Try to reconfigure stdout/stderr to UTF-8 to prevent cp1252 UnicodeEncodeErrors on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ── tqdm shim (Colab has it; fallback for bare environments) ─────────────────
try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False
    class tqdm:                        # type: ignore[no-redef]
        def __init__(self, iterable=None, **kw):
            self._it = iterable or []
            self._desc = kw.get("desc", "")
            self._n = 0
        def __iter__(self):
            for item in self._it:
                self._n += 1
                if self._n % 10_000 == 0:
                    print(f"  {self._desc}: {self._n:,} …", flush=True)
                yield item
        def __enter__(self): return self
        def __exit__(self, *_): pass
        def set_postfix_str(self, *_): pass


# ════════════════════════════════════════════════════════════════════════════
#  § 1  JOB DESCRIPTION CONFIG
#  Source: job_description.docx  —  "Senior AI Engineer, Founding Team"
#  Redrob AI, Series A, Pune/Noida, Hybrid, 5–9 yrs (ideally 6–8 yrs)
# ════════════════════════════════════════════════════════════════════════════

# ── 1a. Must-have skills (from JD's "Things you absolutely need") ────────────
MUST_HAVE_SKILLS: list[str] = [
    # Embeddings & retrieval  ←  explicitly required in JD
    "embeddings", "vector database", "vector search", "semantic search",
    "dense retrieval", "sparse retrieval", "hybrid retrieval", "hybrid search",
    "information retrieval",
    # Specific vector DBs / search infra  ←  JD lists these by name
    "faiss", "milvus", "pinecone", "weaviate", "qdrant",
    "opensearch", "elasticsearch",
    # Sentence-level models
    "sentence transformers", "sentence-transformers", "bge", "e5",
    "openai embeddings",
    # Keyword search
    "bm25",
    # Ranking / relevance
    "ranking", "learning to rank", "reranking", "re-ranking",
    "ndcg", "mrr", "mean average precision", "information retrieval",
    "recommendation system", "recommender system",
    # RAG / LLM integration
    "retrieval augmented generation", "rag",
    "large language models", "llm", "llms",
    "fine-tuning", "lora", "qlora", "peft",
    "transformers", "hugging face", "huggingface",
    "bert", "gpt", "t5",
    # Core NLP / ML
    "natural language processing", "nlp",
    "machine learning", "deep learning",
    "text classification", "text ranking", "text retrieval",
    # Evaluation  ←  JD explicitly asks for eval-framework experience
    "evaluation framework", "offline evaluation", "a/b testing",
    "experimentation", "online evaluation",
    # ML training / inference
    "xgboost", "lightgbm", "scikit-learn", "sklearn",
    "pytorch", "tensorflow", "keras",
    # Python & infrastructure
    "python",
    "mlops", "model deployment", "model serving", "inference optimization",
    "feature engineering", "feature store",
    # Data / Scale
    "sql", "spark", "distributed systems", "kafka",
    "data pipeline", "etl",
]

# ── 1b. Nice-to-have skills (from JD's "Things we'd like you to have") ───────
NICE_TO_HAVE_SKILLS: list[str] = [
    "open source", "open-source", "github",
    "research", "paper", "publication", "conference",
    "hr tech", "hr-tech", "recruiting tech", "talent intelligence",
    "marketplace", "saas", "b2b",
    "docker", "kubernetes", "fastapi", "flask", "ray",
    "redis", "celery",
    "aws", "gcp", "azure", "cloud",
    "computer vision", "speech recognition",
    "data science", "statistics", "probability",
    "api", "rest api", "graphql",
    "ci/cd", "devops",
]

# ── 1c. Title signals ─────────────────────────────────────────────────────────
TARGET_TITLES: list[str] = [
    # Exact matches  → score 1.0
    "ai engineer", "senior ai engineer", "staff ai engineer",
    "ml engineer", "machine learning engineer", "senior ml engineer",
    "staff ml engineer", "principal ml engineer",
    "applied scientist", "applied ml scientist",
    "research engineer", "ai research engineer",
    "data scientist", "senior data scientist", "lead data scientist",
    "nlp engineer", "senior nlp engineer",
    "search engineer", "relevance engineer", "ranking engineer",
    "information retrieval engineer",
    "recommendation engineer", "recommendations engineer",
    "founding engineer", "founding ml engineer",
    "backend engineer",   # ← JD specifically mentions backend as related
]

RELATED_TITLES: list[str] = [
    # Partial matches  → score 0.5
    "software engineer", "software developer",
    "data engineer", "ml platform engineer",
    "principal engineer", "tech lead", "engineering lead",
    "full stack engineer", "full-stack engineer",
    "ai researcher", "research scientist",
    "computer scientist",
]

# Titles that are near-disqualifiers per JD ("not what we need")
RED_FLAG_TITLES: list[str] = [
    "marketing", "sales executive", "sales manager",
    "accountant", "finance",
    "hr manager", "human resource", "recruiter",
    "graphic designer", "ui designer", "ux designer",
    "content writer", "content creator", "copywriter",
    "civil engineer", "mechanical engineer", "structural engineer",
    "electrical engineer",
    "customer support", "customer service",
    "operations manager", "operations executive",
    "project manager",
    "business analyst", "business development",
    "product manager",           # not engineering
    "supply chain", "logistics",
]

# ── 1d. Companies  ────────────────────────────────────────────────────────────
# JD explicitly says "we've had bad fit experiences" with pure-services firms.
PURE_SERVICES_COMPANIES: list[str] = [
    "tcs", "tata consultancy", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "tech mahindra",
    "mphasis", "hexaware", "ltimindtree", "l&t infotech",
    "persistent", "zensar", "mastech",
]

# ── 1e. Experience parameters ─────────────────────────────────────────────────
EXP_IDEAL_MIN: float = 5.0    # JD: 5-9 yrs; "ideal" 6-8
EXP_IDEAL_MAX: float = 9.0
EXP_HARD_MIN:  float = 3.0    # JD: "consider outside band if other signals strong"
EXP_HARD_MAX:  float = 16.0

# ── 1f. Location ──────────────────────────────────────────────────────────────
PREFERRED_LOCATIONS: list[str] = [
    "pune", "noida", "hyderabad", "mumbai", "delhi", "ncr", "gurgaon",
    "gurugram", "bengaluru", "bangalore", "chennai",
]

# ── 1g. Notice period ─────────────────────────────────────────────────────────
PREFERRED_NOTICE_DAYS: int = 30   # JD: "sub-30 preferred, buy-out up to 30"
MAX_NOTICE_DAYS:       int = 90   # 30+ "still in scope but bar is higher"
HARD_MAX_NOTICE_DAYS:  int = 180  # max possible in schema

# ── 1h. Salary ────────────────────────────────────────────────────────────────
SALARY_BUDGET_LPA: float = 50.0  # generous; penalise only extreme outliers

# ── 1i. Work mode ─────────────────────────────────────────────────────────────
PREFERRED_WORK_MODES: list[str] = ["hybrid", "flexible", "remote"]


# ════════════════════════════════════════════════════════════════════════════
#  § 2  CONSTANTS
# ════════════════════════════════════════════════════════════════════════════

PROFICIENCY_W: dict[str, float] = {
    "beginner":     0.15,
    "intermediate": 0.45,
    "advanced":     0.78,
    "expert":       1.00,
}

EDU_TIER_W: dict[str, float] = {
    "tier_1":  1.00,
    "tier_2":  0.75,
    "tier_3":  0.48,
    "tier_4":  0.25,
    "unknown": 0.35,
}

STEM_KEYWORDS: frozenset[str] = frozenset([
    "computer science", "computer engineering", "electrical engineering",
    "information technology", "mathematics", "statistics",
    "data science", "artificial intelligence", "machine learning",
    "physics", "computational", "software engineering",
    "electronics", "instrumentation",
])

# Scoring weights  →  NDCG@10 is 50% of final eval so we must be conservative
# at the very top.  Skill quality and career trajectory are highest signal.
W: dict[str, float] = {
    "skills":   0.33,   # verified skill relevance (anti-stuffed)
    "title":    0.22,   # current title + career trajectory
    "career":   0.18,   # text in job descriptions (catches hidden AI exp)
    "exp":      0.10,   # years of experience fit
    "education":0.05,   # tier + STEM field
    "signals":  0.12,   # all 23 behavioral signals
}
assert abs(sum(W.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"

# Today's date (used for recency calculations)
_TODAY: date = date.today()


# ════════════════════════════════════════════════════════════════════════════
#  § 3  UTILITIES
# ════════════════════════════════════════════════════════════════════════════

def _n(text: Any) -> str:
    """Lowercase + strip for fast substring matching."""
    return str(text).lower().strip() if text else ""


def _days_since(date_str: str | None) -> float:
    """Days between a 'YYYY-MM-DD' string and today. Returns 9999 on error."""
    try:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        return float((_TODAY - d).days)
    except Exception:
        return 9999.0


def _sigmoid(x: float, k: float = 1.0) -> float:
    """Standard sigmoid → (0, 1). k controls steepness."""
    return 1.0 / (1.0 + math.exp(-k * x))


def _hit(text: str, keywords: list[str]) -> bool:
    """True if any keyword is a substring of text."""
    return any(kw in text for kw in keywords)


def _count_hits(text: str, keywords: list[str]) -> int:
    """Count distinct keyword matches in text."""
    return sum(1 for kw in keywords if kw in text)


# ════════════════════════════════════════════════════════════════════════════
#  § 4  HONEYPOT DETECTION
#  Source: submission_spec.docx § 7
#  "subtly impossible profiles — 8 years of experience at a company founded
#   3 years ago; expert proficiency in 10 skills with 0 years used"
# ════════════════════════════════════════════════════════════════════════════

def is_honeypot(candidate: dict) -> bool:
    """
    Returns True if the profile shows impossible/incoherent signals.
    Honeypots are forced to relevance tier 0 → must NOT appear in top 100.
    """
    profile        = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    skills         = candidate.get("skills", [])
    sig            = candidate.get("redrob_signals", {})
    yoe            = profile.get("years_of_experience", 0) or 0

    # ── Trap 1: Experience > career timeline ──────────────────────────────────
    # "8 years of experience at a company founded 3 years ago"
    for role in career_history:
        if not role.get("is_current"):
            continue
        start = role.get("start_date", "")
        if not start:
            continue
        try:
            start_year = int(start[:4])
            role_duration_yrs = (_TODAY.year - start_year) + (_TODAY.month / 12)
            if yoe > role_duration_yrs + 15:   # blatant impossibility
                return True
        except Exception:
            pass

    # ── Trap 2: Too many "expert" skills with 0 duration ─────────────────────
    # "expert proficiency in 10 skills with 0 years used"
    zero_dur_experts = sum(
        1 for sk in skills
        if sk.get("proficiency") == "expert" and sk.get("duration_months", 0) == 0
    )
    if zero_dur_experts >= 5:
        return True

    # ── Trap 3: Profile claims huge experience but joined platform recently
    #            AND has 0 recruiter views (ghost profile)
    signup_days_ago = _days_since(sig.get("signup_date"))
    if (yoe > 10
            and signup_days_ago < 60
            and sig.get("profile_views_received_30d", 0) == 0
            and sig.get("search_appearance_30d", 0) == 0):
        return True

    # ── Trap 4: Impossible skill count vs. years of experience ───────────────
    # 30+ skills with 1 year of experience is suspicious
    if len(skills) > 30 and yoe < 2:
        return True

    # ── Trap 5: Career history duration sum far exceeds stated yoe ───────────
    total_career_months = sum(r.get("duration_months", 0) for r in career_history)
    stated_months = yoe * 12
    if stated_months > 0 and total_career_months > stated_months * 2.5:
        return True

    return False


# ════════════════════════════════════════════════════════════════════════════
#  § 5  SKILL SCORING  (anti-keyword-stuffing)
# ════════════════════════════════════════════════════════════════════════════

def score_skills(candidate: dict) -> float:
    """
    Skill relevance [0, 1] with trust multiplier to defeat keyword stuffers.

    Three-layer anti-stuffing defence:
      1. Trust multiplier per skill: blend(endorsement_signal, duration_signal)
         + Redrob assessment bonus.  Zero endorsements + zero months ≈ 0.06.
      2. Career-evidence gate: a must-have skill listed with no textual evidence
         in the career history gets its effective weight halved again.
      3. Title-coherence gate (applied in score_candidate): if title is a
         red-flag role, the entire skills score is discounted to 0.15×.
         (JD: 'Marketing Manager with AI keywords is not a fit.')
    """
    skills = candidate.get("skills", [])
    if not skills:
        return 0.0

    assessment_scores: dict[str, float] = (
        candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}) or {}
    )
    # Pre-normalise assessment keys
    assess_norm = {_n(k): v / 100.0 for k, v in assessment_scores.items()}

    # Pre-build career description text for evidence gating
    all_career_desc = " ".join(
        _n(r.get("description", "") or "") for r in candidate.get("career_history", [])
    )

    weighted_hits_must = 0.0
    weighted_hits_nice = 0.0
    max_must = 0.0
    max_nice = 0.0

    for sk in skills:
        name = _n(sk.get("name", ""))
        prof = sk.get("proficiency", "beginner")
        end  = sk.get("endorsements", 0) or 0
        dur  = sk.get("duration_months", 0) or 0

        prof_w = PROFICIENCY_W.get(prof, 0.15)

        # ── Endorsement trust: sigmoid centred at 3; k=0.5
        #    0 → 0.07,  3 → 0.50,  10 → 0.88,  20 → 0.98
        end_t = _sigmoid(end - 3, k=0.5)

        # ── Duration trust: sigmoid centred at 6 months; k=0.25
        #    0 → 0.22,  6 → 0.50,  18 → 0.82,  36 → 0.95
        dur_t = _sigmoid(dur - 6, k=0.25)

        # ── Redrob assessment bonus (0–0.25)
        assess_b = 0.0
        for akey, ascore in assess_norm.items():
            if name == akey or name in akey or akey in name:
                assess_b = ascore * 0.25
                break

        # ── Combined trust  ∈ (0,1)
        trust = min(1.0, (end_t * 0.5 + dur_t * 0.5) + assess_b)

        # ── Career-evidence gate: if skill name doesn't appear anywhere in
        #    the career descriptions, halve its effective weight (Layer 2 anti-stuffing)
        career_evidence = name in all_career_desc or any(
            word in all_career_desc for word in name.split() if len(word) > 4
        )
        evidence_mult = 1.0 if career_evidence else 0.50

        effective = prof_w * trust * evidence_mult

        # ── Keyword matching ─────────────────────────────────────────────────
        is_must = _hit(name, MUST_HAVE_SKILLS)
        is_nice = not is_must and _hit(name, NICE_TO_HAVE_SKILLS)

        if is_must:
            weighted_hits_must += effective
            max_must += prof_w   # ideal: same proficiency, perfect trust
        elif is_nice:
            weighted_hits_nice += effective * 0.35
            max_nice += prof_w * 0.35
        # else: irrelevant skill — contributes nothing

    total_possible = max(max_must + max_nice, 1e-9)
    raw = (weighted_hits_must + weighted_hits_nice) / total_possible

    # ── Also check: assessment scores for must-have skills not explicitly
    #    listed in skills[] (hidden signal)
    for akey, ascore in assess_norm.items():
        if _hit(akey, MUST_HAVE_SKILLS):
            raw += ascore * 0.05   # small extra boost

    return min(1.0, raw)


# ════════════════════════════════════════════════════════════════════════════
#  § 6  TITLE / CAREER TRAJECTORY SCORING
# ════════════════════════════════════════════════════════════════════════════

def score_title(candidate: dict) -> float:
    """
    Title relevance [0, 1] using current title + full career history.

    Recency-weighted: recent roles count more.
    Duration-weighted: longer tenures count more (anti-hopper).
    Penalises pure-services careers (TCS/Wipro/Infosys/…).

    Per JD: "if your career trajectory shows you optimising for 'Senior'→
    'Staff'→'Principal' titles by switching companies every 1.5 years,
    we're not a fit."
    """
    profile        = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    current_title  = _n(profile.get("current_title", ""))

    # ── Current title ─────────────────────────────────────────────────────────
    if _hit(current_title, RED_FLAG_TITLES):
        cur_title_score = 0.03   # near-disqualifier per JD
    elif _hit(current_title, TARGET_TITLES):
        cur_title_score = 1.0
    elif _hit(current_title, RELATED_TITLES):
        cur_title_score = 0.55
    else:
        cur_title_score = 0.1    # unknown title

    # ── Career history trajectory ─────────────────────────────────────────────
    sorted_roles = sorted(
        career_history,
        key=lambda r: r.get("start_date") or "2000-01-01",
        reverse=True,   # most recent first
    )

    traj_score   = 0.0
    traj_weight  = 0.0
    services_penalty = 0.0
    total_dur = 0
    short_tenure_count = 0   # hopper detection

    for idx, role in enumerate(sorted_roles[:8]):
        dur = max(role.get("duration_months", 1) or 1, 1)
        total_dur += dur

        # Recency weight: 1.0 for current/most-recent, decays
        recency_w  = 1.0 / (1 + idx * 0.6)
        # Duration weight: longer tenure → more signal, cap at 3 yrs
        dur_w      = min(dur / 36.0, 1.0)
        weight     = recency_w * (0.4 + 0.6 * dur_w)

        title_n    = _n(role.get("title", ""))
        company_n  = _n(role.get("company", ""))

        if _hit(title_n, RED_FLAG_TITLES):
            traj_score  += 0.02 * weight
        elif _hit(title_n, TARGET_TITLES):
            traj_score  += 1.0  * weight
        elif _hit(title_n, RELATED_TITLES):
            traj_score  += 0.55 * weight
        else:
            traj_score  += 0.10 * weight

        # Services penalty: accumulate per role  ── pure-services = weak signal
        if _hit(company_n, PURE_SERVICES_COMPANIES):
            services_penalty += weight * 0.35   # penalise but don't zero-out

        # Hopper detection: < 12 months
        if dur < 12:
            short_tenure_count += 1

        traj_weight += weight

    traj_norm = (traj_score / traj_weight) if traj_weight > 0 else 0.0
    traj_norm -= min(services_penalty / max(traj_weight, 1.0), 0.4)
    traj_norm  = max(0.0, traj_norm)

    # Hopper penalty (JD: "switching companies every 1.5 years")
    if short_tenure_count >= 3:
        traj_norm *= 0.75

    # ── Blend current title (60%) + trajectory (40%) ─────────────────────────
    blended = 0.60 * cur_title_score + 0.40 * traj_norm
    return min(1.0, max(0.0, blended))


# ════════════════════════════════════════════════════════════════════════════
#  § 7  CAREER DESCRIPTION TEXT SCORING
#  JD explicit guidance: "A Tier-5 candidate may not use the words 'RAG'
#  or 'Pinecone' in their profile, but if their career history shows they
#  built a recommendation system at a product company, they're a fit."
# ════════════════════════════════════════════════════════════════════════════

# Technical phrases in job descriptions that strongly imply AI/IR work
_STRONG_CAREER_PHRASES: list[str] = [
    "recommendation system", "recommender system",
    "search system", "search engine", "ranking system",
    "retrieval system", "relevance system",
    "embedding", "vector",
    "deployed", "production", "shipped", "launched",
    "a/b test", "experiment", "evaluation",
    "fine-tun", "pre-train",
    "model serving", "inference",
    "real users", "real traffic", "at scale",
    "end-to-end", "end to end",
    "ml platform", "ml pipeline", "data pipeline",
]

_WEAK_CAREER_PHRASES: list[str] = [
    "machine learning", "deep learning", "neural network",
    "python", "data science",
    "nlp", "natural language",
    "classification", "regression", "clustering",
    "feature engineering", "feature extraction",
]

# Career text red flags: "ai strategy advisory with limited technical depth"
_CAREER_RED_FLAGS: list[str] = [
    "slide", "powerpoint", "presentation",
    "stakeholder management",
    "process re-engineering",
    "consulting toolkit",
    "limited technical depth",
    "advisory",
    "non-technical",
]


def score_career_text(candidate: dict) -> float:
    """
    Career description text analysis [0, 1].
    Recency-weighted concatenation of role descriptions.
    """
    career_history = candidate.get("career_history", [])
    if not career_history:
        return 0.0

    sorted_roles = sorted(
        career_history,
        key=lambda r: r.get("start_date") or "2000-01-01",
        reverse=True,
    )

    # Build recency-weighted text pools
    strong_hits = 0.0
    weak_hits   = 0.0
    red_hits    = 0.0
    weight_sum  = 0.0

    for idx, role in enumerate(sorted_roles[:6]):
        desc   = _n(role.get("description", "") or "")
        if not desc:
            continue
        recency_w = 1.0 / (1 + idx * 0.5)

        sh = _count_hits(desc, _STRONG_CAREER_PHRASES)
        wh = _count_hits(desc, _WEAK_CAREER_PHRASES)
        rh = _count_hits(desc, _CAREER_RED_FLAGS)

        strong_hits += sh * recency_w
        weak_hits   += wh * recency_w
        red_hits    += rh * recency_w
        weight_sum  += recency_w

    if weight_sum == 0:
        return 0.0

    # Saturating functions: 4 strong hits → ~0.9; 8 weak hits → ~0.7
    s_score = _sigmoid(strong_hits / max(weight_sum, 1.0) - 1.5, k=0.8)
    w_score = _sigmoid(weak_hits   / max(weight_sum, 1.0) - 2.0, k=0.5) * 0.4
    r_pen   = min(red_hits / max(weight_sum, 1.0) * 0.2, 0.3)

    raw = s_score * 0.7 + w_score - r_pen

    # Bonus: also count must-have skill names in description text
    all_desc = " ".join(
        _n(r.get("description", "") or "") for r in career_history
    )
    must_in_desc = _count_hits(all_desc, MUST_HAVE_SKILLS)
    desc_kw_bonus = _sigmoid(must_in_desc - 4, k=0.4) * 0.2

    return min(1.0, max(0.0, raw + desc_kw_bonus))


# ════════════════════════════════════════════════════════════════════════════
#  § 8  EXPERIENCE SCORING
# ════════════════════════════════════════════════════════════════════════════

def score_experience(candidate: dict) -> float:
    """
    Experience fit [0, 1]. Peak at 5–9 yrs, generous taper outside.
    JD: "consider candidates outside the band if other signals are strong."
    So we don't hard-reject — just a smooth curve.
    """
    yoe = float(candidate.get("profile", {}).get("years_of_experience", 0) or 0)

    if EXP_IDEAL_MIN <= yoe <= EXP_IDEAL_MAX:
        # In ideal band — full score, small bonus for ideal midpoint
        midpoint = (EXP_IDEAL_MIN + EXP_IDEAL_MAX) / 2   # 7.0
        peak_bonus = max(0.0, 0.1 - abs(yoe - midpoint) * 0.05)
        return min(1.0, 0.95 + peak_bonus)
    elif yoe < EXP_IDEAL_MIN:
        if yoe < EXP_HARD_MIN:
            return max(0.0, yoe / EXP_HARD_MIN) * 0.40    # very junior
        span = EXP_IDEAL_MIN - EXP_HARD_MIN
        return 0.40 + 0.55 * ((yoe - EXP_HARD_MIN) / span)
    else:
        # Over-experienced — JD says still consider if signals are strong
        excess = yoe - EXP_IDEAL_MAX
        return max(0.30, 0.95 - excess * 0.06)


# ════════════════════════════════════════════════════════════════════════════
#  § 9  EDUCATION SCORING
# ════════════════════════════════════════════════════════════════════════════

def score_education(candidate: dict) -> float:
    """Education quality [0, 1]: best tier × STEM field bonus."""
    education = candidate.get("education", [])
    if not education:
        return 0.15

    best_tier  = 0.0
    has_stem   = False
    has_cs_ai  = False   # extra bonus for CS/AI specifically

    for edu in education:
        tier   = edu.get("tier", "unknown")
        field  = _n(edu.get("field_of_study", "") or "")
        t_sc   = EDU_TIER_W.get(tier, 0.35)
        best_tier = max(best_tier, t_sc)
        if any(kw in field for kw in STEM_KEYWORDS):
            has_stem = True
        if any(kw in field for kw in ["computer", "data science", "artificial intelligence", "machine learning"]):
            has_cs_ai = True

    score = best_tier
    if has_cs_ai:
        score = min(1.0, score + 0.12)
    elif has_stem:
        score = min(1.0, score + 0.06)

    return score


# ════════════════════════════════════════════════════════════════════════════
#  § 10  BEHAVIORAL SIGNALS SCORING  (all 23 from redrob_signals_doc)
#  Source: redrob_signals_doc.docx
#  Key insight from JD: "a perfect-on-paper candidate who hasn't logged in
#  for 6 months and has a 5% response rate is not actually available."
#  → Signals act as BOTH multiplier AND additive component.
# ════════════════════════════════════════════════════════════════════════════

def score_behavioral_signals(candidate: dict) -> float:
    """
    Behavioral signals score [0, 1] using all 23 Redrob signals.
    Weighted sum; each sub-signal normalised to [0,1].
    """
    sig = candidate.get("redrob_signals", {})
    if not sig:
        return 0.40   # no signals → neutral-low (suspicious absence)

    score = 0.0

    # ── Signal 4: open_to_work_flag  (weight 0.20) ────────────────────────────
    # Most direct availability signal
    otw = bool(sig.get("open_to_work_flag", False))
    score += (1.0 if otw else 0.10) * 0.20

    # ── Signal 3: last_active_date  (weight 0.18) ─────────────────────────────
    # "hasn't logged in for 6 months … not actually available"
    days_idle = _days_since(sig.get("last_active_date"))
    # 0 days → 1.0; 60 days → 0.82; 180 days → 0.33; 365 days → 0.0
    active_score = max(0.0, 1.0 - days_idle / 270.0)
    score += active_score * 0.18

    # ── Signal 7: recruiter_response_rate  (weight 0.15) ─────────────────────
    rrr = float(sig.get("recruiter_response_rate", 0.5) or 0.5)
    score += rrr * 0.15

    # ── Signal 19: interview_completion_rate  (weight 0.10) ──────────────────
    icr = float(sig.get("interview_completion_rate", 0.5) or 0.5)
    score += icr * 0.10

    # ── Signal 1: profile_completeness_score  (weight 0.07) ──────────────────
    pcs = float(sig.get("profile_completeness_score", 50) or 50) / 100.0
    score += pcs * 0.07

    # ── Signal 12: notice_period_days  (weight 0.08) ──────────────────────────
    notice = int(sig.get("notice_period_days", 60) or 60)
    if notice <= PREFERRED_NOTICE_DAYS:
        notice_score = 1.0
    elif notice <= MAX_NOTICE_DAYS:
        # Linear decay from 1.0 at 30d to 0.55 at 90d
        notice_score = 1.0 - (notice - PREFERRED_NOTICE_DAYS) / (MAX_NOTICE_DAYS - PREFERRED_NOTICE_DAYS) * 0.45
    else:
        # 90–180d: penalise more steeply; JD: "bar gets higher"
        notice_score = max(0.05, 0.55 - (notice - MAX_NOTICE_DAYS) / HARD_MAX_NOTICE_DAYS * 0.50)
    score += notice_score * 0.08

    # ── Signal 16: github_activity_score  (weight 0.07) ──────────────────────
    # Technical role → GitHub is strong signal. -1 = no GitHub (neutral)
    gh = float(sig.get("github_activity_score", -1))
    if gh >= 0:
        score += (gh / 100.0) * 0.07
    else:
        score += 0.02 * 0.07   # no GitHub → very small neutral contribution

    # ── Signal 20: offer_acceptance_rate  (weight 0.05) ─────────────────────
    # -1 = no prior offers. High acceptance = genuine job seeker
    oar = float(sig.get("offer_acceptance_rate", -1))
    if oar >= 0:
        score += oar * 0.05
    else:
        score += 0.50 * 0.05   # unknown → neutral

    # ── Signal 18: saved_by_recruiters_30d  (weight 0.04) ────────────────────
    # Market demand signal: recruiters bookmarking = high perceived quality
    saved = min(int(sig.get("saved_by_recruiters_30d", 0) or 0), 25)
    score += (saved / 25.0) * 0.04

    # ── Signal 6: applications_submitted_30d  (weight 0.03) ──────────────────
    # Active job-seeking signal (>0 = genuinely looking)
    apps = min(int(sig.get("applications_submitted_30d", 0) or 0), 15)
    score += (apps / 15.0) * 0.03

    # ── Signal 8: avg_response_time_hours  (weight 0.03) ─────────────────────
    # Lower is better. 0–24h = great, 72h+ = slow
    rth = float(sig.get("avg_response_time_hours", 48) or 48)
    rt_score = max(0.0, 1.0 - rth / 168.0)   # 168h = 1 week → 0
    score += rt_score * 0.03

    # ── Signal 17: search_appearance_30d  (weight 0.02) ─────────────────────
    # High search appearances = profile is relevant; recruiters find them
    sapp = min(int(sig.get("search_appearance_30d", 0) or 0), 200)
    score += (sapp / 200.0) * 0.02

    # ── Signal 5: profile_views_received_30d  (weight 0.02) ──────────────────
    pv = min(int(sig.get("profile_views_received_30d", 0) or 0), 50)
    score += (pv / 50.0) * 0.02

    # ── Signals 21–23: verified_email, verified_phone, linkedin  (0.02 each) ─
    # These are small trust/legitimacy signals
    if sig.get("verified_email", False): score += 0.015
    if sig.get("verified_phone", False): score += 0.010
    if sig.get("linkedin_connected", False): score += 0.008

    # ── Signal 9: skill_assessment_scores  (weight 0.03 aggregate) ───────────
    # Platform-tested skills → most trustworthy signal of actual competence
    assessments = sig.get("skill_assessment_scores", {}) or {}
    if assessments:
        relevant_scores = [
            v for k, v in assessments.items()
            if _hit(_n(k), MUST_HAVE_SKILLS)
        ]
        if relevant_scores:
            avg_relevant = sum(relevant_scores) / len(relevant_scores) / 100.0
            score += avg_relevant * 0.03

    # Total weight = 0.20+0.18+0.15+0.10+0.07+0.08+0.07+0.05+0.04+0.03+0.03+0.02+0.02+0.015+0.010+0.008+0.03
    #              ≈ 1.0  (close enough; clamp)
    return min(1.0, max(0.0, score))


# ════════════════════════════════════════════════════════════════════════════
#  § 11  SOFT MULTIPLIERS
# ════════════════════════════════════════════════════════════════════════════

def location_multiplier(candidate: dict) -> float:
    """
    Small multiplier for location fit.
    JD: Pune/Noida preferred; Hyderabad, Mumbai, Delhi NCR welcome.
    Outside India: case-by-case, no visa sponsorship.
    """
    profile = candidate.get("profile", {})
    loc     = _n(profile.get("location", "") or "")
    country = _n(profile.get("country",  "") or "")
    relocate = bool(candidate.get("redrob_signals", {}).get("willing_to_relocate", False))

    if _hit(loc, PREFERRED_LOCATIONS):
        return 1.06   # in a preferred city
    if country in ("india", "in") and relocate:
        return 1.02   # willing to relocate within India
    if country not in ("india", "in", ""):
        return 0.94   # outside India (no visa)
    return 1.00


def salary_multiplier(candidate: dict) -> float:
    """
    Penalise only extreme salary mismatches (> 2× budget).
    Most candidates are within range; this is a soft filter.
    """
    sal = (candidate.get("redrob_signals", {}) or {}).get(
        "expected_salary_range_inr_lpa", {}
    ) or {}
    sal_min = float(sal.get("min", 0) or 0)
    if sal_min > SALARY_BUDGET_LPA * 2.0:
        return 0.80
    if sal_min > SALARY_BUDGET_LPA * 1.5:
        return 0.92
    if sal_min > SALARY_BUDGET_LPA:
        return 0.97
    return 1.00


def work_mode_multiplier(candidate: dict) -> float:
    """Tiny bonus if preferred work mode aligns with JD's hybrid preference."""
    mode = _n(
        (candidate.get("redrob_signals", {}) or {}).get("preferred_work_mode", "") or ""
    )
    if mode in PREFERRED_WORK_MODES:
        return 1.02
    if mode == "onsite":
        return 0.99   # JD is hybrid but onsite is acceptable
    return 1.00


# ════════════════════════════════════════════════════════════════════════════
#  § 12  MASTER SCORE
# ════════════════════════════════════════════════════════════════════════════

def score_candidate(candidate: dict) -> tuple[float, dict[str, float], str]:
    """
    Returns (final_score ∈ [0,1], component_scores, reasoning_string).

    If the candidate is a honeypot, returns (0.0, …, "Honeypot detected").
    """
    # ── Step 0: Honeypot check ────────────────────────────────────────────────
    if is_honeypot(candidate):
        return (
            0.0,
            {"honeypot": 1.0, "skills": 0, "title": 0, "career": 0,
             "exp": 0, "education": 0, "signals": 0, "final": 0},
            "Profile contains impossible signals consistent with a honeypot.",
        )

    # ── Step 1: Component scores ──────────────────────────────────────────────
    s_skills_raw = score_skills(candidate)
    s_title      = score_title(candidate)
    s_career     = score_career_text(candidate)
    s_exp        = score_experience(candidate)
    s_edu        = score_education(candidate)
    s_signals    = score_behavioral_signals(candidate)

    # ── Step 1b: Title-coherence gate on skills (Layer 3 anti-stuffing) ───────
    # JD explicit: "A candidate who has all the AI keywords listed as skills
    # but whose title is 'Marketing Manager' is not a fit, no matter how
    # perfect their skill list looks."
    current_title_n = _n(candidate.get("profile", {}).get("current_title", ""))
    if _hit(current_title_n, RED_FLAG_TITLES):
        # Red-flag title: skills score is nearly irrelevant — could all be stuffing
        s_skills = s_skills_raw * 0.12
    elif s_title < 0.20:
        # Title is very weak (no technical match at all): moderate discount
        s_skills = s_skills_raw * 0.45
    else:
        s_skills = s_skills_raw

    # ── Step 2: Weighted sum ──────────────────────────────────────────────────
    base = (
        W["skills"]    * s_skills   +
        W["title"]     * s_title    +
        W["career"]    * s_career   +
        W["exp"]       * s_exp      +
        W["education"] * s_edu      +
        W["signals"]   * s_signals
    )

    # ── Step 3: Behavioral availability multiplier ────────────────────────────
    # JD: "a perfect-on-paper candidate who hasn't logged in for 6 months
    # and has a 5% response rate is not actually available."
    # Use signals ALSO as a multiplicative gate on availability:
    # sigmoid mapping: 0.30 signal → 0.75×, 0.50 signal → 0.90×, 0.80 signal → 1.0×
    avail_mult = 0.60 + 0.40 * s_signals   # range [0.60, 1.00]

    # ── Step 4: Soft multipliers ──────────────────────────────────────────────
    final = (base * avail_mult
             * location_multiplier(candidate)
             * salary_multiplier(candidate)
             * work_mode_multiplier(candidate))
    final = min(1.0, max(0.0, final))

    comp = {
        "skills":    round(s_skills,     4),
        "skills_raw":round(s_skills_raw, 4),
        "title":     round(s_title,      4),
        "career":    round(s_career,     4),
        "exp":       round(s_exp,        4),
        "education": round(s_edu,        4),
        "signals":   round(s_signals,    4),
        "avail_mult":round(avail_mult,   4),
        "final":     round(final,        4),
    }

    reasoning = _build_reasoning(candidate, comp)
    return final, comp, reasoning


# ════════════════════════════════════════════════════════════════════════════
#  § 13  REASONING BUILDER
#  submission_spec.docx § Stage-4 checks:
#   - Must reference specific facts from the profile
#   - Must connect to JD requirements (not generic praise)
#   - Must acknowledge gaps honestly
#   - No hallucination (only claim what's in the profile)
#   - Must vary between candidates
#   - Tone must match rank (top ranks: confident; low ranks: note concerns)
# ════════════════════════════════════════════════════════════════════════════

def _build_reasoning(candidate: dict, comp: dict[str, float]) -> str:
    profile = candidate.get("profile", {})
    sig     = candidate.get("redrob_signals", {}) or {}
    skills  = candidate.get("skills", [])
    career  = candidate.get("career_history", [])
    edu     = candidate.get("education", [])

    title     = profile.get("current_title", "Unknown")
    company   = profile.get("current_company", "")
    yoe       = profile.get("years_of_experience", 0) or 0
    loc       = profile.get("location", "")
    country   = profile.get("country", "")

    rrr       = sig.get("recruiter_response_rate", 0) or 0
    icr       = sig.get("interview_completion_rate", 0) or 0
    notice    = sig.get("notice_period_days", 60)
    otw       = sig.get("open_to_work_flag", False)
    gh        = sig.get("github_activity_score", -1)
    days_idle = _days_since(sig.get("last_active_date"))
    sal       = sig.get("expected_salary_range_inr_lpa", {}) or {}
    assessments = sig.get("skill_assessment_scores", {}) or {}

    final_score = comp["final"]

    # ── Count matching skills ──────────────────────────────────────────────────
    core_skills = [
        sk["name"] for sk in skills
        if _hit(_n(sk.get("name", "")), MUST_HAVE_SKILLS)
    ]
    proficient_core = [
        sk["name"] for sk in skills
        if _hit(_n(sk.get("name", "")), MUST_HAVE_SKILLS)
        and sk.get("proficiency", "beginner") in ("advanced", "expert")
        and (sk.get("duration_months", 0) or 0) >= 6
    ]

    # ── Education best ────────────────────────────────────────────────────────
    best_edu = max(edu, key=lambda e: EDU_TIER_W.get(e.get("tier", "unknown"), 0), default=None)
    edu_str = ""
    if best_edu:
        edu_str = f"{best_edu.get('degree','?')} in {best_edu.get('field_of_study','?')} ({best_edu.get('tier','?')})"

    # ── Most recent technical role ─────────────────────────────────────────────
    sorted_career = sorted(career, key=lambda r: r.get("start_date") or "", reverse=True)
    most_recent_technical = next(
        (r for r in sorted_career if _hit(_n(r.get("title", "")), TARGET_TITLES + RELATED_TITLES)),
        None
    )

    # ── Assessed skills (highest-confidence signal) ────────────────────────────
    top_assessments = sorted(
        [(k, v) for k, v in assessments.items() if _hit(_n(k), MUST_HAVE_SKILLS)],
        key=lambda x: -x[1]
    )[:2]

    # ── Build reasoning ────────────────────────────────────────────────────────
    parts: list[str] = []

    # Sentence 1: JD fit summary
    if final_score >= 0.65:
        # Strong fit — lead with strengths
        if proficient_core:
            parts.append(
                f"{title} ({yoe:.1f} yrs, {loc or country}) with demonstrated proficiency "
                f"in {', '.join(proficient_core[:3])}."
            )
        else:
            parts.append(f"{title} with {yoe:.1f} yrs total experience in {loc or country}.")
    elif final_score >= 0.40:
        # Moderate fit
        if core_skills:
            parts.append(
                f"{title} ({yoe:.1f} yrs) at {company or 'current role'}; "
                f"{len(core_skills)} JD-relevant skills listed ({', '.join(core_skills[:2])})."
            )
        else:
            parts.append(f"{title} ({yoe:.1f} yrs) — limited direct skill overlap with JD requirements.")
    else:
        # Weak fit — be honest
        parts.append(
            f"{title} ({yoe:.1f} yrs) — role and skill set are tangential to the Senior AI Engineer JD."
        )

    # Sentence 2: Career/signal highlights and concerns
    concerns: list[str] = []
    positives: list[str] = []

    if most_recent_technical:
        tech_role_yrs = (most_recent_technical.get("duration_months", 0) or 0) / 12
        positives.append(
            f"recent {most_recent_technical['title']} role ({tech_role_yrs:.1f} yrs)"
        )

    if top_assessments:
        scores_str = "; ".join(f"{k} {v:.0f}/100" for k, v in top_assessments)
        positives.append(f"Redrob assessments: {scores_str}")

    if gh >= 50:
        positives.append(f"active GitHub ({gh:.0f}/100)")
    elif gh >= 0 and gh < 20:
        concerns.append(f"low GitHub activity ({gh:.0f}/100)")

    if otw:
        positives.append("marked open-to-work")
    else:
        concerns.append("not marked open-to-work")

    if days_idle > 180:
        concerns.append(f"inactive for {days_idle:.0f} days")
    elif days_idle < 14:
        positives.append("recently active")

    if rrr < 0.20:
        concerns.append(f"low recruiter response rate ({rrr:.0%})")
    elif rrr >= 0.60:
        positives.append(f"strong response rate ({rrr:.0%})")

    if notice > MAX_NOTICE_DAYS:
        concerns.append(f"long notice period ({notice}d)")
    elif notice <= PREFERRED_NOTICE_DAYS:
        positives.append(f"short notice ({notice}d)")

    if edu_str:
        positives.append(f"education: {edu_str}")

    # Format sentence 2
    pos_str = "; ".join(positives[:3]) if positives else ""
    con_str = "Concerns: " + "; ".join(concerns[:2]) if concerns else ""
    s2_parts = [p for p in [pos_str, con_str] if p]
    if s2_parts:
        parts.append("  ".join(s2_parts) + ".")

    return "  ".join(parts).strip()


# ════════════════════════════════════════════════════════════════════════════
#  § 14  MAIN PIPELINE
# ════════════════════════════════════════════════════════════════════════════

def _count_lines(path: Path) -> int:
    """Fast byte-scan line count for progress bar."""
    try:
        count = 0
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                count += chunk.count(b"\n")
        return count
    except Exception:
        return 0


def run_ranking(candidates_path: str, out_path: str, top_n: int = 100) -> None:
    path = Path(candidates_path)
    if not path.exists():
        sys.exit(f"ERROR: file not found: {candidates_path}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'═'*62}")
    print(f"  SkillMatch Ranker — India.runs × Redrob AI Challenge")
    print(f"  Job  : Senior AI Engineer (Founding Team) @ Redrob AI")
    print(f"  Eval : 0.50×NDCG@10 + 0.30×NDCG@50 + 0.15×MAP + 0.05×P@10")
    print(f"{'═'*62}")
    print(f"  Input  : {candidates_path}")
    print(f"  Output : {out_path}")
    print(f"  Top-N  : {top_n}")
    print(f"  Date   : {_TODAY.isoformat()}")
    print(f"{'═'*62}\n")

    # ── Detect gzip ───────────────────────────────────────────────────────────
    import gzip
    is_gz = path.suffix.lower() == ".gz"

    if not is_gz:
        print("Counting lines …", flush=True)
        total_lines = _count_lines(path)
        print(f"  ~{total_lines:,} candidates found.\n", flush=True)
    else:
        total_lines = 100_000   # README says 100K
        print(f"  Gzipped file detected; assuming ~{total_lines:,} candidates.\n", flush=True)

    # ── Stream and score ──────────────────────────────────────────────────────
    results: list[tuple[float, str, str]] = []   # (score, candidate_id, reasoning)
    n_errors    = 0
    n_honeypots = 0
    n_skipped   = 0

    opener = gzip.open if is_gz else open
    mode   = "rt"

    with opener(path, mode, encoding="utf-8", errors="replace") as f:
        bar = tqdm(f, total=total_lines, desc="Scoring", unit="cand", dynamic_ncols=True)
        for line in bar:
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                n_errors += 1
                continue

            cid = cand.get("candidate_id", "").strip()
            if not cid:
                n_skipped += 1
                continue

            try:
                final_score, comp, reasoning = score_candidate(cand)
            except Exception:
                n_errors += 1
                continue

            if comp.get("honeypot", 0) == 1.0:
                n_honeypots += 1
                continue   # do NOT include honeypots in results

            results.append((round(final_score, 4), cid, reasoning))

    print(
        f"\n  Scored {len(results):,}   |  Honeypots filtered: {n_honeypots}  "
        f"|  Errors: {n_errors}  |  Skipped: {n_skipped}\n"
    )

    # ── Sort: primary = score DESC; tie-break = candidate_id ASC (per spec) ───
    results.sort(key=lambda x: (-x[0], x[1]))

    top = results[:top_n]
    if len(top) < top_n:
        sys.exit(f"ERROR: only {len(top)} valid candidates — need {top_n}")

    # ── Enforce non-increasing scores (submission spec § 3) ───────────────────
    for i in range(1, len(top)):
        prev_score = top[i - 1][0]
        if top[i][0] > prev_score:
            top[i] = (prev_score, top[i][1], top[i][2])

    # ── Write CSV ─────────────────────────────────────────────────────────────
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for rank_idx, (score, cid, reasoning) in enumerate(top, start=1):
            writer.writerow([cid, rank_idx, f"{score:.4f}", reasoning])

    print(f"{'═'*62}")
    print(f"  ✅  Submission saved → {out_path}")
    print(f"{'─'*62}")
    print(f"  Rank  1 : {top[0][1]}   score={top[0][0]:.4f}")
    print(f"  Rank  5 : {top[4][1]}   score={top[4][0]:.4f}")
    print(f"  Rank 10 : {top[9][1]}   score={top[9][0]:.4f}")
    print(f"  Rank 50 : {top[49][1]}  score={top[49][0]:.4f}")
    print(f"  Rank100 : {top[99][1]}  score={top[99][0]:.4f}")
    print(f"{'─'*62}")
    print(f"  Score range: {top[99][0]:.4f} – {top[0][0]:.4f}")
    print(f"  Honeypot filter removed {n_honeypots} candidates")
    print(f"{'═'*62}\n")

    print("Sample top-10 reasoning:")
    print("─" * 62)
    for rank_idx, (score, cid, reasoning) in enumerate(top[:10], 1):
        print(f"[{rank_idx:>3}] {cid}  {score:.4f}")
        print(f"      {reasoning[:120]}")
    print()


# ════════════════════════════════════════════════════════════════════════════
#  § 15  CLI
# ════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="rank.py",
        description="SkillMatch Ranker — India.runs × Redrob AI Challenge",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rank.py --candidates candidates.jsonl --out submission.csv
  python rank.py --candidates candidates.jsonl.gz --out submission.csv

Google Colab:
  from google.colab import drive; drive.mount('/content/drive')
  !python rank.py \\
      --candidates /content/drive/MyDrive/candidates.jsonl \\
      --out        /content/drive/MyDrive/submission.csv
        """,
    )
    parser.add_argument("--candidates", required=True,
                        help="Path to candidates.jsonl or candidates.jsonl.gz")
    parser.add_argument("--out",        required=True,
                        help="Output CSV path")
    parser.add_argument("--top",        type=int, default=100,
                        help="Number of top candidates to output (default: 100)")
    args = parser.parse_args()
    run_ranking(args.candidates, args.out, top_n=args.top)


if __name__ == "__main__":
    main()
