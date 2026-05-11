import math

# ── SKILL ALIASES (exact as provided) ────────────────────────────────────────
SKILL_ALIASES = {
    "python": "python", "pyhton": "python",
    "java": "java",
    "javascript": "javascript", "javascrpit": "javascript", "js": "javascript",
    "typescript": "typescript", "typescrpit": "typescript",
    "c++": "cpp", "cpp": "cpp",
    "r": "r",
    "kotlin": "kotlin",
    "machinelearning": "machine_learning", "machine learning": "machine_learning",
    "ml": "machine_learning", "sklearn": "machine_learning",
    "deeplearning": "deep_learning", "deep learning": "deep_learning",
    "deep-learning": "deep_learning",
    "tensorflow": "tensorflow", "pytorch": "pytorch", "keras": "keras",
    "nlp": "nlp", "bert": "bert", "xgboost": "xgboost",
    "feature engineering": "feature_engineering",
    "statistics": "statistics", "stats": "statistics",
    "regression": "regression", "clustering": "clustering",
    "data-viz": "data_visualization", "data visualization": "data_visualization",
    "data viz": "data_visualization", "matplotlib": "data_visualization",
    "tableau": "data_visualization", "power-bi": "data_visualization",
    "power bi": "data_visualization", "powerbi": "data_visualization",
    "pandas": "pandas", "numpy": "numpy",
    "react": "react", "reacts": "react", "reactjs": "react",
    "vue": "vue", "vue.js": "vue", "vuejs": "vue",
    "redux": "redux", "tailwind": "tailwind",
    "html/css": "html_css", "html css": "html_css",
    "html": "html_css", "css": "html_css",
    "jest": "jest", "graphql": "graphql",
    "node.js": "nodejs", "nodejs": "nodejs", "node js": "nodejs",
    "flask": "flask",
    "spring boot": "spring_boot", "springboot": "spring_boot",
    "rest api": "rest_api", "rest": "rest_api", "restapi": "rest_api",
    "microservices": "microservices",
    "sql": "sql", "mysql": "mysql", "mysq": "mysql",
    "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "docker": "docker",
    "kubernetes": "kubernetes", "kubernates": "kubernetes", "k8s": "kubernetes",
    "ci/cd": "ci_cd", "cicd": "ci_cd", "ci cd": "ci_cd",
    "aws": "aws",
    "android": "android", "firebase": "firebase",
    "algorithms": "algorithms", "algoritms": "algorithms",
    "data structure": "data_structures", "data structures": "data_structures",
    "competitive programming": "competitive_programming",
    "ui/ux": "ui_ux", "ui ux": "ui_ux", "figma": "figma",
}

# Multi-word phrases sorted longest-first for greedy matching
MULTI_WORD = sorted([k for k in SKILL_ALIASES if ' ' in k], key=lambda x: -len(x))


# ── STEP 1 & 2: Normalize + Deduplicate ──────────────────────────────────────
def normalize_skills(raw):
    tokens = [t.strip() for t in raw.split(',')]
    result = []
    for token in tokens:
        t = token.lower()
        matched = False
        for phrase in MULTI_WORD:          # match multi-word first
            if phrase in t:
                result.append(SKILL_ALIASES[phrase])
                matched = True
                break
        if not matched:
            if t in SKILL_ALIASES:
                result.append(SKILL_ALIASES[t])
    # Deduplicate preserving order
    seen, deduped = set(), []
    for s in result:
        if s not in seen:
            seen.add(s)
            deduped.append(s)
    return deduped


# ── DATASET ───────────────────────────────────────────────────────────────────
resumes = [
    ("Arjun Sharma",    "Pyhton, MachineLearning, SQL, pandas, numpy, Deep-learning"),
    ("Priya Nair",      "JavaScrpit, Reacts, Node.JS, MongoDb, REST api, HTML/CSS"),
    ("Rahul Gupta",     "Java, Spring Boot, MySql, Microservices, Docker, kubernates"),
    ("Sneha Patel",     "Python, TensorFlow, Keras, NLP, BERT, data-viz, matplotlib"),
    ("Vikram Singh",    "C++, Algoritms, Data Structure, competitive programming, python"),
    ("Ananya Krishnan", "javascript, vue.js, python, flask, PostgreSQL, AWS, CI/CD"),
    ("Karan Mehta",     "Python, Sklearn, XGboost, feature engineering, SQL, tableau"),
    ("Deepika Rao",     "Java, Android, Kotlin, Firebase, REST, UI/UX, figma"),
    ("Aditya Kumar",    "Reactjs, TypeScrpit, GraphQL, redux, tailwind, nodejs, jest"),
    ("Meera Iyer",      "python, R, statistics, ML, regression, clustering, Power-BI"),
]

jds = [
    ("JD-1", "Kakao (ML Engineer)",
     "Python, Machine Learning, Deep Learning, TensorFlow, PyTorch, SQL, Data Visualization, NLP, BERT, Feature Engineering, Statistics"),
    ("JD-2", "Naver (Backend Engineer)",
     "Java, Spring Boot, MySQL, PostgreSQL, Microservices, Docker, Kubernetes, REST API, CI/CD, Redis"),
    ("JD-3", "Line (Frontend Engineer)",
     "JavaScript, React, Vue, TypeScript, REST API, HTML/CSS, Node.js, GraphQL, Redux, Jest, AWS"),
]


# ── STEP 3: Build Vocabulary ──────────────────────────────────────────────────
normalized = [(name, normalize_skills(raw)) for name, raw in resumes]

vocab = sorted(set(skill for _, skills in normalized for skill in skills))
skill_idx = {skill: i for i, skill in enumerate(vocab)}
N = len(normalized)  # 10


# ── STEP 4: Compute TF-IDF ───────────────────────────────────────────────────
df = {skill: sum(1 for _, skills in normalized if skill in skills) for skill in vocab}
idf = {skill: math.log(N / df[skill]) for skill in vocab}

tfidf_vectors = []
for name, skills in normalized:
    n = len(skills)
    vec = [0.0] * len(vocab)
    for skill in skills:
        tf = 1.0 / n
        vec[skill_idx[skill]] = tf * idf[skill]
    tfidf_vectors.append((name, vec))


# ── STEP 5: Build JD Binary Vectors ──────────────────────────────────────────
def build_jd_vector(raw):
    jd_skills = set(normalize_skills(raw))
    return [1 if skill in jd_skills else 0 for skill in vocab]


# ── STEP 6: Cosine Similarity + Ranking ──────────────────────────────────────
def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ── OUTPUT ────────────────────────────────────────────────────────────────────
for jd_id, jd_label, jd_raw in jds:
    jd_vec = build_jd_vector(jd_raw)
    scores = [(name, cosine(vec, jd_vec)) for name, vec in tfidf_vectors]
    scores.sort(key=lambda x: (-x[1], x[0]))  # desc score, alpha tiebreak
    top3 = scores[:3]
    print(f"{jd_id} — {jd_label}")
    print(", ".join(f"{name}({score:.2f})" for name, score in top3))
    print()
