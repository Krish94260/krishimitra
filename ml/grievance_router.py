# grievance_router.py — to be implemented
"""
KrishiMitra — Grievance Ministry Router

Two modes:
1. WITH CPGRAMS data → trains a real ML classifier (RandomForest + TF-IDF)
2. WITHOUT CPGRAMS data → uses keyword heuristic (works well for demo)

Run to train: python ml/grievance_router.py
"""

import pickle
import numpy as np
from pathlib import Path

MODEL_PATH = Path("ml/models/router_model.pkl")

# ── Ministry keyword rules ──────────────────────────────────────────────────
# Each ministry has keywords that strongly indicate it
MINISTRY_KEYWORDS = {
    "Ministry of Agriculture & Farmers Welfare": [
        "crop", "farm", "kisan", "seed", "fertilizer", "pesticide",
        "irrigation", "pm-kisan", "pmkisan", "msp", "wheat", "rice",
        "paddy", "soybean", "cotton", "maize", "soil", "harvest",
        "kcc", "kisan call", "agriculture", "fasal", "beema",
        "pradhan mantri fasal bima", "pmfby", "farmer",
    ],
    "Ministry of Labour & Employment": [
        "job", "employment", "salary", "wage", "esic", "pf", "epfo",
        "labour", "worker", "mazdoor", "rozgar", "nrega", "mgnrega",
        "minimum wage", "provident fund", "gratuity", "maternity",
    ],
    "Ministry of Health & Family Welfare": [
        "hospital", "medicine", "doctor", "health", "ayushman",
        "pmjay", "treatment", "clinic", "nurse", "ambulance",
        "asha", "anganwadi", "vaccination", "covid", "insurance",
        "jan arogya", "medical",
    ],
    "Ministry of Rural Development": [
        "road", "village", "panchayat", "housing", "pmay",
        "rural", "gram", "pradhan mantri awas", "indira awas",
        "iay", "swachh bharat", "toilet", "bpl", "ration card",
        "below poverty", "gramin",
    ],
    "Ministry of Food & Public Distribution": [
        "ration", "pds", "food", "grain", "wheat distribution",
        "rice distribution", "fci", "fair price shop", "ration shop",
        "kerosene", "antyodaya", "aay", "bpl card", "food security",
    ],
    "Ministry of Finance": [
        "tax", "income tax", "gst", "pension", "bank", "loan",
        "subsidy", "mudra", "jan dhan", "account", "kyc",
        "insurance claim", "pm jeevan jyoti", "pm suraksha bima",
    ],
    "Ministry of Education": [
        "school", "college", "scholarship", "education", "student",
        "exam", "midday meal", "rte", "right to education",
        "cbse", "university", "degree", "diploma", "vidyalaya",
    ],
    "Ministry of Jal Shakti": [
        "water", "drinking water", "borewell", "handpump", "pipeline",
        "jal jeevan", "har ghar jal", "sanitation", "sewage",
        "flood", "drought", "irrigation canal",
    ],
    "Ministry of Power": [
        "electricity", "power", "light", "bijli", "meter",
        "connection", "bill", "transformer", "voltage", "solar",
        "saubhagya", "pm saubhagya", "electrification",
    ],
    "Ministry of Road Transport & Highways": [
        "road", "highway", "pothole", "bridge", "transport",
        "bus", "driving licence", "vehicle", "accident",
        "toll", "national highway", "state highway",
    ],
}

# Expected resolution days per ministry (based on CPGRAMS historical averages)
RESOLUTION_DAYS = {
    "Ministry of Agriculture & Farmers Welfare": 21,
    "Ministry of Labour & Employment"          : 30,
    "Ministry of Health & Family Welfare"      : 15,
    "Ministry of Rural Development"            : 45,
    "Ministry of Food & Public Distribution"   : 20,
    "Ministry of Finance"                      : 30,
    "Ministry of Education"                    : 25,
    "Ministry of Jal Shakti"                   : 40,
    "Ministry of Power"                        : 14,
    "Ministry of Road Transport & Highways"    : 35,
}

# Filing portal links per ministry
PORTAL_LINKS = {
    "Ministry of Agriculture & Farmers Welfare": "https://pgportal.gov.in",
    "Ministry of Labour & Employment"          : "https://pgportal.gov.in",
    "Ministry of Health & Family Welfare"      : "https://pgportal.gov.in",
    "Ministry of Rural Development"            : "https://pgportal.gov.in",
    "Ministry of Food & Public Distribution"   : "https://pgportal.gov.in",
    "Ministry of Finance"                      : "https://pgportal.gov.in",
    "Ministry of Education"                    : "https://pgportal.gov.in",
    "Ministry of Jal Shakti"                   : "https://pgportal.gov.in",
    "Ministry of Power"                        : "https://pgportal.gov.in",
    "Ministry of Road Transport & Highways"    : "https://pgportal.gov.in",
}


class GrievanceRouter:

    def __init__(self):
        self.pipeline    = None   # sklearn pipeline (if trained on CPGRAMS)
        self.days_model  = None
        self.is_trained  = False

    # ── Train on CPGRAMS data (optional) ────────────────────────────────────
    def train(self, cpgrams_path: str = "data/processed/cpgrams_cleaned.csv"):
        try:
            import pandas as pd
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.pipeline import Pipeline
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import classification_report
            from sklearn.preprocessing import LabelEncoder

            print(f"Loading CPGRAMS data from {cpgrams_path}...")
            df = pd.read_csv(cpgrams_path)

            required = ["combined_text", "MinistryName"]
            missing  = [c for c in required if c not in df.columns]
            if missing:
                print(f"Missing columns: {missing}. Using heuristic fallback.")
                return

            df = df.dropna(subset=["MinistryName"])

            # Keep ministries with at least 50 records
            counts           = df["MinistryName"].value_counts()
            valid_ministries = counts[counts >= 50].index
            df               = df[df["MinistryName"].isin(valid_ministries)]

            print(f"Training on {len(df):,} records, "
                  f"{df['MinistryName'].nunique()} ministries...")

            self.label_enc = LabelEncoder()
            X = df["combined_text"].astype(str)
            y = self.label_enc.fit_transform(df["MinistryName"])

            self.pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    max_features=10000,
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=3,
                )),
                ("clf", RandomForestClassifier(
                    n_estimators=200,
                    max_depth=20,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                )),
            ])

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )

            self.pipeline.fit(X_train, y_train)
            y_pred = self.pipeline.predict(X_test)

            print("\nClassification Report:")
            print(classification_report(
                y_test, y_pred,
                target_names=self.label_enc.classes_
            ))

            self.is_trained = True
            self.save()
            print(f"Model saved to {MODEL_PATH}")

        except FileNotFoundError:
            print(f"CPGRAMS file not found. Using keyword heuristic.")

    # ── Predict ─────────────────────────────────────────────────────────────
    def predict(
        self,
        text    : str,
        state   : str = "",
        category: str = "",
    ) -> tuple[str, float, int, list[str]]:
        """
        Returns:
            ministry     : predicted ministry name
            confidence   : confidence score 0-1
            days         : expected resolution days
            next_steps   : list of action steps for the citizen
        """

        if self.is_trained and self.pipeline:
            return self._ml_predict(text, state, category)
        else:
            return self._heuristic(text)

    def _ml_predict(
        self, text: str, state: str, category: str
    ) -> tuple[str, float, int, list[str]]:
        full_text = f"{category} {state} {text}".strip()
        proba     = self.pipeline.predict_proba([full_text])[0]
        pred_idx  = np.argmax(proba)
        ministry  = self.label_enc.inverse_transform([pred_idx])[0]
        confidence = float(proba[pred_idx])
        days      = RESOLUTION_DAYS.get(ministry, 30)
        next_steps = self._build_next_steps(ministry, days)
        return ministry, confidence, days, next_steps

    def _heuristic(self, text: str) -> tuple[str, float, int, list[str]]:
        """
        Keyword scoring fallback.
        Counts how many keywords from each ministry appear in the text.
        Ministry with highest score wins.
        """
        text_lower = text.lower()
        scores     = {}

        for ministry, keywords in MINISTRY_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            scores[ministry] = score

        best_ministry = max(scores, key=scores.get)
        best_score    = scores[best_ministry]

        # Confidence: normalize score (more keyword matches = higher confidence)
        total_keywords = len(MINISTRY_KEYWORDS[best_ministry])
        confidence     = min(0.95, 0.5 + (best_score / total_keywords) * 0.5)

        # If no keywords matched at all → low confidence, default to Agriculture
        if best_score == 0:
            best_ministry = "Ministry of Agriculture & Farmers Welfare"
            confidence    = 0.4

        days       = RESOLUTION_DAYS.get(best_ministry, 30)
        next_steps = self._build_next_steps(best_ministry, days)

        return best_ministry, round(confidence, 3), days, next_steps

    def _build_next_steps(self, ministry: str, days: int) -> list[str]:
        portal = PORTAL_LINKS.get(ministry, "https://pgportal.gov.in")
        return [
            f"File your grievance with: {ministry}",
            f"Online portal: {portal}",
            f"Expected resolution: {days} days based on historical data",
            "You will receive a registration number — save it for tracking",
            "If not resolved in time, escalate at: https://pgportal.gov.in/escalate",
            "Helpline: 1800-11-6262 (CPGRAMS toll free)",
        ]

    # ── Save / Load ──────────────────────────────────────────────────────────
    def save(self):
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self, f)
        print(f"Router saved to {MODEL_PATH}")

    @classmethod
    def load(cls) -> "GrievanceRouter":
        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                obj = pickle.load(f)
            print(f"Loaded grievance router from {MODEL_PATH}")
            return obj
        print("No trained model found — using keyword heuristic.")
        return cls()


# ── Terminal Test ────────────────────────────────────────────────────────────
if __name__ == "__main__":

    print("=" * 60)
    print("   KrishiMitra — Grievance Router Test")
    print("=" * 60)

    router = GrievanceRouter()

    # Try to train if CPGRAMS data exists
    router.train()

    test_grievances = [
        "My PM-KISAN installment has not arrived for 3 months",
        "MGNREGA wages were not paid for last month work",
        "Ration shop is not giving food grains",
        "Hospital is refusing to treat under Ayushman Bharat",
        "Electricity connection not given despite applying 6 months ago",
        "PM Awas Yojana house not allotted despite being eligible",
        "मेरी फसल बीमा का पैसा नहीं आया",
        "शाला में मिड डे मील बंद हो गया है",
    ]

    for grievance in test_grievances:
        ministry, confidence, days, next_steps = router.predict(grievance)

        print(f"\n{'─' * 60}")
        print(f"📝 Grievance  : {grievance}")
        print(f"🏛️  Ministry   : {ministry}")
        print(f"📊 Confidence : {confidence:.0%}")
        print(f"⏱️  Est. days  : {days} days")
        print(f"📋 Next steps :")
        for step in next_steps[:3]:
            print(f"   → {step}")

    print(f"\n{'=' * 60}")
    print("✅ Router test complete!")
    print("Next → add /route-grievance endpoint to api/main.py")