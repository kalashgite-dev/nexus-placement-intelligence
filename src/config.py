"""Shared configuration for the NEXUS placement intelligence system."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
ARTIFACT_DIR = ROOT_DIR / "artifacts"

DB_PATH = DATA_DIR / "placement.db"
CSV_PATH = DATA_DIR / "students.csv"
MODEL_PATH = MODEL_DIR / "placement_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

MODEL_VERSION = "nexus-v1.0.0"
COPYRIGHT_YEAR = 2026
COPYRIGHT_HOLDER = "Kalash Gite"
COPYRIGHT_NOTICE = f"© {COPYRIGHT_YEAR} {COPYRIGHT_HOLDER}. All rights reserved."
PROJECT_REPO_URL = "https://github.com/kalashgite-dev/nexus-placement-intelligence"
RANDOM_STATE = 42
TOTAL_STUDENTS = 3600
COHORT_LABEL = "2026"

BRANCHES = ["CSE", "IT", "ECE", "EEE", "MECH", "CIVIL"]
BRANCH_LABELS = {
    "CSE": "Computer Science",
    "IT": "Information Technology",
    "ECE": "Electronics & Communication",
    "EEE": "Electrical & Electronics",
    "MECH": "Mechanical Engineering",
    "CIVIL": "Civil Engineering",
}

# Compact labels for narrow select boxes.
BRANCH_SHORT_LABELS = {
    "CSE": "Computer Science",
    "IT": "Info Tech",
    "ECE": "Electronics",
    "EEE": "Electrical",
    "MECH": "Mechanical",
    "CIVIL": "Civil",
}

NUMERIC_FEATURES = [
    "cgpa",
    "backlogs",
    "aptitude_score",
    "technical_score",
    "communication_score",
    "coding_score",
    "internships_count",
    "projects_count",
    "certifications_count",
    "hackathons_count",
    "mock_interviews",
]

CATEGORICAL_FEATURES = ["branch"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "cgpa": "CGPA",
    "backlogs": "Active backlogs",
    "aptitude_score": "Aptitude",
    "technical_score": "Technical depth",
    "communication_score": "Communication",
    "coding_score": "Coding",
    "internships_count": "Internships",
    "projects_count": "Projects",
    "certifications_count": "Certifications",
    "hackathons_count": "Hackathons",
    "mock_interviews": "Mock interviews",
    "branch": "Branch",
}

FEATURE_MAX = {
    "cgpa": 10.0,
    "backlogs": 6,
    "aptitude_score": 99,
    "technical_score": 99,
    "communication_score": 99,
    "coding_score": 99,
    "internships_count": 3,
    "projects_count": 6,
    "certifications_count": 6,
    "hackathons_count": 5,
    "mock_interviews": 3,
}

DEFAULT_INPUT = {
    "branch": "MECH",
    "cgpa": 7.10,
    "backlogs": 0,
    "aptitude_score": 58,
    "technical_score": 58,
    "communication_score": 60,
    "coding_score": 48,
    "internships_count": 1,
    "projects_count": 1,
    "certifications_count": 2,
    "hackathons_count": 0,
    "mock_interviews": 1,
}

# Sample profiles for quick exploration of the prediction engine.
PROFILES = {
    "high": {
        "branch": "CSE",
        "cgpa": 9.10,
        "backlogs": 0,
        "aptitude_score": 88,
        "technical_score": 91,
        "communication_score": 84,
        "coding_score": 92,
        "internships_count": 2,
        "projects_count": 4,
        "certifications_count": 4,
        "hackathons_count": 3,
        "mock_interviews": 3,
    },
    "steady": {
        "branch": "ECE",
        "cgpa": 7.00,
        "backlogs": 0,
        "aptitude_score": 60,
        "technical_score": 62,
        "communication_score": 66,
        "coding_score": 55,
        "internships_count": 1,
        "projects_count": 1,
        "certifications_count": 1,
        "hackathons_count": 1,
        "mock_interviews": 1,
    },
    "risk": {
        "branch": "EEE",
        "cgpa": 6.80,
        "backlogs": 1,
        "aptitude_score": 54,
        "technical_score": 56,
        "communication_score": 58,
        "coding_score": 46,
        "internships_count": 0,
        "projects_count": 1,
        "certifications_count": 1,
        "hackathons_count": 0,
        "mock_interviews": 1,
    },
}
