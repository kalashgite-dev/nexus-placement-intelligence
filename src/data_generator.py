"""Generate a realistic synthetic cohort for placement prediction.

The data is synthetic and reproducible (seed = 42). It is designed to behave like
a real Indian engineering cohort: correlated academic and skill signals, branch
differences, internship effects, backlog penalties and a right-skewed salary
distribution for placed students.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import BRANCHES, CSV_PATH, DATA_DIR, RANDOM_STATE, TOTAL_STUDENTS

# Per-branch generative parameters. Counts sum to TOTAL_STUDENTS.
BRANCH_PARAMS = {
    "CSE": {
        "count": 950,
        "cgpa": 7.45,
        "aptitude": 65.0,
        "technical": 67.0,
        "communication": 64.0,
        "coding": 67.0,
        "projects": 2.45,
        "hackathons": 1.55,
        "latent": 0.40,
        "salary": 0.12,
    },
    "IT": {
        "count": 520,
        "cgpa": 7.30,
        "aptitude": 63.0,
        "technical": 64.0,
        "communication": 65.0,
        "coding": 62.0,
        "projects": 2.20,
        "hackathons": 1.30,
        "latent": 0.22,
        "salary": 0.07,
    },
    "ECE": {
        "count": 650,
        "cgpa": 7.20,
        "aptitude": 62.0,
        "technical": 63.0,
        "communication": 63.0,
        "coding": 55.0,
        "projects": 2.05,
        "hackathons": 1.15,
        "latent": 0.05,
        "salary": 0.01,
    },
    "EEE": {
        "count": 430,
        "cgpa": 7.05,
        "aptitude": 59.0,
        "technical": 61.0,
        "communication": 63.0,
        "coding": 51.0,
        "projects": 1.85,
        "hackathons": 0.95,
        "latent": -0.10,
        "salary": -0.03,
    },
    "MECH": {
        "count": 600,
        "cgpa": 7.00,
        "aptitude": 58.0,
        "technical": 60.0,
        "communication": 62.0,
        "coding": 48.0,
        "projects": 1.95,
        "hackathons": 0.85,
        "latent": -0.23,
        "salary": -0.07,
    },
    "CIVIL": {
        "count": 450,
        "cgpa": 6.95,
        "aptitude": 56.5,
        "technical": 58.5,
        "communication": 62.0,
        "coding": 45.0,
        "projects": 1.75,
        "hackathons": 0.70,
        "latent": -0.35,
        "salary": -0.11,
    },
}

assert sum(p["count"] for p in BRANCH_PARAMS.values()) == TOTAL_STUDENTS


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _tier(salary: float) -> str:
    if salary >= 12.0:
        return "Tier 1"
    if salary >= 6.5:
        return "Tier 2"
    return "Tier 3"


def _hiring_role(row: dict) -> str:
    branch = row["branch"]
    coding = row["coding_score"]
    technical = row["technical_score"]
    aptitude = row["aptitude_score"]
    communication = row["communication_score"]

    if coding >= 74 and technical >= 70:
        return "Software Engineer"
    if branch in ("CSE", "IT") and coding >= 64:
        return "Associate Software Engineer"
    if branch in ("ECE", "EEE") and technical >= 70:
        return "Embedded / Core Engineer"
    if branch in ("MECH", "CIVIL"):
        return "Graduate Engineer Trainee"
    if technical >= 68 and aptitude >= 64:
        return "Data Analyst"
    if communication >= 72:
        return "Business Analyst"
    return "Graduate Trainee"


def generate_students(n: int = TOTAL_STUDENTS, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Return a reproducible synthetic student cohort."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for branch in BRANCHES:
        p = BRANCH_PARAMS[branch]

        for _ in range(p["count"]):
            ability = rng.normal(0.0, 1.0)

            cgpa = float(np.clip(p["cgpa"] + 0.34 * ability + rng.normal(0, 0.55), 5.5, 9.92))
            aptitude = int(np.clip(np.rint(p["aptitude"] + 6.0 * ability + rng.normal(0, 11.0)), 28, 99))
            technical = int(np.clip(np.rint(p["technical"] + 7.0 * ability + rng.normal(0, 11.0)), 26, 99))
            communication = int(
                np.clip(np.rint(p["communication"] + 4.2 * ability + rng.normal(0, 11.0)), 26, 98)
            )
            coding = int(np.clip(np.rint(p["coding"] + 7.5 * ability + rng.normal(0, 12.0)), 22, 99))
            cgpa = round(cgpa, 2)

            internships = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.42, 0.28, 0.10]))
            projects = int(np.clip(np.rint(p["projects"] + 0.28 * ability + rng.normal(0, 0.9)), 0, 6))
            certifications = int(np.clip(np.rint(2.0 + 0.22 * ability + rng.normal(0, 1.1)), 0, 6))
            hackathon_mean = float(np.clip(p["hackathons"] + 0.25 * ability, 0.08, 4.0))
            hackathons = int(min(5, rng.poisson(hackathon_mean)))
            mock_interviews = int(rng.choice([0, 1, 2, 3], p=[0.20, 0.37, 0.29, 0.14]))

            # Students with weaker academics are more likely to carry backlogs.
            backlog_risk = float(_sigmoid(-1.45 - 0.55 * ability))
            if rng.random() < backlog_risk:
                backlogs = int(min(6, 1 + rng.poisson(0.62)))
            else:
                backlogs = 0

            placement_drivers = (
                0.58 * (cgpa - 7.20)
                + 0.032 * (aptitude - 62.0)
                + 0.038 * (technical - 62.0)
                + 0.032 * (communication - 63.0)
                + 0.030 * (coding - 58.0)
                + 0.36 * internships
                + 0.20 * projects
                + 0.08 * certifications
                - 0.48 * backlogs
                + 0.11 * hackathons
                + 0.21 * mock_interviews
                + p["latent"]
            )
            latent = 0.72 + 1.60 * placement_drivers + rng.normal(0.0, 0.40)
            placed = int(rng.random() < float(_sigmoid(latent)))

            row = {
                "branch": branch,
                "cgpa": cgpa,
                "backlogs": backlogs,
                "aptitude_score": aptitude,
                "technical_score": technical,
                "communication_score": communication,
                "coding_score": coding,
                "internships_count": internships,
                "projects_count": projects,
                "certifications_count": certifications,
                "hackathons_count": hackathons,
                "mock_interviews": mock_interviews,
                "placed": placed,
            }

            if placed:
                log_salary = (
                    1.47
                    + 0.011 * (technical - 62.0)
                    + 0.014 * (coding - 58.0)
                    + 0.009 * (aptitude - 62.0)
                    + 0.022 * (cgpa - 7.20)
                    + 0.009 * (communication - 63.0)
                    + 0.080 * internships
                    + 0.040 * projects
                    + 0.055 * mock_interviews
                    + 0.18 * p["salary"]
                    + rng.normal(0.0, 0.11)
                )
                salary = round(float(np.clip(np.exp(log_salary), 3.2, 38.0)), 1)
                row["salary_lpa"] = salary
                row["company_tier"] = _tier(salary)
                row["hiring_role"] = _hiring_role(row)
            else:
                row["salary_lpa"] = np.nan
                row["company_tier"] = None
                row["hiring_role"] = None

            rows.append(row)

    df = pd.DataFrame(rows)

    # Shuffle so that student IDs are not grouped by branch.
    order = rng.permutation(len(df))
    df = df.iloc[order].reset_index(drop=True)
    df.insert(0, "student_id", [f"NEX-2026-{i:04d}" for i in range(1, len(df) + 1)])

    column_order = [
        "student_id",
        "branch",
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
        "placed",
        "salary_lpa",
        "company_tier",
        "hiring_role",
    ]
    return df[column_order]


def write_csv(df: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)


if __name__ == "__main__":
    frame = generate_students()
    write_csv(frame)
    print(f"Wrote {len(frame):,} students to {CSV_PATH}")
    print(f"Placement rate: {frame['placed'].mean() * 100:.1f}%")
    print(f"Average package: Rs {frame['salary_lpa'].mean():.2f} LPA")
