"""
data/config_backend.py
======================
Python mirror of the frontend's src/data/config.ts —
confidence thresholds and model reliability tiers used by the backend
to build the findings payload matching the frontend data contract.
"""

FINDING_RELIABILITY = {
    "Medial Meniscus":  {"oofAuc": 0.8662, "tier": "high"},
    "Medial OA":        {"oofAuc": 0.8636, "tier": "high"},
    "Effusion":         {"oofAuc": 0.8622, "tier": "high"},
    "Baker's":          {"oofAuc": 0.8608, "tier": "high"},
    "Fracture":         {"oofAuc": 0.8496, "tier": "high"},
    "ACL":              {"oofAuc": 0.8474, "tier": "high"},
    "Synovitis":        {"oofAuc": 0.8353, "tier": "moderate"},
    "PF OA":            {"oofAuc": 0.8162, "tier": "moderate"},
    "Lateral OA":       {"oofAuc": 0.8121, "tier": "moderate"},
    "Contusion":        {"oofAuc": 0.7984, "tier": "verify"},
    "Lateral Meniscus": {"oofAuc": 0.7901, "tier": "verify"},
    "MCL":              {"oofAuc": 0.7623, "tier": "verify"},
}

CONFIDENCE_THRESHOLDS = {
    "ACL":              {"high": 0.70, "medium": 0.40},
    "MCL":              {"high": 0.65, "medium": 0.35},
    "Medial Meniscus":  {"high": 0.72, "medium": 0.42},
    "Lateral Meniscus": {"high": 0.65, "medium": 0.38},
    "Medial OA":        {"high": 0.75, "medium": 0.45},
    "Lateral OA":       {"high": 0.70, "medium": 0.40},
    "PF OA":            {"high": 0.68, "medium": 0.38},
    "Effusion":         {"high": 0.72, "medium": 0.42},
    "Synovitis":        {"high": 0.65, "medium": 0.38},
    "Baker's":          {"high": 0.70, "medium": 0.40},
    "Contusion":        {"high": 0.62, "medium": 0.35},
    "Fracture":         {"high": 0.80, "medium": 0.50},
}


def get_confidence_tier(finding_name: str, probability: float) -> str:
    t = CONFIDENCE_THRESHOLDS.get(finding_name, {"high": 0.70, "medium": 0.40})
    if probability >= t["high"]:
        return "high"
    if probability >= t["medium"]:
        return "medium"
    return "low"


def get_reliability_tier(finding_name: str) -> str:
    return FINDING_RELIABILITY.get(finding_name, {"tier": "verify"})["tier"]

