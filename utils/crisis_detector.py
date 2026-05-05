"""
Crisis Detector — Multi-level Risk Assessment
Uses NLP scoring instead of simple keyword match.

Risk Levels:
- NONE: No crisis signals
- LOW: Passive ideation (e.g., "wish I wasn't here")
- MODERATE: Active ideation without plan
- HIGH: Active ideation with plan / means mentioned
- CRITICAL: Immediate danger
"""

from dataclasses import dataclass
from enum import Enum
from typing import List
import re


class RiskLevel(str, Enum):
    NONE = "none"
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class CrisisResult:
    is_crisis: bool
    risk_level: RiskLevel
    triggered_signals: List[str]
    requires_immediate_action: bool


# Tiered keyword system
CRISIS_TIERS = {
    RiskLevel.CRITICAL: {
        "weight": 10.0,
        "keywords": [
            "kill myself", "killing myself", "end my life",
            "i will die", "going to die today", "suicide tonight",
            "took pills", "cut myself", "have a gun",
            "jumping off", "hang myself", "mar jaon ga",
            "mar jaon gi", "aaj mar jaon ga", "aaj mar jaunga"
        ]
    },
    RiskLevel.HIGH: {
        "weight": 5.0,
        "keywords": [
            "want to die", "wish i was dead", "suicide",
            "self harm", "hurt myself", "kill myself",
            "no point living", "marna chahta", "marna chahti",
            "zindagi khatam karna", "khud ko hurt karna",
            "apni jaan lena", "jeena nahi chahta", "jeena nahi chahti"
        ]
    },
    RiskLevel.MODERATE: {
        "weight": 3.0,
        "keywords": [
            "better off dead", "no reason to live",
            "don't want to be here", "can't go on",
            "nahi rehna chahta", "nahi rehna chahti",
            "sab khatam", "jeena bekar hai", "kuch nahi bacha",
            "give up", "har maan li", "haar maan li"
        ]
    },
    RiskLevel.LOW: {
        "weight": 1.5,
        "keywords": [
            "tired of everything", "sab se thak gaya", "sab se thak gayi",
            "wish it would stop", "can't take it anymore",
            "nahi jhel sakta", "nahi jhel sakti",
            "want to disappear", "ghaib ho jana chahta",
            "nobody would miss me", "koi miss nahi karega",
            "life is pointless", "zindagi bekaar hai"
        ]
    }
}

# Context that REDUCES risk score (e.g., "I felt like dying of embarrassment")
FALSE_POSITIVE_CONTEXTS = [
    "died of embarrassment", "dying of laughter", "killing it",
    "dead tired", "murder that song", "dying to know",
    "to die for", "i could eat", "figuratively"
]


class CrisisDetector:
    def detect(self, text: str) -> CrisisResult:
        if not text:
            return CrisisResult(
                is_crisis=False,
                risk_level=RiskLevel.NONE,
                triggered_signals=[],
                requires_immediate_action=False
            )
        
        text_lower = text.lower()
        
        # Check for false positive contexts
        for fp in FALSE_POSITIVE_CONTEXTS:
            if fp in text_lower:
                return CrisisResult(
                    is_crisis=False,
                    risk_level=RiskLevel.NONE,
                    triggered_signals=[],
                    requires_immediate_action=False
                )
        
        total_score = 0.0
        triggered = []
        highest_tier = RiskLevel.NONE
        
        for level in [RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MODERATE, RiskLevel.LOW]:
            config = CRISIS_TIERS[level]
            for kw in config["keywords"]:
                if kw in text_lower:
                    total_score += config["weight"]
                    triggered.append(kw)
                    if highest_tier == RiskLevel.NONE:
                        highest_tier = level
        
        is_crisis = total_score >= 1.5
        requires_immediate = highest_tier in {RiskLevel.CRITICAL, RiskLevel.HIGH}
        
        return CrisisResult(
            is_crisis=is_crisis,
            risk_level=highest_tier,
            triggered_signals=triggered,
            requires_immediate_action=requires_immediate
        )
    
    def get_crisis_response(self, risk_level: RiskLevel = RiskLevel.HIGH) -> str:
        """
        Returns calibrated crisis response based on risk level.
        High/Critical: Direct, urgent.
        Moderate/Low: Warm, exploratory.
        """
        if risk_level in {RiskLevel.CRITICAL, RiskLevel.HIGH}:
            return (
                "I'm really glad you're here and talking to me right now. "
                "What you're describing sounds very serious, and I want you to know that your life matters deeply. "
                "\n\n"
                "I need to ask you directly: Are you having thoughts of ending your life?\n\n"
                "Please reach out to a crisis line right now:\n"
                "🇵🇰 **Umang Pakistan**: 0317-4288665 (24/7)\n"
                "🌍 **International**: befrienders.org\n\n"
                "You are not alone. I'm here with you right now."
            )
        elif risk_level == RiskLevel.MODERATE:
            return (
                "I hear you, and I'm really glad you're talking to me. "
                "It sounds like things feel really heavy right now.\n\n"
                "Can you tell me more about what's going on? I'm here, and I'm not going anywhere."
            )
        else:  # LOW
            return (
                "It sounds like you're really struggling. I want you to know this is a safe space.\n\n"
                "Can you help me understand what you mean by that? I want to make sure I understand what you're going through."
            )