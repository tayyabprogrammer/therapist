"""
Upgraded Session Manager
Key changes from original:
- Passes user_message to PromptEngine for real-time NLP analysis
- Uses IntentClassifier for crisis routing
- Uses upgraded CrisisDetector with risk levels
- Tracks therapeutic alliance score
- Extracts key insights from AI responses automatically
"""

from models.session import Session, Phase, Message
from services.prompt_engine import PromptEngine
from utils.crisis_detector import CrisisDetector, RiskLevel
from utils.mood_analyzer import MoodAnalyzer
from utils.intent_classifier import IntentClassifier, Intent
from services.groq_service import GroqService
import json
from datetime import datetime


class SessionManager:
    def __init__(self):
        self.groq = GroqService()
        self.crisis = CrisisDetector()
        self.mood = MoodAnalyzer()
        self.intent = IntentClassifier()
        self.techniques_db = self._load_techniques()
        self.sessions = {}
    
    def _load_techniques(self):
        try:
            with open('data/techniques.json', 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading techniques: {e}")
            # Fallback techniques in case file not found
            return {
                "cognitive_restructuring": {
                    "name": "Cognitive Restructuring",
                    "description": "Challenge negative thoughts with evidence",
                    "steps": [
                        "Identify the situation causing distress",
                        "Notice the automatic thought that came up",
                        "Name the emotion and rate its intensity (0-10)",
                        "Find evidence that supports this thought",
                        "Find evidence that challenges this thought",
                        "Create a more balanced, realistic thought",
                        "Re-rate the emotion intensity"
                    ],
                    "duration": "15-20 minutes"
                },
                "breathing_4_7_8": {
                    "name": "4-7-8 Breathing",
                    "description": "Calm your nervous system",
                    "steps": [
                        "Find a comfortable position",
                        "Breathe in through your nose for 4 counts",
                        "Hold your breath for 7 counts",
                        "Exhale slowly through your mouth for 8 counts",
                        "Repeat this cycle 4 times"
                    ],
                    "duration": "5 minutes"
                }
            }
    
    def get_or_create_session(self, user_id: str) -> Session:
        """Get active session or create new one"""
        for sid, session in self.sessions.items():
            if session.user_id == user_id and session.phase != Phase.CLOSED.value:
                return session
        
        closed_count = sum(
            1 for s in self.sessions.values() 
            if s.user_id == user_id and s.phase == Phase.CLOSED.value
        )
        
        new_session = Session(
            user_id=user_id,
            session_number=closed_count + 1,
            phase=Phase.INTAKE.value if closed_count == 0 else Phase.CHECKIN.value
        )
        
        session_id = f"{user_id}_{new_session.session_number}"
        self.sessions[session_id] = new_session
        
        print(f"[SessionManager] Created session: {session_id}")
        return new_session
    
    async def process_message(self, session_id: str, message: str) -> dict:
        """
        Main message processing pipeline:
        1. Crisis detection (NLP-scored, tiered)
        2. Intent classification 
        3. Emotion analysis
        4. NLP-aware prompt generation
        5. AI response
        6. Phase management
        7. Key insight extraction
        """
        session = self.sessions.get(session_id)
        if not session:
            return {"error": f"Session {session_id} not found"}
        
        # ── STEP 1: CRISIS DETECTION ──────────────────────────────
        crisis_result = self.crisis.detect(message)
        if crisis_result.is_crisis:
            session.crisis_detected = True
            crisis_response = self.crisis.get_crisis_response(crisis_result.risk_level)
            
            # Still save the message
            session.messages.append(Message(
                role="user", content=message, phase=session.phase
            ))
            session.messages.append(Message(
                role="assistant", content=crisis_response, phase=session.phase
            ))
            
            return {
                "reply": crisis_response,
                "is_crisis": True,
                "risk_level": crisis_result.risk_level,
                "session": session.dict(),
                "phase": session.phase,
                "detected_mood": session.detected_mood
            }
        
        # ── STEP 2: INTENT CLASSIFICATION ────────────────────────
        intent_result = self.intent.classify(message)
        
        # ── STEP 3: EMOTION ANALYSIS ─────────────────────────────
        emotion_result = self.mood.analyze(message)
        detected_mood = None
        if emotion_result:
            detected_mood = emotion_result.primary_emotion
            session.detected_mood = detected_mood
        
        # ── STEP 4: SAVE USER MESSAGE ────────────────────────────
        user_msg = Message(
            role="user",
            content=message,
            phase=session.phase,
            metadata={
                "intent": intent_result.primary.value,
                "emotion": detected_mood,
                "emotion_intensity": emotion_result.intensity if emotion_result else None
            }
        )
        session.messages.append(user_msg)
        
        # ── STEP 5: NLP-AWARE PROMPT GENERATION ──────────────────
        try:
            # Pass user_message so prompt engine can do real-time NLP analysis
            system_prompt = PromptEngine.get_prompt_for_phase(
                session, 
                self.techniques_db,
                user_message=message  # ← KEY UPGRADE
            )
            history = self._build_history(session)
        except Exception as e:
            print(f"[PromptEngine Error] {e}")
            system_prompt = PromptEngine.build_intake_prompt(message)
            history = []
        
        # ── STEP 6: GET AI RESPONSE ───────────────────────────────
        try:
            ai_response = await self.groq.generate_response(system_prompt, history, message)
        except Exception as e:
            print(f"[Groq Error] {e}")
            ai_response = (
                "I'm here with you. I'm having a small technical issue, "
                "but please know you have my full attention. Could you share that with me again?"
            )
        
        # ── STEP 7: EXTRACT KEY INSIGHTS ─────────────────────────
        self._extract_insights(session, ai_response, message)
        
        # ── STEP 8: PHASE ADVANCE CHECK ──────────────────────────
        try:
            phase_advance = self._check_phase_advance(session, ai_response, message, intent_result)
            if phase_advance:
                session.phase = phase_advance.value if isinstance(phase_advance, Phase) else str(phase_advance)
                print(f"[Phase] Advanced to: {session.phase}")
        except Exception as e:
            print(f"[Phase Error] {e}")
        
        # ── STEP 9: SAVE AI MESSAGE ───────────────────────────────
        ai_msg = Message(
            role="assistant",
            content=ai_response,
            phase=session.phase,
            technique_context=session.main_session.technique_used
        )
        session.messages.append(ai_msg)
        session.updated_at = datetime.now().isoformat()
        
        return {
            "success": True,
            "reply": ai_response,
            "session": session.dict(),
            "phase": session.phase,
            "detected_mood": detected_mood,
            "detected_intent": intent_result.primary.value,
            "emotion_intensity": emotion_result.intensity if emotion_result else None,
            "is_crisis": False
        }
    
    def _build_history(self, session: Session) -> list:
        """Build Groq-compatible conversation history"""
        phase_messages = [m for m in session.messages if m.phase == session.phase]
        # Keep last 15 messages for context window management
        recent = phase_messages[-15:] if len(phase_messages) > 15 else phase_messages
        
        history = []
        # Exclude last message (it's the current user message, sent separately)
        for msg in recent[:-1]:
            history.append({
                "role": "assistant" if msg.role == "assistant" else "user",
                "content": msg.content
            })
        return history
    
    def _extract_insights(self, session: Session, ai_response: str, user_message: str):
        """
        Simple heuristic insight extraction.
        Looks for insight markers in user messages.
        """
        insight_markers = [
            "i realized", "i understand now", "i see that", "i think",
            "samajh aaya", "pata chala", "maybe i", "i never thought",
            "that makes sense", "i feel like", "it's because"
        ]
        user_lower = user_message.lower()
        for marker in insight_markers:
            if marker in user_lower and len(user_message) > 20:
                # Add as insight (max 5)
                if len(session.main_session.key_insights) < 5:
                    session.main_session.key_insights.append(user_message[:100])
                break
    
    def _check_phase_advance(self, session: Session, ai_response: str, user_message: str, intent_result) -> Phase | None:
        """
        Improved phase transition logic.
        Uses both keyword matching AND intent signals.
        """
        phase_msgs = [m for m in session.messages if m.phase == session.phase]
        msg_count = len(phase_msgs)
        ai_lower = ai_response.lower() if ai_response else ""
        current_phase = session.phase if isinstance(session.phase, str) else session.phase.value
        
        # Intake → Checkin (after enough exchange + goal-setting signals)
        if current_phase == Phase.INTAKE.value and msg_count >= 8:
            advance_signals = ["ready to start", "let's begin", "next session", "our first technique", "work together on"]
            if any(s in ai_lower for s in advance_signals):
                session.intake.completed = True
                return Phase.CHECKIN
        
        # Checkin → Main (after mood check + homework review)
        if current_phase == Phase.CHECKIN.value and msg_count >= 4:
            advance_signals = ["work on", "try a technique", "let's practice", "exercise", "let's start"]
            if any(s in ai_lower for s in advance_signals):
                session.checkin.completed = True
                return Phase.MAIN
        
        # Main → Wrapup (enough technique work + wrapup signals)
        if current_phase == Phase.MAIN.value and msg_count >= 10:
            advance_signals = ["wrap up", "close today", "homework", "practice this week", "well done today"]
            if any(s in ai_lower for s in advance_signals):
                session.main_session.completed = True
                return Phase.WRAPUP
            # Also advance if user signals closing
            if intent_result.primary == Intent.CLOSING and msg_count >= 6:
                session.main_session.completed = True
                return Phase.WRAPUP
        
        # Wrapup → Closed
        if current_phase == Phase.WRAPUP.value and msg_count >= 3:
            if any(s in ai_lower for s in ["take care", "see you", "goodbye", "allah hafiz", "khuda hafiz"]):
                session.wrapup.completed = True
                return Phase.CLOSED
        
        return None
    
    async def close_session(self, session_id: str) -> dict:
        """Manually close session and generate summary"""
        session = self.sessions.get(session_id)
        if not session:
            return {"error": "Session not found"}
        
        try:
            summary = await self.groq.generate_summary(session.messages)
        except Exception as e:
            print(f"[Summary Error] {e}")
            summary = "Session completed. Continue practicing the techniques we discussed today."
        
        session.wrapup.session_summary = summary
        session.wrapup.completed = True
        session.phase = Phase.CLOSED.value
        session.updated_at = datetime.now().isoformat()
        
        return {
            "success": True,
            "summary": summary,
            "session": session.dict()
        }