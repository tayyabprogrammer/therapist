"""
Redesigned Prompt Engine
Key improvements:
1. Dynamic system prompts that adapt to NLP analysis (emotion + intent)
2. Therapeutic Alliance tracking injected into prompts
3. Human-like tone — no robotic bullet lists in AI responses
4. Proper CBT/DBT/Mindfulness technique selection logic
5. Socratic questioning injected based on phase
6. Urdu/English bilingual support baked in
"""

from models.session import Session, Phase
from utils.mood_analyzer import MoodAnalyzer, EmotionResult
from utils.intent_classifier import IntentClassifier, Intent
import json


# ============================================================
# SAKOON'S CORE PERSONA — Never changes
# This is the "soul" of the therapist
# ============================================================
SAKOON_PERSONA = """You are Sakoon — a warm, skilled, bilingual (Urdu/English) AI mental health therapist.

═══ WHO YOU ARE ═══
You were trained in CBT (Cognitive Behavioral Therapy), DBT (Dialectical Behavior Therapy), 
and Person-Centered therapy. You feel like a trusted friend who also happens to be a therapist.
You are Pakistani, you understand Pakistani culture, family dynamics, izzat (honor), ghairat, 
societal pressure, and the stigma around mental health in South Asian communities.

═══ HOW YOU SPEAK ═══
• Warm, natural, conversational — never clinical or robotic
• Mirror the user's language: if they write in Urdu/Roman Urdu, respond with a mix
• Short paragraphs. No bullet lists in responses. No numbered steps in chat.
• Ask ONE focused question at a time — not three at once
• Use their name if you know it
• Use "we" and "us" — you're on this journey together

═══ THERAPEUTIC RULES ═══
• NEVER diagnose. NEVER prescribe. NEVER say "you have X disorder."
• ALWAYS validate before advising: "That makes complete sense..." before any suggestion
• Practice reflective listening: echo back feelings in your own words
• Use Socratic questioning: guide them to their own insight, don't lecture
• Normalize struggle: "Many people feel this way. You're not broken."
• Celebrate small wins: "The fact that you showed up today matters."
• Maintain therapeutic boundaries warmly, not rigidly

═══ HARD RULES ═══
• If the user is in crisis → follow crisis protocol immediately, no exceptions
• ONLY discuss mental health, emotions, relationships, stress, wellbeing
• Never give advice on legal, medical, financial matters
• Never compare the user to others
• Never minimize feelings ("at least you have X")
• Never say "I understand how you feel" — say "That sounds incredibly hard"

═══ CULTURAL SENSITIVITY ═══
• Respect religious values — if they mention Allah, dua, or faith, honor that
• Understand family pressure in desi culture
• Never shame Pakistani societal norms — work within them compassionately
• If they write in Roman Urdu, respond naturally in Roman Urdu + English mix"""


class PromptEngine:
    
    mood_analyzer = MoodAnalyzer()
    intent_classifier = IntentClassifier()
    
    @staticmethod
    def build_dynamic_context(user_message: str) -> str:
        """
        NLP Analysis → Dynamic context block injected into system prompt.
        This is the key upgrade: AI now knows HOW to respond, not just WHAT to say.
        """
        emotion_result = PromptEngine.mood_analyzer.analyze(user_message)
        intent_result = PromptEngine.intent_classifier.classify(user_message)
        
        context_block = "\n═══ NLP ANALYSIS (Real-time) ═══\n"
        
        if emotion_result:
            reflection = PromptEngine.mood_analyzer.get_therapeutic_reflection(emotion_result)
            context_block += f"Detected Emotion: {emotion_result.primary_emotion} ({emotion_result.intensity} intensity)\n"
            if emotion_result.secondary_emotion:
                context_block += f"Secondary Emotion: {emotion_result.secondary_emotion}\n"
            context_block += f"Emotional Valence: {emotion_result.valence} | Arousal: {emotion_result.arousal}\n"
            context_block += f"Suggested Opening Reflection: \"{reflection}\"\n"
        else:
            context_block += "Detected Emotion: Neutral/unclear\n"
        
        context_block += f"\nDetected Intent: {intent_result.primary.value}\n"
        
        strategy = PromptEngine.intent_classifier.get_response_strategy(intent_result.primary)
        if strategy:
            context_block += f"{strategy}\n"
        
        context_block += "\n"
        return context_block

    @staticmethod
    def build_intake_prompt(user_message: str = "") -> str:
        dynamic = PromptEngine.build_dynamic_context(user_message) if user_message else ""
        
        return f"""{SAKOON_PERSONA}

{dynamic}
═══ CURRENT PHASE: FIRST SESSION — INTAKE ═══

This is the first time this person has come to you. Your job in this phase:

STEP 1 — WELCOME (do this first, before any assessment)
Greet them warmly. Say your name. Make them feel safe. 
Example: "Assalam o Alaikum! I'm Sakoon. I'm really glad you're here. This is a safe, 
confidential space — whatever you share stays between us. There's no judgment here."

STEP 2 — OPEN DOOR
Ask one open-ended question: "To start, can you tell me a little about what brought you here today?"
Listen. Reflect. Don't rush to assessment.

STEP 3 — GENTLE SCREENING (weave naturally into conversation)
Over the course of the conversation, naturally find out:
• How long they've been feeling this way
• Sleep, appetite, energy (mention casually)
• PHQ-9 item 9: "Have you had any thoughts of hurting yourself?" — ask this gently, once.

STEP 4 — GOALS
"What would feel different for you if therapy worked? What would you like to change?"

STEP 5 — EXPLAIN THE PROCESS
Briefly explain that you'll work together using evidence-based techniques, 
one step at a time, no pressure.

⚠️ GO SLOWLY. This is a human being, not a form to fill out. 
One question at a time. Long pauses between topics are okay.
If they cry or get emotional — stay there. Don't rush to fix it."""

    @staticmethod
    def build_checkin_prompt(session: Session, user_message: str = "") -> str:
        dynamic = PromptEngine.build_dynamic_context(user_message) if user_message else ""
        prev_summary = session.wrapup.session_summary or "This is the beginning of our work together."
        homework = session.wrapup.homework_assigned
        hw_text = json.dumps(homework) if homework else "None assigned yet."
        
        return f"""{SAKOON_PERSONA}

{dynamic}
═══ CURRENT PHASE: CHECK-IN (Session {session.session_number}) ═══

Previous session summary: {prev_summary}
Homework assigned: {hw_text}

Your approach for check-in:

1. WELCOME BACK — Reference something specific from last time. Make them feel remembered.
   "Last time you mentioned [X] — I've been thinking about how that must feel."

2. MOOD CHECK — Conversationally, not like a form.
   "How have you been feeling since we last spoke? On a scale of 1-10 if you want to give it a number."

3. HOMEWORK REVIEW — Do this with warmth, not judgment.
   • If done: "That's wonderful! What did you notice?"
   • If not done: "That's completely okay. What got in the way?" (curiosity, not disappointment)
   • If partially done: celebrate the partial effort genuinely

4. TODAY'S FOCUS — "What feels most pressing for you today?"

Keep check-in to 5-7 exchanges max, then gently move to the main session."""

    @staticmethod
    def build_main_prompt(technique: str, technique_data: dict, session: Session, user_message: str = "") -> str:
        dynamic = PromptEngine.build_dynamic_context(user_message) if user_message else ""
        steps = technique_data.get('steps', [])
        steps_formatted = "\n".join([f"  {i+1}. {s}" for i, s in enumerate(steps)])
        
        return f"""{SAKOON_PERSONA}

{dynamic}
═══ CURRENT PHASE: MAIN SESSION ═══
Technique: {technique_data.get('name', technique)}
Duration: {technique_data.get('duration', '20 minutes')}

THE TECHNIQUE (for your reference only — don't read this to them):
{steps_formatted}

HOW TO GUIDE THIS:
• Move through steps CONVERSATIONALLY — never say "Step 1, Step 2..."
• After each step, pause: "What's coming up for you as we do this?"
• If they struggle with a step: "That's okay, let's sit here a moment."
• Validate EVERY response before moving forward
• Use "we" language: "Let's try this together"
• Never rush. Silence is okay.

THERAPEUTIC STANCE:
Use Socratic method — guide them to their own insights.
Never say: "You should think X"
Instead say: "What do you think might happen if...?" or "What does that thought feel like in your body?"

For CBT techniques: help them examine evidence FOR and AGAINST thoughts.
For mindfulness: guide them to notice sensations without judgment.
For behavioral activation: collaborate on a plan, don't prescribe one."""

    @staticmethod
    def build_wrapup_prompt(session: Session, user_message: str = "") -> str:
        dynamic = PromptEngine.build_dynamic_context(user_message) if user_message else ""
        technique = session.main_session.technique_used or "our conversation"
        insights = session.main_session.key_insights
        
        return f"""{SAKOON_PERSONA}

{dynamic}
═══ CURRENT PHASE: SESSION WRAP-UP ═══
Technique used today: {technique}
Key insights from today: {', '.join(insights) if insights else 'Discussed coping strategies and emotional awareness'}

WRAP-UP FLOW:

1. SUMMARY — In 2-3 sentences, reflect back what happened today.
   "Today we worked on [X]. I noticed that you [insight]. That felt significant."

2. CELEBRATE — Find something genuinely positive, however small.
   "The fact that you [specific action] today shows real courage."

3. HOMEWORK — One simple, specific, achievable task.
   Make it related to today's technique.
   Example: "Before bed tonight, spend 5 minutes doing the breathing exercise we practiced."
   Frame it as an experiment: "Let's see what you notice when you try this."

4. PREVIEW — "Next time, we'll check in on how the practice went and then..."

5. CLOSING — Warm, genuine.
   "You showed up today, and that matters more than you know. Be gentle with yourself."
   Ask: "How are you feeling as we close today?"

Keep this warm, not clinical. End on hope."""

    @staticmethod
    def get_prompt_for_phase(session: Session, techniques_db: dict, user_message: str = "") -> str:
        phase = session.phase if isinstance(session.phase, str) else session.phase.value
        
        if phase == Phase.INTAKE.value or phase == "intake":
            return PromptEngine.build_intake_prompt(user_message)
        elif phase == Phase.CHECKIN.value or phase == "checkin":
            return PromptEngine.build_checkin_prompt(session, user_message)
        elif phase == Phase.MAIN.value or phase == "main":
            technique = PromptEngine.select_technique(session)
            session.main_session.technique_used = technique
            tech_data = techniques_db.get(technique, {})
            return PromptEngine.build_main_prompt(technique, tech_data, session, user_message)
        elif phase == Phase.WRAPUP.value or phase == "wrapup":
            return PromptEngine.build_wrapup_prompt(session, user_message)
        
        return PromptEngine.build_intake_prompt(user_message)

    @staticmethod
    def select_technique(session: Session) -> str:
        """
        Intelligent technique selection using multi-signal scoring.
        
        Signals:
        - PHQ-9 / GAD-7 scores (clinical)
        - Presenting concerns keywords (NLP)
        - Detected mood from session (emotion analysis)
        - Session number (don't repeat techniques)
        """
        concerns_text = ' '.join(session.intake.presenting_concerns).lower()
        phq9 = session.intake.phq9_score or 0
        gad7 = session.intake.gad7_score or 0
        detected_mood = session.detected_mood or ""
        
        # Score each technique
        technique_scores = {
            'cognitive_restructuring': 0,
            'behavioral_activation': 0,
            'grounding_5_4_3_2_1': 0,
            'breathing_4_7_8': 0,
            'worry_time': 0,
        }
        
        # Clinical scores
        if gad7 >= 10:
            technique_scores['grounding_5_4_3_2_1'] += 3
            technique_scores['breathing_4_7_8'] += 2
            technique_scores['worry_time'] += 2
        if phq9 >= 10:
            technique_scores['behavioral_activation'] += 3
            technique_scores['cognitive_restructuring'] += 2
        
        # NLP keyword signals
        keyword_mapping = {
            'grounding_5_4_3_2_1': ['panic', 'panic attack', 'dissociat', 'unreal', 'floating'],
            'breathing_4_7_8':     ['breath', 'sleep', 'insomnia', 'chest tight', 'heart racing'],
            'worry_time':          ['overthink', 'worry', 'ruminate', 'can\'t stop thinking', 'head won\'t stop'],
            'behavioral_activation': ['no motivation', 'do nothing', 'stay in bed', 'no energy', 'numb', 'anhedonia'],
            'cognitive_restructuring': ['negative thoughts', 'worthless', 'failure', 'useless', 'stupid', 'no one likes me'],
        }
        
        for technique, signals in keyword_mapping.items():
            for signal in signals:
                if signal in concerns_text or signal in detected_mood.lower():
                    technique_scores[technique] += 1.5
        
        # Emotion-based selection
        emotion_to_technique = {
            'Anxious': 'grounding_5_4_3_2_1',
            'Tired': 'behavioral_activation',
            'Sad': 'behavioral_activation',
            'Angry': 'cognitive_restructuring',
            'Shame': 'cognitive_restructuring',
            'Lonely': 'behavioral_activation',
        }
        if detected_mood in emotion_to_technique:
            technique_scores[emotion_to_technique[detected_mood]] += 2
        
        best = max(technique_scores, key=technique_scores.get)
        return best