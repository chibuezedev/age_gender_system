import threading


from explainability.health_schema import CONDITION_TITLES, HYPERTENSION_NOTE, METHOD_NAMES

_TASKS = ("fatigue", "stress", "skin")


def _level(val, higher_is_better=False):
    """Spoken level of a 0-100 score; 'not available' when it is None."""
    if val is None:
        return "not available"
    if higher_is_better:
        return "poor" if val < 40 else "fair" if val < 70 else "good"
    return "low" if val < 40 else "moderate" if val < 70 else "high"


def _pct(val):
    return "not available" if val is None else f"{val:.0f}%"


def _cnn_phrase(entry):
    """Spoken phrase for a learned-model result, e.g. 'fatigued, 74 percent'."""
    c = (entry or {}).get("cnn")
    if not c:
        return "unavailable"
    rel = ", low reliability" if c.get("low_reliability") else ""
    return f"{c['display_label'].lower()}, {c['confidence']*100:.0f} percent{rel}"


def _learned_summary(h, sep="; "):
    """'Learned model: Fatigue: fatigued, 74 percent; Stress: ...; Skin Condition: ...'"""
    parts = [f"{CONDITION_TITLES[t]}: {_cnn_phrase(h.get(t))}" for t in _TASKS]
    return f"{METHOD_NAMES['cnn']}: " + sep.join(parts)


def _geo_score(entry):
    """Geometry score of a condition as a 0-100 percentage, or None if not available."""
    g = (entry or {}).get("geometry")
    if not g or g.get("label_or_score") is None:
        return None
    return g["label_or_score"] * 100


class VoiceNarrator:
    def __init__(self, rate: int = 170, volume: float = 0.9):
        self.rate = rate
        self.volume = volume
        self.voice_id = None
        self._lock = threading.Lock()

        # Detect voice once
        try:
            import pyttsx3

            eng = pyttsx3.init()
            voices = eng.getProperty("voices")
            for voice in voices:
                if "female" in voice.name.lower() or "zira" in voice.name.lower():
                    self.voice_id = voice.id
                    break
            eng.stop()
            del eng
        except Exception:
            pass

    def speak(self, text: str, blocking: bool = False):
        if blocking:
            self._do_speak(text)
        else:
            t = threading.Thread(target=self._do_speak, args=(text,), daemon=True)
            t.start()

    def _do_speak(self, text: str):
        with self._lock:  # prevent overlapping speech
            try:
                import pyttsx3

                eng = pyttsx3.init()
                eng.setProperty("rate", self.rate)
                eng.setProperty("volume", self.volume)
                if self.voice_id:
                    eng.setProperty("voice", self.voice_id)
                eng.say(text)
                eng.runAndWait()
                eng.stop()
                del eng
            except Exception as e:
                print(f"[VoiceNarrator] Error: {e}")

    def stop(self):
        pass  # engine is created fresh each time

    def generate_report(self, results: dict) -> str:
        age = results["age"]
        gender = results["gender"]
        conf = results["gender_confidence"]
        h = results["health"]
        o = results.get("other_markers", {})

        if age < 13:
            age_group = "a child"
        elif age < 20:
            age_group = "a teenager"
        elif age < 30:
            age_group = "a young adult"
        elif age < 50:
            age_group = "a middle-aged adult"
        elif age < 65:
            age_group = "a mature adult"
        else:
            age_group = "a senior adult"

        intro = (
            f"Analysis complete. "
            f"The subject appears to be {age_group}, "
            f"approximately {age} years old. "
            f"Gender prediction is {gender} with {conf} percent confidence. "
            f"{_learned_summary(h)}. "
        )
        if o.get("unavailable_all"):
            return (intro + f"{METHOD_NAMES['geometry']}: {o['unavailable_all']}. "
                    f"This is not a medical diagnosis.")

        notes = o.get("notes", {})
        symmetry = o.get("facial_symmetry")
        symmetry_text = (f"{symmetry:.0f} percent" if symmetry is not None
                         else notes.get("facial_symmetry", "not available").lower())
        mood = o.get("mood_score")
        mood_text = ("not available" if mood is None else
                     f"{mood:.0f} percent, dominant emotion {o.get('top_emotion')}")
        bp_label = o.get("hypertension_risk_label")
        bp_text = bp_label.lower() if bp_label else "not available"

        return (
            intro
            + f"{METHOD_NAMES['geometry']}: fatigue is {_level(_geo_score(h.get('fatigue')))}, "
            f"stress is {_level(_geo_score(h.get('stress')))}, "
            f"skin condition is {_level(_geo_score(h.get('skin')))}. "
            f"Eye strain is {_level(o.get('eye_strain'))}. "
            f"Facial symmetry is {symmetry_text}. "
            f"Mood, from expression, is {mood_text}. "
            f"Hypertension risk is {bp_text}. "
            f"This is experimental and not a blood pressure measurement. "
            f"Overall wellness is {_level(o.get('wellness_score'), higher_is_better=True)}. "
            f"This is not a medical diagnosis."
        )


class LLMExplainer:
    """
    Free LLM explanation using mlvoca.com free API (no key needed)
    with Ollama local fallback, then rule-based fallback.
    """

    FREE_API_URL = "https://mlvoca.com/api/generate"

    def __init__(self, api_key=None):
        self.available = True
        self._ollama_available = False
        try:
            import ollama

            ollama.chat(
                model="llama3.2:1b", messages=[{"role": "user", "content": "hi"}]
            )
            self._ollama_available = True
        except Exception:
            print("[LLMExplainer]...")

    def explain(self, results: dict) -> str:
        # if self._ollama_available:
        #     return self._explain_ollama(results)
        # return self._explain_free_api(results)
        return self._explain_ollama(results)

    def _explain_free_api(self, results: dict) -> str:
        """Uses mlvoca.com free API — no key needed."""
        try:
            import json

            import requests

            prompt = self._build_prompt(results)
            response = requests.post(
                self.FREE_API_URL,
                json={"model": "tinyllama", "prompt": prompt, "stream": False},
                timeout=15,
            )
            if response.status_code == 200:
                text = ""
                for line in response.text.strip().split("\n"):
                    try:
                        chunk = json.loads(line)
                        text += chunk.get("response", "")
                        if chunk.get("done"):
                            break
                    except Exception:
                        continue
                if text.strip():
                    return text.strip()
        except Exception:
            return self._fallback_explanation(results)

    def _explain_ollama(self, results: dict) -> str:
        """Uses local Ollama model."""
        try:
            import ollama

            response = ollama.chat(
                model="llama3.2:1b",
                messages=[{"role": "user", "content": self._build_prompt(results)}],
            )
            return response["message"]["content"].strip()
        except Exception:
            return self._fallback_explanation(results)

    def _build_prompt(self, results: dict) -> str:
        h = results["health"]
        o = results.get("other_markers", {})
        return (
            f"You are a health analysis AI. Give a 2-sentence professional summary:\n"
            f"Age: {results['age']} years, Gender: {results['gender']} "
            f"({results['gender_confidence']}% confidence)\n"
            f"{_learned_summary(h)}.\n"
            f"{METHOD_NAMES['geometry']} scores: fatigue {_pct(_geo_score(h.get('fatigue')))}, "
            f"stress {_pct(_geo_score(h.get('stress')))}, "
            f"skin condition {_pct(_geo_score(h.get('skin')))}, "
            f"eye strain {_pct(o.get('eye_strain'))}.\n"
            f"Mood (expression): {o.get('top_emotion') or 'not available'}, "
            f"Hypertension Risk ({HYPERTENSION_NOTE}): "
            f"{o.get('hypertension_risk_label') or 'not available'}, "
            f"Wellness: {_pct(o.get('wellness_score'))}\n"
            f"Be concise and factual. No bullet points. "
            f"State that this is not a medical diagnosis."
        )

    def _fallback_explanation(self, results: dict) -> str:
        age = results["age"]
        gender = results["gender"]
        h = results["health"]
        o = results.get("other_markers", {})
        notes = o.get("notes", {})
        wellness = o.get("wellness_score")
        fatigue = _geo_score(h.get("fatigue"))
        stress = _geo_score(h.get("stress"))
        symmetry = o.get("facial_symmetry")
        emotion = o.get("top_emotion")
        bp = o.get("hypertension_risk_label")

        explanation = (
            f"The model predicts this person is approximately {age} years old "
            f"and identifies them as {gender}. "
        )
        if o.get("unavailable_all"):
            explanation += f"{METHOD_NAMES['geometry']}: {o['unavailable_all']}. "
        else:
            if wellness is None:
                explanation += "Overall wellness: not available. "
            elif wellness > 70:
                explanation += f"Overall wellness appears good at {wellness:.0f}%. "
            elif wellness > 40:
                explanation += f"Overall wellness is moderate at {wellness:.0f}%. "
            else:
                explanation += f"Some health concerns detected. Wellness: {wellness:.0f}%. "
            if fatigue is not None and fatigue > 60:
                explanation += "Elevated fatigue present. "
            if stress is not None and stress > 60:
                explanation += "Elevated stress detected. "
            explanation += f"Dominant emotion: {emotion or 'not available'}. "
            explanation += (f"Hypertension risk ({HYPERTENSION_NOTE}): "
                            f"{bp or 'not available'}. ")
            explanation += "Facial symmetry: " + (
                f"{symmetry:.0f}%. " if symmetry is not None
                else f"{notes.get('facial_symmetry', 'not available')}. ")
        explanation += (
            f"{_learned_summary(h)}. "
            f"Not a medical diagnosis."
        )
        return explanation
