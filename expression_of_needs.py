"""
main.py - Chatbot de clarification des besoins de recrutement (backend LLM, terminal).

Principe :
- La logique métier (rôle, règles, formats) est dans prompt.txt.
- Ce fichier gère : appel API, mémoire, fusion de l'état, validation JSON,
  garde-fous, boucle terminal et génération de job_description.json.
- L'ÉTAT (informations collectées) est détenu par Python, pas par le LLM.
  Le LLM renvoie seulement des mises à jour (deltas) que Python fusionne.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import requests
from dotenv import load_dotenv

# --------------------------------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")

API_URL = os.getenv("LLM_API_URL", "https://ai-gateway.etic-club.com/v1/chat/completions")
MODEL = os.getenv("LLM_MODEL", "ai-grid/Qwen/Qwen4-35B-A3B")
API_KEY = os.getenv("LLM_API_KEY")  # jamais écrite dans le code
DEBUG = os.getenv("DEBUG", "0") == "1"

TEMPERATURE = 0.3          # bas : on veut du JSON stable
TIMEOUT_S = 60             # timeout d'un appel HTTP
MAX_HTTP_RETRIES = 3       # timeouts / erreurs réseau / 429 / 5xx
MAX_JSON_RETRIES = 3       # réponses JSON mal formées ou invalides
HISTORY_WINDOW = 8         # nombre de messages récents renvoyés au LLM

OUTPUT_FILE = BASE_DIR / "job_description.json"
SNAPSHOT_FILE = BASE_DIR / "session_state.json"  # simple sauvegarde de debug


class LLMError(Exception):
    """Erreur d'appel API ou de réponse LLM inexploitable."""


# --------------------------------------------------------------------------
# 2. ÉTAT DE LA CONVERSATION
# --------------------------------------------------------------------------
SCALAR_FIELDS = [
    "titre_poste", "probleme_a_resoudre", "type_contrat", "niveau_experience",
    "formation_requise", "contexte_equipe", "contraintes",
]
LIST_FIELDS = ["missions", "responsabilites_quotidiennes"]
SKILL_FIELDS = ["competences_techniques", "competences_comportementales"]
VALID_CATEGORIES = {"MUST_HAVE", "NICE_TO_HAVE", "A_CLASSIFIER"}


def empty_state() -> dict:
    state = {f: None for f in SCALAR_FIELDS}
    state.update({f: [] for f in LIST_FIELDS + SKILL_FIELDS})
    return state


@dataclass
class Session:
    prompt: str
    state: dict = field(default_factory=empty_state)
    history: list = field(default_factory=list)          # [{"role","content"}]
    asked_questions: list = field(default_factory=list)
    phase: str = "COLLECTE"                              # COLLECTE | VALIDATION | GENERATION
    pending: list = field(default_factory=list)          # messages non analysés (incident technique)
    fallback_target: object = None                       # champ visé par la dernière question de secours


def _norm(text) -> str:
    """Normalisation simple pour comparer des textes (casse, ponctuation)."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", str(text).lower())).strip()


def _to_bool(value):
    """Convertit une réponse du LLM en True / False / None (inconnu)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        t = value.strip().lower()
        if t in ("true", "oui", "yes", "vrai"):
            return True
        if t in ("false", "non", "no", "faux"):
            return False
    return None


def classify(skill: dict) -> str:
    """
    Règle de décision (calculée par Python, jamais par le LLM) :
      1. Nécessaire dès le premier jour                      -> MUST_HAVE
      2. Pas nécessaire le jour 1 et NON apprenable ensuite  -> MUST_HAVE
      3. Pas nécessaire le jour 1, apprenable, formation possible    -> NICE_TO_HAVE
      4. Pas nécessaire le jour 1, apprenable, mais AUCUNE ressource pour former -> MUST_HAVE
      Une réponse manquante -> A_CLASSIFIER (le chatbot doit encore la demander).
    """
    day1, learnable, training = skill["jour1"], skill["apprenable"], skill["formation"]
    if day1 is None:
        return "A_CLASSIFIER"
    if day1:
        return "MUST_HAVE"
    if learnable is None:
        return "A_CLASSIFIER"
    if not learnable:
        return "MUST_HAVE"
    if training is None:
        return "A_CLASSIFIER"
    return "NICE_TO_HAVE" if training else "MUST_HAVE"


def _missing_answers(skill: dict) -> list:
    """Questions de classification encore sans réponse pour cette compétence."""
    if skill["jour1"] is None:
        return ["nécessaire dès le premier jour ?"]
    if skill["jour1"]:
        return []
    out = []
    if skill["apprenable"] is None:
        out.append("apprenable après le recrutement (et en combien de temps) ?")
    if skill["apprenable"] is not False and skill["formation"] is None:
        out.append("l'entreprise peut-elle former sur cette compétence ?")
    return out


def _refresh_skill(skill: dict) -> None:
    """Recalcule la catégorie et construit la justification à partir des réponses du manager."""
    skill["categorie"] = classify(skill)
    if skill["categorie"] == "A_CLASSIFIER":
        skill["justification"] = ""
        return
    if skill["jour1"]:
        parts = ["indispensable dès le premier jour"]
    else:
        parts = ["pas nécessaire dès le premier jour"]
        if skill["apprenable"]:
            delay = f" ({skill['delai_apprentissage']})" if skill["delai_apprentissage"] else ""
            parts.append("apprenable après le recrutement" + delay)
            parts.append("formation possible en interne" if skill["formation"]
                         else "aucune ressource pour former")
        else:
            parts.append("difficile à acquérir après le recrutement")
    if skill["niveau_requis"]:
        parts.append(f"niveau requis : {skill['niveau_requis']}")
    skill["justification"] = " ; ".join(parts)


def _upsert_skill(skills: list, raw) -> None:
    """Ajoute une compétence ou met à jour celle qui porte le même nom, puis recalcule sa catégorie."""
    if isinstance(raw, str):
        raw = {"nom": raw}
    if not isinstance(raw, dict) or not str(raw.get("nom") or "").strip():
        return
    name = str(raw["nom"]).strip()
    skill = next((x for x in skills if _norm(x["nom"]) == _norm(name)), None)
    if skill is None:
        skill = {"nom": name, "niveau_requis": "", "jour1": None, "apprenable": None,
                 "delai_apprentissage": "", "formation": None,
                 "categorie": "A_CLASSIFIER", "justification": ""}
        skills.append(skill)
    for key in ("jour1", "apprenable", "formation"):
        value = _to_bool(raw.get(key))
        if value is not None:
            skill[key] = value
    for key in ("niveau_requis", "delai_apprentissage"):
        text = str(raw.get(key) or "").strip()
        if text:
            skill[key] = text
    _refresh_skill(skill)


def apply_updates(state: dict, data: dict) -> None:
    """Fusionne les mises à jour (deltas) du LLM dans l'état. Aucune info n'est écrasée par du vide."""
    updates = data.get("mises_a_jour")
    if isinstance(updates, dict):
        for fld, value in updates.items():
            if value in (None, "", [], {}):
                continue
            if fld in SCALAR_FIELDS:
                state[fld] = value.strip() if isinstance(value, str) else str(value)
            elif fld in LIST_FIELDS:
                items = value if isinstance(value, list) else [value]
                known = {_norm(x) for x in state[fld]}
                for item in items:
                    item = str(item).strip()
                    if item and _norm(item) not in known:
                        state[fld].append(item)
                        known.add(_norm(item))
            elif fld in SKILL_FIELDS:
                for raw in (value if isinstance(value, list) else [value]):
                    _upsert_skill(state[fld], raw)
            # champs inconnus : ignorés volontairement

    deletions = data.get("suppressions")
    if isinstance(deletions, list):
        for d in deletions:
            if not isinstance(d, dict):
                continue
            fld, value = d.get("champ"), d.get("valeur")
            if fld in SCALAR_FIELDS:
                state[fld] = None
            elif fld in LIST_FIELDS and value:
                state[fld] = [x for x in state[fld] if _norm(x) != _norm(value)]
            elif fld in SKILL_FIELDS and value:
                state[fld] = [s for s in state[fld] if _norm(s["nom"]) != _norm(value)]


def missing_fields(state: dict) -> list:
    """Informations obligatoires encore manquantes (calculé par Python, pas par le LLM)."""
    missing = []
    if not state["titre_poste"]:
        missing.append("titre_poste")
    if not state["probleme_a_resoudre"]:
        missing.append("probleme_a_resoudre")
    if not state["missions"]:
        missing.append("missions (au moins une)")
    if not state["responsabilites_quotidiennes"]:
        missing.append("responsabilites_quotidiennes (au moins une)")
    if not state["competences_techniques"]:
        missing.append("competences_techniques (au moins une)")
    if not state["competences_comportementales"]:
        missing.append("competences_comportementales (au moins une)")
    if not state["niveau_experience"]:
        missing.append("niveau_experience")
    for fld in ("type_contrat", "formation_requise", "contexte_equipe", "contraintes"):
        if not state[fld]:
            missing.append(fld)
    all_skills = state["competences_techniques"] + state["competences_comportementales"]
    for s in all_skills:
        if s["categorie"] == "A_CLASSIFIER":
            missing.append(f"classification de « {s['nom']} » : demander " + " puis ".join(_missing_answers(s)))
    if all_skills and not any(s["categorie"] == "MUST_HAVE" for s in all_skills):
        missing.append("au moins une compétence MUST_HAVE")
    return missing


# --------------------------------------------------------------------------
# 3. APPEL LLM + EXTRACTION / VALIDATION JSON
# --------------------------------------------------------------------------
def call_llm(messages: list, max_tokens: int = 1500) -> str:
    """Appel HTTP à l'API. Retente sur timeout / réseau / 429 / 5xx. Retourne le texte brut."""
    if not API_KEY:
        raise LLMError("LLM_API_KEY absente")
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages, "temperature": TEMPERATURE, "max_tokens": max_tokens}
    if os.getenv("LLM_DISABLE_THINKING") == "1":  # accélère les modèles Qwen "thinking" (si la gateway l'accepte)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    last_error = "inconnue"

    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            resp = requests.post(API_URL, headers=headers, json=payload, timeout=TIMEOUT_S)
        except (requests.Timeout, requests.ConnectionError) as exc:
            last_error = f"réseau ou timeout ({exc.__class__.__name__})"
        else:
            if resp.status_code == 200:
                try:
                    return resp.json()["choices"][0]["message"]["content"] or ""
                except (ValueError, KeyError, IndexError, TypeError):
                    raise LLMError(f"Réponse API inattendue : {resp.text[:300]}")
            if resp.status_code in (401, 403):
                raise LLMError("Clé API refusée (401/403). Vérifiez LLM_API_KEY dans le fichier .env.")
            if resp.status_code == 429 or resp.status_code >= 500:
                last_error = f"HTTP {resp.status_code}"
            else:
                raise LLMError(f"Erreur API HTTP {resp.status_code} : {resp.text[:300]}")
        if attempt < MAX_HTTP_RETRIES:
            time.sleep(attempt)  # 1 s, 2 s : courte pause puis nouvelle tentative silencieuse
    raise LLMError(f"API injoignable après {MAX_HTTP_RETRIES} tentatives ({last_error}).")


def extract_json(text: str) -> dict:
    """Extrait le premier objet JSON d'un texte (gère <think>, ```json, texte parasite)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    if start == -1:
        raise ValueError("aucun objet JSON trouvé")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("objet JSON incomplet")


def validate_turn(data, allowed: set):
    """Retourne None si la réponse est valide, sinon un message d'erreur destiné au LLM."""
    if not isinstance(data, dict):
        return "la réponse doit être un objet JSON"
    action = data.get("action")
    if action not in allowed:
        return f"« action » doit valoir l'une de {sorted(allowed)} (reçu : {action!r})"
    if action == "poser_question":
        question = str(data.get("question") or "").strip()
        if not question:
            return "« question » est obligatoire quand action = poser_question"
        if question.count("?") > 1:
            return "une seule question à la fois (une seule marque « ? »)"
        if data.get("hors_sujet") is True and not str(data.get("message") or "").strip():
            return "« message » est obligatoire quand hors_sujet = true (une courte phrase)"
    if action == "corriger" and not (data.get("mises_a_jour") or data.get("suppressions")):
        return "action = corriger exige des « mises_a_jour » ou « suppressions » non vides"
    if action == "generer_fiche" and not isinstance(data.get("fiche_de_poste"), dict):
        return "« fiche_de_poste » doit être un objet JSON"
    return None


# --------------------------------------------------------------------------
# 4. CONSTRUCTION DU CONTEXTE ENVOYÉ AU LLM
# --------------------------------------------------------------------------
def dynamic_context(session: Session, note: str = "") -> str:
    """Bloc ajouté au prompt système à CHAQUE appel : état, manques, questions déjà posées."""
    missing = missing_fields(session.state)
    asked = session.asked_questions[-15:]
    parts = [
        "=== CONTEXTE DYNAMIQUE (généré par le programme, fait foi) ===",
        f"PHASE : {session.phase}",
        "ÉTAT ACTUEL DES INFORMATIONS :",
        json.dumps(session.state, ensure_ascii=False, separators=(",", ":")),
        "INFORMATIONS OBLIGATOIRES ENCORE MANQUANTES :",
        "\n".join(f"- {m}" for m in missing) if missing else "(aucune)",
        "QUESTIONS DÉJÀ POSÉES (ne jamais les reposer) :",
        "\n".join(f"{i}. {q}" for i, q in enumerate(asked, 1)) if asked else "(aucune)",
    ]
    if note:
        parts += ["CONSIGNE SPÉCIALE DU PROGRAMME :", note]
    return "\n".join(parts)


def build_messages(session: Session, user_text: str, note: str = "") -> list:
    # Un seul message "system" (prompt + contexte dynamique) : compatible avec tous les templates de chat.
    system = session.prompt + "\n\n" + dynamic_context(session, note)
    recent = session.history[-HISTORY_WINDOW:]
    while recent and recent[0]["role"] != "user":
        recent = recent[1:]
    return [{"role": "system", "content": system}] + recent + [{"role": "user", "content": user_text}]


def llm_turn(session: Session, user_text: str, allowed: set, note: str = "", max_tokens: int = 1500) -> dict:
    """Un tour LLM : appel, extraction JSON, validation, relance si JSON invalide."""
    messages = build_messages(session, user_text, note)
    for _ in range(MAX_JSON_RETRIES + 1):
        raw = call_llm(messages, max_tokens)
        try:
            data = extract_json(raw)
            error = validate_turn(data, allowed)
        except ValueError as exc:  # inclut json.JSONDecodeError
            data, error = None, f"JSON invalide ({exc})"
        if error is None:
            if DEBUG:
                print(f"[debug] completude={data.get('completude')}")
            return data
        if DEBUG:
            print(f"[debug] réponse rejetée : {error}")
        messages = messages + [
            {"role": "assistant", "content": raw[:2000]},
            {"role": "user", "content": f"ERREUR : {error}. Renvoie UNIQUEMENT l'objet JSON valide "
                                        "conforme au format demandé, sans aucun texte autour."},
        ]
    raise LLMError("Le LLM n'a pas produit de JSON valide après plusieurs essais.")


# --------------------------------------------------------------------------
# 5. AFFICHAGE, RÉCAPITULATIF, FICHE FINALE
# --------------------------------------------------------------------------
def print_bot(text: str) -> None:
    print(f"\nAssistant > {text}\n")


def _skill_line(skill: dict) -> str:
    """Une compétence avec les 3 réponses du manager (jour 1 / apprentissage / formation)."""
    yn = lambda v: "oui" if v else "non"
    head = skill["nom"] + (f" (niveau : {skill['niveau_requis']})" if skill["niveau_requis"] else "")
    details = []
    if skill["jour1"] is not None:
        details.append(f"nécessaire dès le jour 1 : {yn(skill['jour1'])}")
    if skill["jour1"] is False and skill["apprenable"] is not None:
        delay = f" ({skill['delai_apprentissage']})" if skill["apprenable"] and skill["delai_apprentissage"] else ""
        details.append(f"apprenable après recrutement : {yn(skill['apprenable'])}{delay}")
    if skill["jour1"] is False and skill["formation"] is not None:
        details.append(f"formation en interne : {yn(skill['formation'])}")
    return head + (" - " + " ; ".join(details) if details else "")


def format_recap(state: dict) -> str:
    """Récapitulatif construit par Python à partir de l'état (aucune hallucination possible)."""
    def val(v):
        return v if v else "(non précisé)"

    lines = ["", "=" * 62, " RÉCAPITULATIF DE VOTRE BESOIN DE RECRUTEMENT", "=" * 62,
             f"Poste               : {val(state['titre_poste'])}",
             f"Problème à résoudre : {val(state['probleme_a_resoudre'])}",
             f"Type de contrat     : {val(state['type_contrat'])}",
             f"Niveau d'expérience : {val(state['niveau_experience'])}",
             f"Formation           : {val(state['formation_requise'])}",
             f"Équipe / contexte   : {val(state['contexte_equipe'])}",
             f"Contraintes         : {val(state['contraintes'])}"]
    for title, key in (("Missions", "missions"), ("Responsabilités quotidiennes", "responsabilites_quotidiennes")):
        lines.append(f"\n{title} :")
        lines += [f"  - {x}" for x in state[key]] or ["  (non précisé)"]
    lines.append("")
    lines.append("CLASSIFICATION DES COMPÉTENCES")
    lines.append("-" * 62)
    blocks = (("INDISPENSABLES DÈS LE RECRUTEMENT (MUST-HAVE)", "MUST_HAVE"),
              ("ACQUÉRABLES APRÈS LE RECRUTEMENT (NICE-TO-HAVE)", "NICE_TO_HAVE"),
              ("NON CLASSÉES (informations manquantes)", "A_CLASSIFIER"))
    for label, cat in blocks:
        tech = [x for x in state["competences_techniques"] if x["categorie"] == cat]
        soft = [x for x in state["competences_comportementales"] if x["categorie"] == cat]
        if not tech and not soft and cat == "A_CLASSIFIER":
            continue
        lines.append(f"\n{label}")
        if not tech and not soft:
            lines.append("  (aucune)")
        for title, items in (("Techniques", tech), ("Comportementales", soft)):
            if items:
                lines.append(f"  {title} :")
                lines += [f"    * {_skill_line(x)}" for x in items]
    lines.append("=" * 62)
    return "\n".join(lines)


def _group_skills(skills: list) -> dict:
    def pick(cat):
        return [{"nom": s["nom"], "niveau_requis": s["niveau_requis"],
                 "necessaire_jour1": s["jour1"], "apprenable_apres_recrutement": s["apprenable"],
                 "delai_apprentissage": s["delai_apprentissage"], "formation_interne": s["formation"],
                 "justification": s["justification"]}
                for s in skills if s["categorie"] == cat]
    return {"must_have": pick("MUST_HAVE"), "nice_to_have": pick("NICE_TO_HAVE"),
            "non_classees": pick("A_CLASSIFIER")}


def assemble_job_description(state: dict, fiche: dict) -> dict:
    """Fiche finale = texte rédigé par le LLM + données et classification issues de l'ÉTAT (non modifiables)."""
    return {
        "intitule": fiche.get("intitule") or state["titre_poste"],
        "resume_du_besoin": fiche.get("resume_du_besoin") or state["probleme_a_resoudre"],
        "type_contrat": state["type_contrat"],
        "missions_principales": fiche.get("missions_principales") or state["missions"],
        "responsabilites_quotidiennes": fiche.get("responsabilites_quotidiennes") or state["responsabilites_quotidiennes"],
        "competences_techniques": _group_skills(state["competences_techniques"]),
        "competences_comportementales": _group_skills(state["competences_comportementales"]),
        "niveau_experience": state["niveau_experience"],
        "formation_requise": state["formation_requise"],
        "contexte_equipe": state["contexte_equipe"],
        "contraintes": state["contraintes"],
        "profil_recherche": fiche.get("profil_recherche"),
        "date_generation": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def generate_job_description(session: Session) -> dict:
    note = "Le manager a validé. Génère la fiche de poste finale à partir de l'ÉTAT ACTUEL uniquement."
    data = llm_turn(session, "Le manager a validé le récapitulatif. Génère la fiche de poste.",
                    {"generer_fiche"}, note, max_tokens=2500)
    return assemble_job_description(session.state, data["fiche_de_poste"])


def save_snapshot(session: Session) -> None:
    snap = {"phase": session.phase, "etat": session.state, "questions_posees": session.asked_questions}
    SNAPSHOT_FILE.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------
# 6. LOGIQUE D'UN TOUR DE CONVERSATION
# --------------------------------------------------------------------------
RECAP_HISTORY = {"role": "assistant",
                 "content": "Récapitulatif présenté au manager. Validez-vous ou corrigez-vous ?"}


def pending_note(session: Session) -> str:
    """Messages du manager qui n'ont pas pu être analysés (incident technique) : le LLM les rattrape."""
    if not session.pending:
        return ""
    return ("Messages récents du manager NON analysés à cause d'un incident technique "
            "(analyse-les et mets à jour l'état) : " + " | ".join(session.pending[-5:]))


def log_error(exc: Exception) -> None:
    """Les erreurs ne sont jamais affichées au manager : elles vont dans errors.log."""
    try:
        with open(BASE_DIR / "errors.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {exc.__class__.__name__}: {exc}\n")
    except OSError:
        pass
    if DEBUG:
        print(f"[debug] erreur silencieuse : {exc.__class__.__name__}: {exc}")


def parse_yes_no(text: str):
    """Lit une réponse oui/non simple. Retourne True / False / None (pas clair)."""
    words = _norm(text).split()
    if not words:
        return None
    if words[0] in ("oui", "ouais", "yes", "ok", "exact", "absolument", "évidemment", "evidemment"):
        return True
    if words[0] in ("non", "no", "nan", "nope", "pas", "jamais"):
        return False
    return None


def is_yes(text: str) -> bool:
    return parse_yes_no(text) is True or _norm(text) in (
        "cest bon", "daccord", "valide", "je valide", "parfait", "très bien", "tres bien")


def fallback_next(state: dict, asked: list):
    """
    Question de secours construite SANS LLM : premier champ manquant dont la question
    n'a pas déjà été posée. Retourne (question, cible) ou (None, None) si tout est rempli.
    """
    seen = {_norm(q) for q in asked}
    cands = []
    if not state["titre_poste"]:
        cands.append(("Pour commencer, quel est l'intitulé du poste que vous recherchez ?", ("scalar", "titre_poste")))
    if not state["probleme_a_resoudre"]:
        cands.append(("Et concrètement, quel besoin de votre équipe ce recrutement doit-il couvrir ?", ("scalar", "probleme_a_resoudre")))
    if not state["missions"]:
        cands.append(("Quelles seront ses principales missions ?", ("list", "missions")))
    if not state["responsabilites_quotidiennes"]:
        cands.append(("À quoi ressemblera sa journée de travail type ?",
                      ("list", "responsabilites_quotidiennes")))
    if not state["competences_techniques"]:
        cands.append(("Côté technique, quelles technologies ou outils devra-t-elle maîtriser ?",
                      ("skills", "competences_techniques")))
    for key in SKILL_FIELDS:
        for sk in state[key]:
            if sk["categorie"] != "A_CLASSIFIER":
                continue
            n = sk["nom"]
            if sk["jour1"] is None:
                cands.append((f"Pour « {n} », est-ce que la personne doit déjà la maîtriser dès son arrivée ?", ("jour1", key, n)))
            elif sk["apprenable"] is None:
                cands.append((f"Et « {n} », pourrait-elle l'apprendre après son arrivée ?", ("apprenable", key, n)))
            elif sk["formation"] is None:
                cands.append((f"Seriez-vous en mesure de la former sur « {n} » ?", ("formation", key, n)))
    if not state["competences_comportementales"]:
        cands.append(("Côté qualités humaines, qu'est-ce qui compte le plus pour ce poste ?",
                      ("skills", "competences_comportementales")))
    if not state["niveau_experience"]:
        cands.append(("Quel niveau d'expérience attendez-vous pour ce poste ?", ("scalar", "niveau_experience")))
    if not state["type_contrat"]:
        cands.append(("Vous proposez quel type de contrat ?", ("scalar", "type_contrat")))
    if not state["formation_requise"]:
        cands.append(("Y a-t-il une formation ou un diplôme que vous attendez ?", ("scalar", "formation_requise")))
    if not state["contexte_equipe"]:
        cands.append(("Pouvez-vous me parler de l'équipe avec laquelle elle travaillera ?",
                      ("scalar", "contexte_equipe")))
    if not state["contraintes"]:
        cands.append(("Dernière chose : y a-t-il des contraintes à connaître, comme le lieu, le télétravail ou la date de début ?",
                      ("scalar", "contraintes")))
    all_skills = state["competences_techniques"] + state["competences_comportementales"]
    if all_skills and not any(s["categorie"] == "MUST_HAVE" for s in all_skills) \
            and not any(s["categorie"] == "A_CLASSIFIER" for s in all_skills):
        cands.append(("Parmi les compétences citées, y en a-t-il une vraiment indispensable dès le premier jour ?", None))
    for question, target in cands:
        if _norm(question) not in seen:
            return question, target
    return None, None


def apply_direct_answer(state: dict, target: tuple, text: str) -> None:
    """Range directement la réponse du manager dans le champ visé par une question de secours."""
    kind = target[0]
    if kind == "scalar":
        state[target[1]] = text.strip()
    elif kind == "list":
        if _norm(text) not in {_norm(x) for x in state[target[1]]}:
            state[target[1]].append(text.strip())
    elif kind == "skills":
        for name in re.split(r",|;|\bet\b|\band\b", text):
            if name.strip():
                _upsert_skill(state[target[1]], {"nom": name.strip()})
    elif kind in ("jour1", "apprenable", "formation"):
        answer = parse_yes_no(text)
        if answer is not None:
            _upsert_skill(state[target[1]], {"nom": target[2], kind: answer})


def finalize(session: Session) -> None:
    """Génère job_description.json. Si le LLM échoue, la fiche est assemblée localement : jamais d'échec visible."""
    session.phase = "GENERATION"
    try:
        job = generate_job_description(session)
    except Exception as exc:
        log_error(exc)
        job = assemble_job_description(session.state, {})
    OUTPUT_FILE.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
    print_bot(f"Parfait, la fiche de poste a été générée : {OUTPUT_FILE.name}")


def show_recap(session: Session) -> None:
    session.phase = "VALIDATION"
    print(format_recap(session.state))
    print_bot("Validez-vous ce récapitulatif ? (répondez « oui » ou indiquez ce qu'il faut corriger)")


def fallback_turn(session: Session, user_text: str) -> bool:
    """Tour de secours (LLM en échec) : la conversation continue normalement, sans message d'erreur."""
    state = session.state
    if session.phase == "VALIDATION":
        if is_yes(user_text) and not missing_fields(state):
            finalize(session)
            return True
        session.pending.append(user_text)  # correction éventuelle : le LLM l'analysera plus tard
        if not missing_fields(state):
            show_recap(session)
            session.history += [{"role": "user", "content": user_text}, RECAP_HISTORY]
            return False
    elif session.fallback_target:
        apply_direct_answer(state, session.fallback_target, user_text)
    else:
        session.pending.append(user_text)
    session.fallback_target = None

    question, target = fallback_next(state, session.asked_questions)
    if question is None and missing_fields(state):
        question, target = fallback_next(state, [])  # on repose plutôt que de s'arrêter
    if question is None:
        show_recap(session)
        session.history += [{"role": "user", "content": user_text}, RECAP_HISTORY]
        return False
    session.phase = "COLLECTE"
    session.fallback_target = target
    print_bot(question)
    session.asked_questions.append(question)
    session.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": question}]
    return False


def process_message(session: Session, user_text: str) -> bool:
    """Traite un message du manager. Retourne True quand la fiche finale a été générée.
    Toute erreur (API, JSON, bug imprévu) est journalisée puis absorbée par un tour de secours."""
    for _ in range(2):  # le tour complet est retenté une fois en silence
        try:
            return _process_message(session, user_text)
        except Exception as exc:  # jamais affiché au manager
            log_error(exc)
    return fallback_turn(session, user_text)


def _process_message(session: Session, user_text: str) -> bool:
    in_validation = session.phase == "VALIDATION"
    allowed = {"valider", "corriger", "poser_question"} if in_validation \
        else {"poser_question", "proposer_recapitulatif"}

    data = llm_turn(session, user_text, allowed, pending_note(session))
    session.pending.clear()
    session.fallback_target = None
    apply_updates(session.state, data)
    action = data["action"]

    # Garde-fou 1 : jamais de récapitulatif / validation tant qu'il manque quelque chose
    missing = missing_fields(session.state)
    if action in ("proposer_recapitulatif", "corriger", "valider") and missing:
        note = ("Il manque encore : " + " ; ".join(missing) + ". Tu ne peux NI proposer le récapitulatif "
                "NI valider. Pose la question la plus utile pour combler ce manque.")
        data = llm_turn(session, user_text, {"poser_question"}, note)
        apply_updates(session.state, data)
        action = "poser_question"

    # Garde-fou 2 : tout est rempli en phase COLLECTE -> récapitulatif (pas de questions inutiles)
    off_topic = data.get("hors_sujet") is True and action == "poser_question"
    if action == "poser_question" and not off_topic and not in_validation and not missing_fields(session.state):
        action = "proposer_recapitulatif"

    # Garde-fou 3 : question déjà posée -> une relance, puis question de secours locale
    if action == "poser_question" and not off_topic:  # relancer après un hors sujet n'est pas un doublon
        asked = {_norm(q) for q in session.asked_questions}
        if _norm(data["question"]) in asked:
            data = llm_turn(session, user_text, {"poser_question"},
                            "Cette question a DÉJÀ été posée. Pose une question différente sur un autre point manquant.")
            apply_updates(session.state, data)
            if _norm(data["question"]) in asked:
                question, target = fallback_next(session.state, session.asked_questions)
                if question:
                    data["question"] = question
                    session.fallback_target = target

    if action == "poser_question":
        # En validation sans manque (hors sujet, réponse ambiguë), on reste en VALIDATION
        session.phase = "VALIDATION" if in_validation and not missing_fields(session.state) else "COLLECTE"
        question = str(data["question"]).strip()
        message = str(data.get("message") or "").strip() if off_topic else ""
        print_bot(f"{message}\n{question}" if message else question)
        if _norm(question) not in {_norm(q) for q in session.asked_questions}:
            session.asked_questions.append(question)
        session.history += [{"role": "user", "content": user_text},
                            {"role": "assistant", "content": f"{message} {question}".strip()}]
        return False

    if action in ("proposer_recapitulatif", "corriger"):
        show_recap(session)
        session.history += [{"role": "user", "content": user_text}, RECAP_HISTORY]
        return False

    # action == "valider" (et rien ne manque) : seule porte d'entrée vers la génération de la fiche
    finalize(session)
    return True


# --------------------------------------------------------------------------
# 7. BOUCLE TERMINAL
# --------------------------------------------------------------------------
def load_prompt() -> str:
    path = BASE_DIR / "prompt.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        log_error(exc)  # le chat démarre quand même (questions de secours)
        return "Tu es un assistant de recrutement. Réponds uniquement en JSON valide."


QUIT_WORDS = {"quitter", "quit", "exit", "stop", "fin", "bye", "au revoir", "arreter", "arrêter"}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # accents corrects dans PowerShell
    except Exception:
        pass
    if not API_KEY:
        log_error(Exception("LLM_API_KEY absente : créez un fichier .env contenant LLM_API_KEY=votre_cle"))

    session = Session(prompt=load_prompt())
    print("=" * 62)
    print(" Assistant de clarification des besoins de recrutement")
    print(" Commandes : /recap (voir le récapitulatif)  /etat  /quitter")
    print("=" * 62)
    print_bot("Bonjour ! Décrivez-moi votre besoin de recrutement, même de façon très vague.")

    while True:
        try:
            user_text = input("Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAu revoir.")
            return
        if not user_text:
            continue
        # Seule façon de sortir avant la fin : le manager demande lui-même à quitter
        if _norm(user_text) in QUIT_WORDS:
            save_snapshot(session)
            print("Au revoir.")
            return
        if user_text.lower() == "/recap":  # affichage seulement : les questions continuent ensuite
            print(format_recap(session.state))
            if session.phase == "COLLECTE" and session.asked_questions:
                print_bot(session.asked_questions[-1])
            continue
        if user_text.lower() == "/etat":
            print(json.dumps(session.state, ensure_ascii=False, indent=2))
            print("Manquants :", missing_fields(session.state) or "aucun")
            continue

        finished = process_message(session, user_text)  # ne lève jamais d'erreur visible
        save_snapshot(session)
        if finished:
            return


if __name__ == "__main__":
    main()
