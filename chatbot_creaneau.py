"""Chatbot de remplacement d'évaluateurs : meilleur évaluateur pour une fiche de poste.
Les évaluateurs viennent de evaluateurs.json (informations seulement, aucune note).
Le LLM comprend la phrase de l'utilisateur, puis choisit les 3 meilleurs évaluateurs.
Installation : pip install requests python-dotenv
Clé          : ETIC_API_KEY=... dans le fichier .env
Lancement    : python chatbot.py
"""
import json, os, re, unicodedata
from datetime import date, datetime
from pathlib import Path
import requests
from dotenv import load_dotenv

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")
EVALUATEURS_JSON = BASE / "evaluateurs.json"


# ===== JEU DE TEST : FICHES DE POSTE =====
# Mêmes champs que job_postings et job_criteria.
def crit(category, value, mandatory=False, synonyms=()):
    return {"category": category, "value": value, "synonyms": list(synonyms),
            "is_mandatory": mandatory}


JOB_POSTINGS = {
    "P1": {"id": "P1", "title": "Développeur Full Stack",
           "description": "Développement d'applications web pour des clients professionnels. "
                          "Trois ans d'expérience minimum.",
           "responsibilities": "Concevoir et développer des API et des interfaces web.",
           "criteria": [
               crit("technique", "TypeScript", True, ["TS"]),
               crit("technique", "React", False, ["React.js", "Next.js"]),
               crit("technique", "Node.js", False, ["Express", "NestJS"]),
               crit("technique", "SQL", False, ["MySQL", "PostgreSQL", "bases de données"]),
               crit("transversal", "Gestion de projet", False, ["coordination d'équipe"])]},
    "P2": {"id": "P2", "title": "Chargé de formation RH",
           "description": "Suivi des effectifs et du plan de formation. Deux ans d'expérience minimum.",
           "responsibilities": "Recueillir les besoins de formation et suivre les dossiers du personnel.",
           "criteria": [
               crit("métier", "Suivi des effectifs", True),
               crit("métier", "Plan de formation"),
               crit("métier", "Entretiens structurés"),
               crit("métier", "Rédaction administrative"),
               crit("outil", "Excel", False, ["tableaux croisés dynamiques"])]},
}


def charger_postes():
    """À remplacer plus tard par une lecture de la base PostgreSQL."""
    return JOB_POSTINGS


def charger_evaluateurs():
    data = json.loads(EVALUATEURS_JSON.read_text(encoding="utf-8"))
    for e in data["evaluateurs"]:
        e["absences"] = []
    return data["evaluateurs"]


# ===== MODÈLE (API) : comprend seulement la phrase de l'utilisateur =====
URL = "https://ai-gateway.etic-club.com/v1/chat/completions"
MODEL = "ai-grid/Qwen/Qwen4-35B-A3B"


def ask_json(system, user):
    key = os.environ.get("ETIC_API_KEY")
    if not key:
        raise RuntimeError("Variable ETIC_API_KEY non définie.")
    r = requests.post(URL, timeout=180, headers={"Authorization": f"Bearer {key}"},
                      json={"model": MODEL, "temperature": 0,
                            "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": user}]})
    r.raise_for_status()
    text = r.json()["choices"][0]["message"]["content"]
    text = re.sub(r"^.*</think>", "", text, flags=re.S)  # raisonnement Qwen
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError(f"Réponse sans JSON : {text[:200]}")
    return json.loads(match.group())


# ===== CRÉNEAUX =====
def chevauche(a, b):
    return a["date"] == b["date"] and a["debut"] < b["fin"] and b["debut"] < a["fin"]


def est_libre(e, creneau):
    return not any(chevauche(creneau, x) for x in e["creneaux"] + e["absences"])


# ===== CHOIX DES 3 MEILLEURS ÉVALUATEURS PAR LE LLM =====
PROMPT_TOP3 = """Tu aides un responsable à choisir les évaluateurs des candidats à un poste.
Tu reçois la fiche de poste et la liste des évaluateurs disponibles, avec leurs informations.
Choisis les 3 évaluateurs les mieux placés pour juger un candidat à ce poste, du meilleur
au moins bon, selon ces quatre critères :
1. Maîtrise des compétences à évaluer (les critères de la fiche, synonymes inclus) ;
2. Proximité du domaine avec le poste ;
3. Expérience d'évaluation ou d'encadrement ;
4. Séniorité : ancienneté et responsabilités par rapport au poste.
Réponds uniquement en JSON : {"top3": [id, id, id]}
Utilise seulement les ids fournis, sans doublon, sans aucun commentaire.
S'il y a moins de 3 évaluateurs, renvoie-les tous."""

CHAMPS = ("titre", "formation", "domaine", "annees_experience", "nb_evaluations_realisees",
          "competences", "experience_encadrement")


def competences_du_poste(poste, e):
    """Critères de la fiche que l'évaluateur possède, et ceux qu'il n'a pas (sans note)."""
    siennes = {norm(k) for k in e["competences"]}
    ont, manquent = [], []
    for x in poste["criteria"]:
        termes = {norm(x["value"])} | {norm(s) for s in x["synonyms"]}
        nom = x["value"] + ("*" if x["is_mandatory"] else "")
        (ont if termes & siennes else manquent).append(nom)
    return ont, manquent


def top3(poste, libres):
    par_id = {e["id"]: e for e in libres}
    voulu = min(3, len(libres))
    donnees = json.dumps({"fiche_de_poste": {k: poste[k] for k in ("title", "description", "responsibilities", "criteria")},
                          "evaluateurs": [{"id": e["id"], "nom": e["nom"], **{k: e[k] for k in CHAMPS}}
                                          for e in libres]}, ensure_ascii=False)
    choisis = []
    for _ in range(2):  # un deuxième essai si la réponse est incomplète
        rep = ask_json(PROMPT_TOP3, donnees)
        for i in rep.get("top3", []):
            try:
                e = par_id.get(int(i))
            except (TypeError, ValueError):
                continue
            if e and e not in choisis:
                choisis.append(e)
        if len(choisis) >= voulu:
            break
    return choisis[:3]


# ===== CHATBOT TERMINAL =====
def norm(texte):
    t = unicodedata.normalize("NFKD", texte.strip().lower())
    return "".join(ch for ch in t if not unicodedata.combining(ch))


def mots(texte):
    return set(norm(texte).split())


def comprendre(message, connu):
    auj = date.today()
    jour = ["lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche"][auj.weekday()]
    prompt = f"""Tu extrais une absence d'évaluateur. Aujourd'hui : {jour} {auj}.
Déjà connu : {json.dumps(connu, ensure_ascii=False)}
Réponds uniquement en JSON : {{"nom": null, "date": "AAAA-MM-JJ", "debut": "HH:MM", "fin": "HH:MM"}}
Mets null pour ce qui n'est pas dit. N'invente jamais une heure."""
    return ask_json(prompt, message)


def valider(d):
    d["date"] = datetime.strptime(d["date"], "%Y-%m-%d").strftime("%Y-%m-%d")
    for k in ("debut", "fin"):
        d[k] = datetime.strptime(d[k], "%H:%M").strftime("%H:%M")
    if d["debut"] >= d["fin"]:
        raise ValueError("l'heure de fin doit suivre l'heure de début")


def trouver_poste(absent, creneau, postes):
    """Le poste vient du créneau de l'absent ; sinon on le demande."""
    ids = {x["poste"] for x in absent["creneaux"] if chevauche(creneau, x)}
    if len(ids) == 1 and ids <= set(postes):
        return postes[ids.pop()]
    print("Bot : je ne connais pas la fiche de poste de cette évaluation. Laquelle ?")
    liste = list(postes.values())
    for i, p in enumerate(liste, 1):
        print(f"  {i}. {p['title']}")
    choix = input("Numéro (Entrée pour annuler) : ").strip()
    return liste[int(choix) - 1] if choix.isdigit() and 1 <= int(choix) <= len(liste) else None


def proposer(employes, d, postes):
    trouves = [e for e in employes if mots(d["nom"]) <= mots(e["nom"])]
    if len(trouves) != 1:
        print("Bot : je n'identifie pas cette personne, donnez son nom complet.")
        d.pop("nom")
        return
    absent = trouves[0]
    creneau = {"date": d["date"], "debut": d["debut"], "fin": d["fin"]}
    d.clear()
    poste = trouver_poste(absent, creneau, postes)
    if not poste:
        print("Bot : demande annulée.")
        return
    creneau["poste"] = poste["id"]
    libres = [e for e in employes
              if e is not absent and e["is_evaluateur"] and est_libre(e, creneau)]
    props = top3(poste, libres)
    if not props:
        print("Bot : aucun évaluateur libre sur ce créneau.")
        return
    if len(props) < 3:
        print(f"Bot : seulement {len(props)} personne(s) libre(s) sur ce créneau.")
    print(f"Bot : les 3 évaluateurs les mieux placés pour « {poste['title']} » "
          f"(remplacent {absent['nom']}, * = critère obligatoire), du plus au moins adapté :")
    for i, e in enumerate(props, 1):
        ont, manquent = competences_du_poste(poste, e)
        print(f"\n  {i}. {e['nom']} - {e['titre']}")
        print(f"     Maîtrise des compétences à évaluer : {', '.join(ont) or 'aucun critère du poste'}"
              f" | absents du profil : {', '.join(manquent) or 'aucun'}")
        print(f"     Proximité du domaine : {e['domaine']}")
        print(f"     Expérience d'évaluation : {e['nb_evaluations_realisees']} évaluation(s) réalisée(s)"
              + (f" ; {'; '.join(e['experience_encadrement'])}" if e["experience_encadrement"] else ""))
        print(f"     Séniorité : {e['annees_experience']} an(s) d'expérience ; {e['formation']}")
    choix = input("\nNuméro pour confirmer (Entrée pour annuler) : ").strip()
    if choix not in [str(i) for i in range(1, len(props) + 1)]:
        print("Bot : rien n'a été modifié.")
        return
    nouveau = props[int(choix) - 1]
    absent["creneaux"] = [x for x in absent["creneaux"] if not chevauche(creneau, x)]
    absent["absences"].append(creneau)
    nouveau["creneaux"].append(creneau)
    print(f"Bot : enregistré, {nouveau['nom']} remplace {absent['nom']}.")


def main():
    employes, postes, demande = charger_evaluateurs(), charger_postes(), {}
    print("Chatbot prêt. Tapez « quitter » pour sortir, « annuler » pour recommencer.")
    while True:
        message = input("\nVous : ").strip()
        if message.lower() == "quitter":
            break
        if message.lower() == "annuler":
            demande.clear()
        if not message or message.lower() == "annuler":
            continue
        try:
            demande.update({k: v for k, v in comprendre(message, demande).items() if v})
            manque = [k for k in ("nom", "date", "debut", "fin") if not demande.get(k)]
            if manque:
                print("Bot : il me manque : " + ", ".join(manque) + ".")
                continue
            valider(demande)
            proposer(employes, demande, postes)
        except Exception as err:
            print(f"Bot : erreur ({err}). Reformulez la demande.")
            demande.clear()


if __name__ == "__main__":
    main()