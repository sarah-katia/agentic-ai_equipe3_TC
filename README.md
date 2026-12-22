# DOXA — Recherche et présélection des CV ( filtre_cv.py)

## 1. Présentation

Ce programme constitue le module de recherche et de présélection des candidats de DOXA.

Il permet à la DRH de rechercher les CV correspondant à une fiche de poste en exploitant les techniques de RAG (Retrieval-Augmented Generation), les embeddings et les modèles de langage.

L'objectif est de retrouver les candidats qui répondent aux critères demandés et de vérifier les informations trouvées dans leurs CV à partir de preuves textuelles.

## 2. Fonctionnalités principales

- Lecture et extraction du contenu des CV au format PDF.
- Indexation des CV et création d'un index local.
- Extraction des critères à partir d'une fiche de poste.
- Transformation des critères en représentations vectorielles.
- Recherche des CV par similarité sémantique.
- Classement des candidats selon leur correspondance avec les critères.
- Réévaluation des résultats avec un modèle Cross-Encoder.
- Vérification des critères par un LLM.
- Présentation des preuves textuelles associées aux critères.
- Exportation des résultats.

## 3. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage principal |
| PyMuPDF | Extraction du texte des PDF |
| Sentence Transformers | Création des embeddings |
| multilingual-e5-small | Modèle d'embeddings multilingue |
| Cross-Encoder | Réévaluation des résultats |
| Qwen via API ETIC | Compréhension et vérification des critères |
| NumPy | Calculs vectoriels |
| Pickle | Sauvegarde de l'index |

## 4. Fonctionnement du programme

Le traitement suit les étapes suivantes :

1. Chargement des CV depuis une archive ZIP.
2. Extraction du texte des fichiers PDF.
3. Découpage et préparation du contenu.
4. Extraction des informations pertinentes et création des embeddings.
5. Sauvegarde des informations dans un index local.
6. Analyse de la fiche de poste et identification des critères.
7. Recherche des CV correspondant aux critères.
8. Classement et réévaluation des candidats.
9. Vérification des résultats par le LLM.
10. Affichage des candidats retenus avec leurs preuves.

## 5. Configuration

Créer un fichier `.env` à la racine du projet :

```env
ETIC_API_KEY=your_api_key
QWEN_MODEL=ai-grid/Qwen/Qwen4-35B-A3B
QWEN_BASE_URL=https://ai-gateway.etic-club.com/v1
CV_ZIP=entrees/CV-ATS-400-DZ.zip
MAX_CV=400
TOP_N=8
```

Les paramètres peuvent être adaptés selon la configuration du projet.

## 6. Installation

Installer les dépendances nécessaires :

```bash
pip install pymupdf sentence-transformers numpy python-dotenv
```

Les dépendances supplémentaires utilisées par le code doivent également être installées.



## 8. Exécution

Lancer le programme :

```bash
python rag_cv_doxa.py
```

Le programme charge les CV, construit ou actualise l'index, puis effectue la recherche à partir de la fiche de poste.

## 9. Résultat attendu

Le programme fournit une liste de candidats classés selon leur correspondance avec les critères de la fiche de poste.

Les résultats peuvent inclure :
- Le nom du fichier CV.
- Le score de correspondance.
- Les critères satisfaits.
- Les preuves textuelles extraites du CV.
- Les résultats de la vérification par le LLM.

## 10. Remarque

Le score de similarité permet d'identifier les CV potentiellement pertinents, mais ne constitue pas à lui seul une preuve que le candidat possède réellement la compétence recherchée. La vérification des informations et des citations permet de renforcer la fiabilité des résultats.


# DOXA — Retrieve Info (retrive_info_cv.py)

## 1. Présentation

Retrieve Info est un module de recherche d'informations dans les CV à partir de questions formulées en langage naturel.

Contrairement à une recherche basée uniquement sur des mots-clés, ce programme utilise des embeddings et un modèle de langage afin de comprendre la demande et de retrouver les informations pertinentes dans les CV.

Il permet notamment de rechercher des expériences professionnelles, des compétences, des formations et des projets.

## 2. Fonctionnalités principales

- Extraction du texte des CV PDF.
- Extraction d'informations sous forme de faits atomiques.
- Association de chaque fait à une citation exacte du CV.
- Création d'un index vectoriel local.
- Détection des CV modifiés grâce au calcul du hash.
- Compréhension des questions en langage naturel.
- Identification des critères, exclusions et entités recherchées.
- Recherche sémantique à partir des faits extraits.
- Classement des résultats avec un Cross-Encoder.
- Vérification des preuves par Qwen.
- Affichage des résultats par pages.
- Exportation des résultats en CSV.

## 3. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage principal |
| PyMuPDF | Extraction du texte des PDF |
| Sentence Transformers | Génération des embeddings |
| multilingual-e5-small | Modèle d'embeddings |
| mmarco-mMiniLMv2-L12-H384-v1 | Modèle Cross-Encoder |
| Qwen via API ETIC | Extraction et vérification des informations |
| NumPy | Calcul de similarité |
| Pickle | Sauvegarde de l'index |
| CSV | Exportation des résultats |

## 4. Fonctionnement du programme

### Étape 1 — Chargement des CV

Le programme récupère les CV depuis une archive ZIP et extrait le texte des fichiers PDF.

### Étape 2 — Extraction des faits atomiques

Le modèle Qwen identifie les informations importantes et les transforme en faits indépendants.

Les faits sont organisés selon plusieurs catégories :
- Expérience professionnelle.
- Projet.
- Formation.
- Compétence.

Chaque fait est associé à une citation exacte provenant du CV.

### Étape 3 — Indexation

Les faits extraits sont transformés en vecteurs grâce au modèle multilingual-e5-small.

L'index est sauvegardé dans `index.pkl`.

Le programme utilise également un système de hash pour détecter les modifications des CV et éviter de réindexer inutilement les fichiers inchangés.

### Étape 4 — Compréhension de la question

L'utilisateur pose une question en langage naturel.

Qwen identifie :
- Les critères recherchés.
- Les éléments à exclure.
- Les entités obligatoires éventuelles.

### Étape 5 — Recherche sémantique

Les critères sont transformés en embeddings puis comparés aux faits indexés.

Le programme calcule les similarités et sélectionne les CV qui satisfont les critères recherchés.

### Étape 6 — Réévaluation

Les candidats présélectionnés sont réévalués à l'aide du Cross-Encoder afin d'améliorer leur classement.

### Étape 7 — Vérification des preuves

Qwen vérifie si chaque critère est réellement démontré dans le CV.

Une citation est demandée pour justifier chaque information retenue.

Le programme vérifie également que la citation existe bien dans le texte du CV.

## 5. Configuration

Créer un fichier `.env` :

```env
ETIC_API_KEY=your_api_key
QWEN_MODEL=ai-grid/Qwen/Qwen4-35B-A3B
QWEN_BASE_URL=https://ai-gateway.etic-club.com/v1
```

Le chemin de l'archive ZIP est actuellement défini dans la configuration du script et doit correspondre à son emplacement réel.

## 6. Installation

Installer les dépendances :

```bash
pip install numpy pymupdf python-dotenv sentence-transformers torch
```



## 10. Résultat attendu

Le programme affiche les candidats correspondant à la demande, avec leurs informations pertinentes et les preuves associées.

L'export CSV permet de conserver les résultats de la recherche.

## 11. Points importants

- Tous les critères recherchés doivent être démontrés pour qu'un candidat soit retenu dans la vérification stricte finale.
- Le seuil de similarité sert à présélectionner les résultats, mais ne garantit pas leur exactitude.
- Le Cross-Encoder améliore le classement des candidats.
- La vérification par Qwen permet de confronter les informations aux contenus réels des CV.
- Les citations permettent à la DRH de retrouver l'origine des informations.


# DOXA — Aide à la décision avec la méthode AHP (DHT_helper.py)

## 1. Présentation

Ce module intervient après la présélection des CV et la réalisation des entretiens.

Il a pour objectif d'aider la DRH à comparer les évaluations de plusieurs évaluateurs, notamment lorsque le manager et l'évaluateur donnent des avis différents sur un même candidat.

Le programme utilise la méthode AHP (Analytic Hierarchy Process), une méthode d'aide à la décision multicritère, afin de déterminer l'importance relative des critères et d'analyser les évaluations.

Un modèle de langage est également utilisé pour produire une synthèse explicative des résultats.

## 2. Objectifs

- Comparer les évaluations du manager et de l'évaluateur.
- Déterminer l'importance relative des critères.
- Calculer les poids des critères avec AHP.
- Vérifier la cohérence des comparaisons.
- Calculer les scores pondérés.
- Identifier les divergences entre les évaluateurs.
- Générer une synthèse destinée à aider la DRH.

## 3. Critères d'évaluation

Le programme utilise quatre critères :

1. Programmation.
2. Bases de données.
3. Résolution de problèmes.
4. Travail en équipe.

Les évaluateurs attribuent des notes sur 9 et peuvent ajouter des commentaires pour justifier leurs appréciations.

## 4. Technologies utilisées

| Technologie | Rôle |
|---|---|
| Python | Langage principal |
| NumPy | Calcul matriciel et valeurs propres |
| python-dotenv | Chargement des variables d'environnement |
| OpenAI SDK | Communication avec l'API |
| Qwen via API ETIC | Analyse et synthèse des résultats |
| JSON | Lecture et sauvegarde des données |

## 5. Fonctionnement du programme

### Étape 1 — Récupération des évaluations

Le programme récupère les évaluations du manager et de l'évaluateur.

Chaque évaluation contient les notes attribuées aux critères ainsi que les commentaires associés.

### Étape 2 — Comparaison des critères avec AHP

La méthode AHP utilise une matrice de comparaison par paires.

Les critères sont comparés deux à deux afin de déterminer leur importance relative.

L'échelle de Saaty est utilisée :

| Valeur | Signification |
|---|---|
| 1 | Importance égale |
| 3 | Importance modérée |
| 5 | Importance forte |
| 7 | Importance très forte |
| 9 | Importance extrême |
| 2, 4, 6, 8 | Valeurs intermédiaires |

Les valeurs réciproques permettent de représenter le cas inverse.

### Étape 3 — Calcul des poids

Le programme utilise les calculs matriciels et les valeurs propres pour déterminer les poids associés aux critères.

La somme des poids est normalisée à 1.

Ces poids représentent l'importance relative des différents critères dans l'évaluation.

### Étape 4 — Vérification de la cohérence

Le programme calcule :

- Le lambda maximal.
- L'indice de cohérence (CI).
- Le ratio de cohérence (CR).

Les formules utilisées sont :

```text
CI = (lambda_max - n) / (n - 1)

CR = CI / RI
```

Le RI correspond à l'indice aléatoire de Saaty, qui dépend de la taille de la matrice.

Une matrice est considérée comme suffisamment cohérente lorsque :

```text
CR <= 0.10
```

### Étape 5 — Calcul des scores

Les notes des évaluateurs sont combinées avec les poids obtenus afin de calculer les scores pondérés.

Les notes sont exprimées sur 9.

### Étape 6 — Détection des divergences

Le programme compare les notes attribuées par les deux évaluateurs.

Il identifie notamment les écarts importants entre leurs appréciations.

Un écart d'au moins 2 points est considéré comme une divergence importante dans la configuration actuelle.

Les commentaires permettent de mieux comprendre les raisons de ces différences.

### Étape 7 — Synthèse avec Qwen

Les résultats sont transmis au modèle Qwen afin de produire une synthèse.

Cette synthèse peut notamment présenter :
- Les points d'accord entre les évaluateurs.
- Les différences d'appréciation.
- Les critères présentant des divergences.
- Les éléments à vérifier avant la décision finale.

## 6. Configuration

Créer un fichier `.env` :

```env
ETIC_API_KEY=your_api_key
QWEN_MODEL=ai-grid/Qwen/Qwen4-35B-A3B
QWEN_BASE_URL=https://ai-gateway.etic-club.com/v1
```

Le programme utilise ces paramètres pour communiquer avec le modèle Qwen via l'API ETIC.

## 7. Installation

Installer les dépendances :

```bash
pip install numpy python-dotenv openai
```

## 8. Exécution

Lancer le script AHP :

```bash
python nom_du_script_ahp.py
```

Remplacer `nom_du_script_ahp.py` par le nom réel du fichier Python.

## 9. Résultat attendu

Le programme génère un fichier :

```text
rapport_ahp.json
```

Ce rapport contient les résultats de l'analyse, notamment :
- Les poids des critères.
- Les résultats des calculs AHP.
- Les indicateurs de cohérence.
- Les scores des évaluateurs.
- Les divergences détectées.
- La synthèse générée par le LLM.

## 10. Rôle dans DOXA

Ce module complète les fonctionnalités de recherche et de présélection des CV.

Le processus global est le suivant :

1. Recherche des CV correspondant à la fiche de poste.
2. Présélection et classement des candidats.
3. Réalisation des entretiens.
4. Évaluation des candidats par le manager et l'évaluateur.
5. Analyse des évaluations avec AHP.
6. Identification des divergences.
7. Génération d'une synthèse pour aider la DRH.

## 11. Limites

AHP est une méthode d'aide à la décision et non un système de recrutement automatique.

Les résultats dépendent des évaluations et des comparaisons fournies.

La synthèse générée par Qwen est indicative : elle doit être examinée par la DRH et ne remplace pas la décision humaine.

Chatbot de clarification des besoins de recrutement
Backend conversationnel (LLM) qui transforme une demande de recrutement vague (« je cherche un développeur polyvalent ») en une fiche de poste précise et structurée, validée par le manager.

Version actuelle : terminal uniquement, sans frontend ni base de données. Elle est conçue pour être intégrée ensuite dans un backend plus large.

Fonctionnalités
Dialogue adaptatif : une seule question à la fois, choisie selon la dernière réponse et les informations manquantes (questions ouvertes ou précises).
Mémoire fiable : les informations collectées sont détenues par Python, pas par le LLM. Aucune information n'est perdue pendant la conversation.
Classification MUST-HAVE / NICE-TO-HAVE non arbitraire (voir plus bas).
Complétude garantie : le chatbot ne propose pas de récapitulatif tant qu'il manque une information obligatoire.
Validation par le manager : la fiche de poste n'est générée qu'après un « oui » au récapitulatif.
Gestion du hors sujet : salutations, questions sans rapport, charabia, etc. sont traités poliment, puis la conversation reprend.
Erreurs invisibles : toute erreur (API, JSON invalide, bug) est journalisée dans errors.log sans jamais interrompre la conversation.
Arborescence
doxa-rag/
├── main.py                 # Code : API, mémoire, validation JSON, boucle terminal
├── prompt.txt              # Logique métier : rôle, règles de questionnement, formats JSON
├── requirements.txt        # Dépendances Python
├── .env                    # Clé API (jamais versionnée)
├── .gitignore
├── job_description.json    # Généré : fiche de poste finale
├── session_state.json      # Généré : sauvegarde de l'état (debug)
└── errors.log              # Généré : erreurs silencieuses
La logique métier est entièrement séparée du code : pour changer le comportement du chatbot, on modifie prompt.txt, pas main.py.

Installation (Windows PowerShell)
cd doxa-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Si l'activation est bloquée :

Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
requirements.txt :

requests
python-dotenv
Configuration
Créer un fichier .env à la racine :

LLM_API_KEY=votre_cle_api
Variables facultatives :

Variable	Rôle	Valeur par défaut
LLM_API_URL	Endpoint de l'API	https://ai-gateway.etic-club.com/v1/chat/completions
LLM_MODEL	Modèle utilisé	ai-grid/Qwen/Qwen4-35B-A3B
LLM_DISABLE_THINKING	1 pour désactiver le mode « thinking » (plus rapide, si la gateway l'accepte)	désactivé
DEBUG	1 pour afficher des informations de debug	0
Ne jamais écrire la clé API dans le code ni la versionner. Ajouter au .gitignore : .env, errors.log, session_state.json, job_description.json, .venv/.

Utilisation
python main.py
Avec les options :

$env:LLM_DISABLE_THINKING="1"; $env:DEBUG="1"; python main.py
Commandes dans le chat
Commande	Effet
/recap	Affiche le récapitulatif actuel, puis les questions continuent
/etat	Affiche les informations collectées et ce qui manque
/quitter (ou stop, fin, bye)	Quitte le chat (aucune fiche n'est générée si le manager n'a pas validé)
Comment ça marche
Message du manager
   → contexte (prompt + état + manques + questions déjà posées + 8 derniers messages)
   → appel API (retries silencieux)
   → extraction et validation du JSON (relances si invalide)
   → fusion des mises à jour dans l'état (Python)
   → garde-fous (récapitulatif prématuré, doublons, manques)
   → question suivante, ou récapitulatif
   → validation du manager → génération de job_description.json
Principe : le LLM propose, Python décide.

Responsabilité	Qui
Comprendre le langage naturel, extraire l'information	LLM
Choisir la question la plus utile et son ton	LLM
Garder l'état, fusionner, dédupliquer	Python
Vérifier la complétude, refuser un récapitulatif prématuré	Python
Calculer MUST-HAVE / NICE-TO-HAVE	Python
Afficher le récapitulatif, gérer les phases	Python
Les trois phases : COLLECTE → VALIDATION → GENERATION.

Classification des compétences
Pour chaque compétence, le chatbot recueille trois réponses du manager. La catégorie est ensuite calculée par Python, jamais décidée par le LLM :

Nécessaire le jour 1	Apprenable ensuite	Formation possible	Résultat
Oui	–	–	MUST-HAVE
Non	Non	–	MUST-HAVE
Non	Oui	Oui	NICE-TO-HAVE
Non	Oui	Non	MUST-HAVE
Une compétence dont une réponse manque reste « à classer » : le chatbot continue de poser la question. Une justification est générée automatiquement à partir des réponses.

Informations collectées
Toutes les informations suivantes sont obligatoires (« À définir » est accepté si le manager ne sait pas) :

titre_poste, probleme_a_resoudre, missions, responsabilites_quotidiennes, competences_techniques, competences_comportementales, niveau_experience, type_contrat, formation_requise, contexte_equipe, contraintes.

Format de sortie : job_description.json
{
  "intitule": "Développeur Frontend",
  "resume_du_besoin": "...",
  "type_contrat": "CDI",
  "missions_principales": ["..."],
  "responsabilites_quotidiennes": ["..."],
  "competences_techniques": {
    "must_have": [
      {"nom": "React", "niveau_requis": "très bon",
       "necessaire_jour1": true, "apprenable_apres_recrutement": null,
       "delai_apprentissage": "", "formation_interne": null,
       "justification": "indispensable dès le premier jour ; niveau requis : très bon"}
    ],
    "nice_to_have": [
      {"nom": "Flutter", "niveau_requis": "bases",
       "necessaire_jour1": false, "apprenable_apres_recrutement": true,
       "delai_apprentissage": "2 mois", "formation_interne": true,
       "justification": "pas nécessaire dès le premier jour ; apprenable après le recrutement (2 mois) ; formation possible en interne ; niveau requis : bases"}
    ],
    "non_classees": []
  },
  "competences_comportementales": {"must_have": [], "nice_to_have": [], "non_classees": []},
  "niveau_experience": "Confirmé",
  "formation_requise": "...",
  "contexte_equipe": "...",
  "contraintes": "...",
  "profil_recherche": "...",
  "date_generation": "2026-12-22 10:30:00"
}
Schéma de base de données (pour l'intégration)
Table job_requests : id, titre_poste, resume_du_besoin, missions (JSON), responsabilites_quotidiennes (JSON), niveau_experience, type_contrat, formation_requise, contexte_equipe, contraintes, created_at.

Table job_skills : id, job_request_id (FK), nom, famille (technique / comportementale), categorie (MUST_HAVE / NICE_TO_HAVE), niveau_requis, necessaire_jour1, apprenable_apres_recrutement, delai_apprentissage, formation_interne, justification.

famille se déduit de la clé d'origine (competences_techniques ou competences_comportementales). Le groupe non_classees ne doit pas être inséré.

Gestion des erreurs
Les erreurs ne sont jamais affichées au manager : elles sont écrites dans errors.log.
Chaque appel API est retenté 3 fois, puis le tour complet est retenté une fois.
Si le LLM reste indisponible, des questions de secours (sans LLM) permettent de continuer la conversation et de finaliser la fiche. Elles ne détectent pas les messages hors sujet.
Un message qui n'a pas pu être analysé est conservé et traité par le LLM dès qu'il répond de nouveau.
Dépannage
Problème	Piste
Les questions sont toujours des questions de secours	Vérifier LLM_API_KEY dans .env et consulter errors.log
Réponses lentes	Essayer LLM_DISABLE_THINKING=1
Le chatbot ne suit pas les derniers changements	Vérifier que main.py et prompt.txt sont tous deux à jour : les deux fichiers dépendent l'un de l'autre
Accents mal affichés	Utiliser un terminal UTF-8 (PowerShell ou terminal VS Code)
Technologies
Python · requests · python-dotenv · API LLM compatible OpenAI (/v1/chat/completions
