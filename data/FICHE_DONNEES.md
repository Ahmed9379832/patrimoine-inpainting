# Fiche des données

| Élément | Valeur |
|---|---|
| Jeu principal | **Moroccan Zellige** (Kaggle, `anassiguedmi/moroccan-zellige`), ≈ 1 560 fichiers, ≈ 37,5 Mo |
| Structure d'origine | `{train,validation,test}/{true,false}` : **true = zelliges intacts**, **false = zelliges réellement abîmés** (fissures, usure) |
| Utilisation | seulement les images **true** (vérité terrain connue), re-découpées 70/15/15 ; recadrage carré central, **128 × 128**. Les images **false** sont copiées dans `data/raw/zellige_abimes/` pour la démo (vraies dégradations, sans vérité terrain) |
| Complément (facultatif) | Wikimedia Commons, catégories zellige : licences libres uniquement (CC0, CC BY, CC BY-SA, domaine public), plusieurs patches 256 × 256 par image source |
| Données de test du code | Zelliges **procéduraux** (`src/procedural.py`), marqués `procedural` : jamais mélangés aux résultats finaux |
| Découpage | 70 % entraînement / 15 % validation / 15 % test, graine 42, fichier `data/splits.json` versionné |
| Masques | carré aléatoire, carré central, irrégulier (traits) × **10 %, 20 %, 40 %**; masques de test déterministes (`fixed_eval_mask`) : identiques pour toutes les méthodes |
| Augmentations (entraînement) | crop aléatoire, symétrie horizontale, rotations de 90° (symétries naturelles du zellige) |
| Traçabilité | `data/sources.csv` : fichier, source, auteur, URL, licence, URL de la licence |

## Reproduire
```bash
python data/download.py kaggle --out data/raw/zellige
python data/download.py wikimedia --out data/raw/zellige/wikimedia --max-files 300   # facultatif
```

## Points de vigilance
- Vérifier la licence affichée sur la page Kaggle et la recopier dans `docs/LICENCES.md`.
- Doublons possibles (mêmes motifs photographiés plusieurs fois) : risque de fuite entre train et test ; un contrôle par hachage perceptuel est recommandé avant le découpage final.
- Ne pas télécharger de très grandes collections (consigne du sujet).
