# Réflexion éthique

1. **Authenticité du patrimoine.** Une complétion générée est une *hypothèse plausible*, pas une vérité historique. La démo affiche un avertissement, et le rapport doit présenter les résultats comme des propositions. Proposer **plusieurs** complétions plutôt qu'une seule rend visible cette incertitude : c'est un choix de conception éthique, pas seulement technique.
2. **Risque de falsification.** Un outil qui « complète » un manuscrit peut servir à fabriquer de faux documents. Mesures : basse résolution, usage pédagogique, avertissement, et pas d'entraînement sur des écritures de manuscrits sensibles.
3. **Droits et attribution.** Uniquement des images libres de droits ; auteur, URL et licence conservés pour chaque image (`data/sources.csv`). Respect des obligations CC BY / CC BY-SA.
4. **Appropriation culturelle et représentativité.** Le zellige est un savoir-faire artisanal vivant. Le jeu de données reflète surtout certaines villes et styles ; le modèle peut uniformiser des variations régionales (Fès, Tétouan, Meknès…). À signaler dans les limites.
5. **Impact sur les artisans.** L'outil vise l'aide à la documentation et à la restauration, pas le remplacement du travail des maâlems.
6. **Coût environnemental.** Modèles compacts, petites images, entraînement limité à un GPU T4 : temps et VRAM mesurés et rapportés.
