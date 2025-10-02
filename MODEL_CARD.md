# Model Card — Tax Fraud Detection

## Résumé
Modèles supervisés pour classifier des déclarations/transactions en "fraude" vs "non fraude" sur données tabulaires. Conçu pour des jeux fortement déséquilibrés.

## Données
- Type : tabulaire (anonymisé requis)
- Variables : socio-éco, transactions, signaux de risque.
- Cible : `target` binaire {0,1}.
- Prétraitements : imputation simple, encodage catégoriels (One-Hot), standardisation numéric.

## Intended Use
- Usage pédagogique et recherche.
- Ne pas utiliser tel quel en production sans validation juridique, RGPD, et gouvernance des données.

## Risques & Limites
- Biais potentiels liés aux variables corrélées à des attributs sensibles.
- Données historiques sujettes à un drift temporel.
- Faux positifs/faux négatifs : prévoir une revue humaine.

## Évaluation
- ROC-AUC, PR-AUC, F1, confusion matrix.
- Calibration (optionnelle).

## Interprétabilité
- SHAP global (importance) et local (explications par instance).

## Sécurité & Conformité
- RGPD : anonymisation, minimisation des données, droits d’accès.
- Journalisation des expériences et versioning des données requis en prod.

## Contact
Mainteneur : Your Name <email@example.com>
