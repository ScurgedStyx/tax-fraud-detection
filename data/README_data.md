# Données
- `train.csv` : données d'entraînement avec la colonne `target` binaire.
- `test.csv` : données de test avec la colonne `target` binaire.

## Schéma minimal attendu
- Colonnes numériques et catégorielles mélangées, `target` ∈ {0,1}.
- Exemple minimal :
```
amount,channel,region,feature_x,target
1200,web,NA,0.56,0
890,branch,EU,0.22,1
```
