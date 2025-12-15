# GridWorld demos (matplotlib) and Gymnasium example

Fichiers ajoutés:

- `grid_env.py` : implémente l'environnement GridWorld (sans gym), rendu avec `matplotlib`.
- `agent_random.py` : agent aléatoire qui se déplace jusqu'au goal, visualise un épisode.
- `agent_value_iteration.py` : implémente `value_iteration` et `policy_iteration`, affiche valeurs et politique.
- `agent_moving_goal_episodes.py` : goal change entre épisodes, on recalcule la politique chaque épisode.
- `agent_moving_goal_within_episode.py` : goal se déplace pendant un épisode, la politique est recalculée à ce moment.
- `gym_env.py` : wrapper `gymnasium.Env` pour le même GridWorld (requiert `gymnasium`).
- `run_gym_demo.py` : démo utilisant `gym_env.py` avec agent aléatoire.

Dépendances:

- Python 3.8+
- `matplotlib` (visualisation)
- Optionnel: `gymnasium` si vous voulez exécuter l'exemple Gym

Installation rapide:

```powershell
python -m pip install matplotlib
# optionnel
python -m pip install gymnasium
```

Exécution:

- Agent aléatoire (visualise 1 épisode):
  ```powershell
  python C:/Users/pc/Desktop/IA/agent_random.py
  ```

- Value iteration / Policy iteration demo:
  ```powershell
  python C:/Users/pc/Desktop/IA/agent_value_iteration.py
  ```

- Goal qui bouge entre épisodes:
  ```powershell
  python C:/Users/pc/Desktop/IA/agent_moving_goal_episodes.py
  ```

- Goal qui bouge pendant un épisode:
  ```powershell
  python C:/Users/pc/Desktop/IA/agent_moving_goal_within_episode.py
  ```

- Gymnasium demo (si `gymnasium` installé):
  ```powershell
  python C:/Users/pc/Desktop/IA/run_gym_demo.py
  ```

Notes et remarques:

- Les environnements sont déterministes et simples pour faciliter la visualisation et la convergence.
- `grid_env.GridWorld.render()` affiche les valeurs d'état si fournies et les flèches de la politique.
- Les scripts recalculent la politique par `value_iteration` (ou `policy_iteration`) et affichent la grille.

Si vous voulez que je:
- ajoute une version où l'agent apprend par apprentissage par renforcement (ex: Q-learning),
- ou que je refasse le rendu pour l'export PNG/animation,
dites-le et je peux l'ajouter.
