# Team workflow

Integration target: `deep-learning`. Do not merge work into `main`.

| Member | Branch | Deliverables |
| --- | --- | --- |
| Project lead | feature/abcl | Background replacement, fixed and adaptive consistency objectives, integration |
| Fathy | feature/research-evaluation | Five-paper review, mathematical analysis, experimental protocol, independent results review |
| Mazen | feature/baseline-models | MobileNetV2 and EfficientNetB0 training, checkpoints, logs, model comparison |
| Ali | feature/dataset | Dataset audit, deduplication, group-aware splits, PlantDoc label mapping, documentation |

## Working rules

1. Work on your assigned branch; keep existing legacy assets unchanged unless the change is intentional and reviewed.
2. Before training, agree on shared class labels, train/validation/test manifests, seeds, model-specific preprocessing and metrics. Keep PlantDoc untouched for final external evaluation.
3. Submit pull requests targeting `deep-learning` explicitly (GitHub may default to main). Coordinate changes across branches and merge data/model interfaces before full experiments.
4. Do not commit tokens, .env files, private data, or newly generated large weights. Use an agreed artifact location and record checksum/path/version.
5. The project lead reviews pull requests; every team member must understand the full research method and experimental results.
6. No fabricated metrics. Record run configurations and failures as well as successful runs.

Branch creation does not grant collaborator access. The repository owner must invite teammates separately.
