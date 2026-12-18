# Dataset Notices & Licensing Restrictions

This project utilizes three distinct agricultural image datasets for research, cross-domain validation, and benchmarking of plant leaf disease classification architectures.

---

## Dataset Summary & Licensing

| Dataset | Primary Source | Intended Domain | License / Distribution Terms |
| :--- | :--- | :--- | :--- |
| **PlantVillage** | Hughes & Salathé (2015), [Kaggle abdallahalidev/plantvillage-dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) | Controlled laboratory conditions (single leaf on uniform background) | **CC0 1.0 Universal (Public Domain)** |
| **PlantDoc** | Singh et al. (2019), [GitHub pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset) | In-the-wild field conditions (whole plants, complex backgrounds) | **CC BY 4.0** |
| **PlantWild v1** | Agricultural wild collection, [Kaggle](https://www.kaggle.com/) | Real-world field captures, natural illumination, varied leaf stages | **CC BY-NC-ND 4.0 (non-commercial, no derivatives)** |

---

## Redistribution & Weight Sharing Restrictions

> [!CAUTION]
> **Raw imagery and trained model weights incorporating PlantWild v1 must NOT be redistributed publicly or used commercially.**

1. **Repository Scope (Code, Configs & Manifest Only)**:
   - This repository distributes source code, YAML configurations, evaluation summaries, and `data/manifest_v2.csv` path/split metadata only.
   - No raw dataset imagery or trained model weight binaries (`.pth`, `.onnx`) are stored or redistributed in this repository.

2. **PlantWild v1 Restrictions (`CC BY-NC-ND 4.0`)**:
   - The PlantWild v1 dataset is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License ([CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)).
   - This license expressly forbids commercial use and the public distribution of derivative works.
   - Because model checkpoints trained or fine-tuned on PlantWild incorporate representations of the underlying imagery, **trained weights incorporating PlantWild must not be publicly redistributed or deployed commercially**.

3. **PlantVillage (`CC0 1.0`) & PlantDoc (`CC BY 4.0`)**:
   - PlantVillage is dedicated to the public domain under CC0 1.0; PlantDoc is licensed under CC BY 4.0 (attribution required). Users downloading raw images from upstream sources must comply with each dataset's respective license.

4. **Code vs. Data Separation**:
   - The software, training loops, evaluation suites, and configurations in this repository are licensed under the MIT License (see [LICENSE](LICENSE)).
   - This MIT software license does **not** override upstream dataset licenses or grant rights to redistribute PlantWild imagery or derived weights.
