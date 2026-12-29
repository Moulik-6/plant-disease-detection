# AgriScan | B.Tech project report

## Abstract

AgriScan screens leaf photographs for 102 crop and condition combinations across 27 crops. The project investigates how well classifiers trained with laboratory and field images work on field photographs. It combines three image classifiers, checks whether a photograph is suitable for analysis, estimates symptomatic area and presents multilingual guidance. On the project's existing 4,697-image field benchmark, the CPU ensemble achieved 86.46% top-1 accuracy. A separate application check matched 17 of 20 selected field photographs. An experimental pixel classifier reduced area error on simulated spots. Real lesion boundaries and independent farm trials remain necessary to validate severity.

## Problem and objectives

A photograph taken outdoors can include shadows, several plants, soil and blurred leaves. In the older 38-class experiment, the laboratory-only ensemble achieved 99.93% on clean laboratory images and 16.20% on the field test. The project therefore evaluates field performance separately, gives users a way to inspect model disagreement and records estimates across visits. The newer 102-class benchmark uses different images and cannot establish a direct improvement over that earlier experiment.

## Design and implementation

The React client sends a photo and optional crop, language and plot identifier to FastAPI. Quality checks reject unsuitable photos. A foliage rule can reject non-plant images before classification. EfficientNetV2-S, DINOv2 ViT-B/14 and BioCLIP 2 ViT-L/14 each produce class scores from the same photo at their own input size. The ONNX runtime executes these models on the CPU.

For each class, the ensemble takes a weighted geometric mean of the three probabilities and normalizes the results. A separate uncertainty check uses negative entropy of the arithmetic mean. In automatic mode, ambiguity between crops can trigger a confirmation request. Selecting a crop limits the eligible classes. The model agreement panel shows each model's highest eligible class alongside the number matching the combined prediction. The panel uses the existing predictions without running the models again. Agreement does not measure the probability that an answer is correct.

The application estimates symptomatic leaf area from colour and retrieves prepared integrated pest management guidance in English, Telugu or Hindi. SQLite stores scan history. Browser storage holds plot details and offline requests. Trend charts group records by plot, crop and condition. A plot can contain several plants, so a trend cannot establish treatment effectiveness.

## Evaluation of the existing disease classifiers

The v3 manifest contains 93,310 rows across training, validation, test and out-of-scope partitions. The field test includes 97 of the 102 supported classes. The five remaining classes lack field examples. The following figures use the same 4,697 photographs from the saved ONNX parity experiment.

| Model | CPU top-1 accuracy |
|---|---:|
| EfficientNetV2-S | 83.71% |
| DINOv2 | 82.58% |
| BioCLIP 2 | 80.24% |
| Combined | 86.46% |

The combined CPU model exceeded the highest individual CPU score by 2.75 percentage points. Its macro-F1 was 0.8342. The PyTorch reference achieved 87.06% top-1 accuracy. These are archived benchmark results. The current verification exercised the saved models without repeating the entire benchmark.

## Phase 3 | Experimental segmentation

The dataset folders inspected contained classification labels but no verified lesion outlines. The pilot therefore uses healthy PlantVillage photographs and simulated discoloured regions. The script selects 100 training images and 40 test images from separate manifest splits, checks group separation and generates spots with randomized sizes, colours and opacity. A depth-six decision tree learns to classify individual pixels using red, green and blue values. The app applies this tree within the existing approximate leaf boundary. The amber mask represents possible spots. It cannot explain which pixels influenced the disease classifier.

| Method | Mean Dice overlap | Mean absolute area error |
|---|---:|---:|
| Existing colour rules | 0.58745 | 6.12 percentage points |
| Experimental pixel tree | 0.88865 | 1.96 percentage points |

Dice measures twice the shared spot area divided by the sum of predicted and reference spot areas. A value of one means perfect overlap. Area error measures the absolute difference between the estimated and simulated percentages, averaged across images. Both methods used identical test photographs. The generator used the same colour families in training and testing, and the leaf boundary came from a colour rule. These choices simplify the task. No real-disease severity accuracy can be inferred. The experimental estimate does not affect advice, stored severity, or the disease prediction.

## Phase 4 | Application validation

The test sent photographs to the local prediction endpoint with automatic crop selection and an isolated database. For each of cotton, mango, rice, sugarcane and wheat it selected the first available image of each of four distinct conditions from the existing field test. This deliberate sample tests integration. It cannot substitute for a random independent study.

- 17 of 20 requests matched the reference class. Two returned a different class and one stopped at the foliage check.
- Median request duration was 5.25 seconds during local testing, including image loading and API processing. Other work ran concurrently. This timing includes more than model inference.
- The app returned individual choices for 19 classified images. Eighteen responses included an experimental map.
- The 16 targeted Python tests covered severity, experimental segmentation, ONNX serving and advisory behaviour. All passed. All 32 frontend tests passed. TypeScript, Python linting and the production build passed.

| Reference | Output | Interpretation |
|---|---|---|
| Mango bacterial canker | Sooty mould, uncertain | Two of three models agreed with the output. |
| Mango powdery mildew | Sooty mould, confident | All three models agreed on an incorrect answer. |
| Wheat Septoria blotch | Non-plant rejection | The foliage check prevented classification. |

The wheat example warrants separate review of rejected images. The mango examples show why users need a way to request expert review even when the models agree. These cases were left in the evaluation and were not used to adjust thresholds.

## Independent validation still required

Collect consented photographs from several farms, devices and lighting conditions. Keep every photograph of one plant in the same evaluation group. Record a field code, plant code, date, crop, reference diagnosis, reviewer, device, lighting, app output, rejection reason and elapsed time. Avoid personal identifiers. Have an agricultural specialist label each case before viewing the app prediction. Obtain separate leaf and lesion outlines for severity evaluation. Freeze model settings before testing.

Report exact matches over all submissions, rejection rate, accuracy among accepted cases, per-class recall, Dice and absolute area error. For usability, observe participants selecting a plot, capturing a scan, interpreting uncertainty and retrieving a report. Record completion, time and help needed. No farmer interviews, independent expert labels or physical-device results are claimed.

## Reproduction and evidence

Run from the repository root in PowerShell. Training regenerates the experimental tree and pilot results. The API check regenerates its own results file. Both require the local datasets.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.train_pixel_tree
.\.venv\Scripts\python.exe -m scripts.field_smoke
.\.venv\Scripts\python.exe -m pytest -q tests/app/test_segmentation.py tests/app/test_severity.py tests/app/test_v3_onnx_serving.py tests/app/test_advisory.py
Set-Location frontend
npm.cmd test
npm.cmd run build
~~~

Evidence files include results/manifest_v3_audit.json, results/v3_onnx_parity.json, results/v3_ensemble_eval.json, results/segmentation_pilot.json and results/field_smoke.json. The older experiment is documented in docs/results.md. Dataset conditions are recorded in NOTICE.md.

## Conclusion

The deployed ensemble improved field classification over the individual CPU models in the archived benchmark. The additional checks exposed both a false rejection and confident misclassification. The segmentation experiment supports further investigation with annotated real leaves. Its current role is an experimental visualization.
