# AgriScan | Five-minute viva presentation and live demonstration

## Before the review

Start the app with .\start_agriscan.ps1. Open http://localhost:8080. Leave Demo mode off for real inference. Open results/field_smoke.json and results/segmentation_pilot.json in separate editor tabs. Have a cotton photo ready from data/external/cotton/original/Original Dataset/Bacterial Blight/BBC00052.jpg. If the server is unavailable, identify the saved results as an earlier run.

## 0:00–0:40 | The problem

Show the scan screen.

“Can a system trained on leaf photos handle a real field background? In our earlier experiment, a laboratory-only system scored 99.93 percent on clean laboratory images and 16.20 percent on field images. That gap motivated separate field evaluation.”

## 0:40–1:30 | A real scan

Choose a photograph and leave crop selection automatic. Start the scan.

“The app first checks the image quality and looks for plant material. It then asks three image models to score the possible conditions. Their combined scores determine the leading prediction. The system can also ask for a clearer image or a crop confirmation.”

## 1:30–2:15 | How to interpret the prediction

Open the model agreement section on an accepted result. Read the actual choices on screen.

“We can inspect the three individual predictions. Agreement is useful, but the models can share an error. In our test, all three called one mango powdery mildew image sooty mould.”

If the image is rejected, show the reason and switch to a different leaf. Do not describe a rejected scan as a disease diagnosis.

## 2:15–3:05 | What the coloured map means

Open the experimental map for a recognised diseased leaf. Use the saved pilot results if the map is unavailable.

“The green region is our estimate of the leaf. Amber shows pixels flagged by a small decision tree. We trained it on simulated spots because we lacked expert outlines. Its average area error on those simulated examples was about two percentage points. We still need expert markings to test real symptoms.”

## 3:05–4:00 | Records and results

Show Field History and the report button. Open Research results.

“A farmer can group scans by plot and review comparable observations. The charts show estimates, and a change in lighting can affect them. On 4,697 field photos the CPU system selected the correct class 86.46 percent of the time. That figure describes the test set. The confidence on an individual scan answers a different question.”

## 4:00–5:00 | Failures and next steps

Show the three unsuccessful cases in results/field_smoke.json.

“Our smaller end-to-end check included 20 photos from the existing test set. Seventeen matched. Two mango photos were misclassified and one wheat photo was rejected before classification. Our next validation needs independent farms, expert labels and observations of people using the app.”

End by explaining your actual contribution and where AI assistance was used. If asked about a component you have not studied, say which evidence you can demonstrate and what remains to verify.
