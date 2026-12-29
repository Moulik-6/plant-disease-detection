# AgriScan practical lessons

## Lesson 1 | What happens after I press Scan?

A crop is a type of plant, such as cotton. A class is a specific combination such as cotton with bacterial blight. AgriScan has 102 classes across 27 crops. Some classes describe healthy leaves.

1. The page you see is the frontend. React displays the photo and your choices. Find runScan in frontend/src/routes/index.tsx.
2. The frontend sends a request through predict in frontend/src/lib/agriscan-api.ts. An API is an agreed way for two programs to exchange information. The photo, language, optional crop and plot ID travel together.
3. FastAPI receives the request at POST /predict in app/main.py. The pipeline checks photo quality and looks for plant material. A rejected photo can lead to a retake message.
4. Three trained models score the possible classes. A model is software that learned patterns from example images. The ensemble combines the scores using a geometric mean. A class with strong support from all three generally scores well. The system can also flag unfamiliar images.
5. The app estimates the affected area using image colours. The advisory comes from prepared knowledge cards. SQLite stores scan records. The browser displays the returned result.

### Show your guide

Run .\start_agriscan.ps1 from the project folder. Open http://localhost:8080. Use a real leaf photo with Demo mode off. Show the predicted crop, condition and confidence. Then open Field History. If you use demo mode, tell your guide that the results are samples.

### Explain Phase 1

A cached copy is a saved response that the browser can reuse. If the browser keeps an old copy of history, clearing the database might leave a stale copy visible. The service worker now bypasses API responses. Separate offline storage handles queued scans. A queued photo still needs the backend for prediction.

Try explaining why deleting a scan on the server might leave an old copy on a phone. Then point to frontend/public/sw.js and explain the API exclusion.

## Lesson 2 | Follow one plot over time

1. Open My plots and register a farm, a unique plot ID, a crop and a planting date. Saving selects that plot. Check the crop before scanning.
2. Scan two comparable photos of the same plant. Keep lighting, angle and distance similar. Use the same plot ID. Never present repeated copies of one photo as disease progression.
3. Open Field History. A trend needs at least two numeric estimates with the same plot ID, crop and condition. The horizontal spacing represents scan order, not elapsed time. The app does not identify individual plants. Use a separate tracking ID for each plant you intend to follow.
4. Filter the loaded history. Use Print or save PDF, then choose Save as PDF in the browser. The report contains the filtered rows currently loaded. Demo reports are marked.
5. Open Research results. Read the ONNX and PyTorch bars for Ensemble. These figures come from results/v3_onnx_parity.json and cover 4,697 held-out field photos. Your own scans do not update these figures.

### Three numbers to keep separate

- Confidence is the score for one predicted class. A high score can still be wrong.
- Estimated area describes the visible surface flagged by a colour heuristic. A change from 12% to 28% is 16 percentage points. Lighting alone can change it.
- Top-1 accuracy counts how often the highest-scoring answer matched a reference label across a test set. The CPU deployment achieved 86.46% on this benchmark. Five classes lacked field examples.

### Where data lives

PlotBook.tsx saves plot details in this browser's local storage. Clearing site data can erase them. The server links scan records by plot ID. Forgetting a plot leaves those records intact. Avoid reusing an old ID for a different field. HistoryDrawer.tsx groups comparable records. FieldHistoryView.tsx builds the printable report.

### Viva rehearsal

**Why use three models?** They can make different mistakes. On this field benchmark the combined PyTorch model scored 87.06%. Compare each individual model on the same benchmark before claiming improvement.

**Can a falling graph prove a treatment worked?** No. We lack a controlled comparison, and the pictures may be different. We would need consistent measurements and independent evidence.

**What would make severity more trustworthy?** Expert-marked pictures showing leaf and lesion boundaries. Compare predicted areas with those references on unseen plants.

**What did you personally do?** Describe the decisions you made, the tests you personally ran and the parts you can explain. Identify AI-assisted code and testing accurately.

### Practice without notes

Draw the path from photo to result. Explain why a queued photo needs a connection to the server. Show where a plot is stored. Explain how 90% confidence and 5% estimated area can appear together. Repeat the demonstration with a second plot and check that their trends stay separate.
