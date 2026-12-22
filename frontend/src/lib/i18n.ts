import type { Diagnosis } from "./agriscan-api";

export type Lang = "en" | "te" | "hi";

const en = {
  lang: "en" as Lang,
  tagline: "Leaf disease diagnosis",
  online: "Backend online",
  offline: "Backend offline",
  checking: "Checking…",
  demo: "Demo mode",
  history: "History",
  historyEmpty: "No scans yet.",
  clear: "Clear history",
  uploadTitle: "Drop a leaf photo here",
  uploadHint: "or tap to choose a file",
  camera: "Use camera",
  browse: "Choose photo",
  replace: "Change photo",
  scan: "Scan Leaf",
  scanning: "Analysing leaf…",
  confident: "Confident diagnosis",
  uncertain: "Uncertain — verify before acting",
  not_recognised: "Not recognised (out of distribution)",
  poorQuality: "Photo quality too low",
  notAPlant: "Not a plant leaf",
  unknownCrop: "Unknown",
  crop: "Crop",
  disease: "Disease",
  latency: "Latency",
  confidence: "Confidence",
  differentials: "Top 3 differential diagnoses",
  gradcam: "Grad-CAM viewer",
  slider: "Slider",
  sideBySide: "Side by side",
  original: "Original",
  heatmap: "Heatmap",
  noHeatmap: "No heatmap returned.",
  advisory: "IPM field advisory",
  triage: "Safe triage steps",
  symptomsToVerify: "Symptoms to verify",
  culturalControls: "Cultural controls",
  organicBiological: "Organic & biological",
  chemicalActiveIngredients: "Chemical active ingredients",
  prevention: "Prevention",
  safetyNote: "Safety note",
  treatment: "Treatment advice",
  lowWarning: "Low confidence: do not apply chemical treatment until a specialist confirms the diagnosis.",
  noAdvisory: "No IPM advisory details available for this scan.",
  untranslatedAdvisoryNote: "",
  demoHint: "Demo mode is on — results use sample data.",
  emptyResult: "Upload a leaf photo and tap Scan Leaf to see the diagnosis.",
  cropLabel: "Crop (optional)",
  cropAuto: "Auto-detect",
  confirmCropTitle: "Confirm crop to narrow diagnosis",
  confirmCropHint: "Visual symptoms match multiple crops closely. Select the crop below to re-scan:",
  confirmCropKeepAuto: "Keep auto-detect",
  cropFilteredBadge: "Filtered",
  plotIdLabel: "Field / Plot ID (optional)",
  plotIdPlaceholder: "e.g. north-block-2",
  weatherToggleLabel: "Check spray weather (GPS)",
  gradcamToggleLabel: "Include Grad-CAM heatmap",
  precheckWarningTitle: "Quick photo check",
  precheckDark: "Photo looks dim — move to brighter indirect daylight.",
  precheckBright: "Photo has bright glare — tilt away from direct sun.",
  precheckBlurry: "Photo looks soft — tap leaf to focus before scanning.",
  precheckLowGreen: "Little green foliage detected — frame a single leaf closely.",
  retakeTitle: "Retake Photo for Clear Screening",
  retakeReasonLabel: "Gate reason",
  retakeAction: "Choose or retake photo",
  retakeChecklist: "Hold camera 15–30 cm away in bright indirect daylight with one leaf filling the frame.",
  severityLabel: "Heuristic severity proxy",
  severityProxyNote: "Color/Grad-CAM screening proxy only — verify actual field spread in person.",
  affectedArea: "Proxy lesion area",
  weatherTitle: "Open-Meteo spray window",
  spraySafeBadge: "Favorable to spray",
  sprayHoldBadge: "Hold spraying (24h)",
  blightRiskBadge: "48h fungal/blight risk",
  rainLabel: "Rain",
  windLabel: "Wind",
  humidityLabel: "48h RH",
  opacityMode: "Opacity",
  overlayOpacity: "Heatmap opacity",
  plotFilterPlaceholder: "Filter by Plot ID…",
  filterBtn: "Filter",
  plotTimelineTitle: "Severity progression (proxy %)",
  diagnosticsTitle: "Model Diagnostics",
  diagnosticsBackend: "Backend",
  diagnosticsMode: "Mode",
  diagnosticsModels: "Models",
  diagnosticsEnergy: "Latest Energy OOD",
  diagnosticsThreshold: "Energy threshold",
  diagnosticsOodNegEnt: "Latest Neg-Entropy OOD",
  diagnosticsOodThreshold: "OOD threshold",
  diagnosticsNoScan: "Run a scan to inspect live OOD score.",
  kvkTitle: "Escalate to KVK / Agronomist",
  kvkSubtitle: "Share this uncertain scan packet with a local extension officer before applying sprays.",
  kvkCopy: "Copy summary",
  kvkCopied: "Copied!",
  kvkShare: "Share",
  kvkPrint: "Print",
  tabAll: "All",
  tabVerify: "Verify",
  tabOrganic: "Organic",
  tabChemical: "Chemical",
  tabPrevention: "Prevention",
  ttsListen: "Listen",
  ttsStop: "Stop",
  ttsNoVoiceNotice: "No local voice pack detected for this language on your device.",
  feedbackTitle: "Verify / Correct Diagnosis",
  feedbackSubtitle: "Your field feedback improves future smartphone screening accuracy.",
  feedbackCorrectBtn: "Looks right",
  feedbackWrongBtn: "Correct label",
  feedbackSelectLabel: "Select true crop & condition",
  feedbackNotesPlaceholder: "Optional field notes (e.g., leaf underside, lighting, crop stage)…",
  feedbackSubmit: "Submit feedback",
  feedbackSubmitted: "Thank you — feedback recorded for active learning.",
  feedbackError: "Could not submit feedback right now.",
};

type Dict = typeof en;

const te: Dict = {
  lang: "te",
  tagline: "ఆకు వ్యాధి నిర్ధారణ",
  online: "సర్వర్ ఆన్‌లైన్",
  offline: "సర్వర్ ఆఫ్‌లైన్",
  checking: "తనిఖీ…",
  demo: "డెమో మోడ్",
  history: "చరిత్ర",
  historyEmpty: "ఇంకా స్కాన్‌లు లేవు.",
  clear: "చరిత్ర తొలగించు",
  uploadTitle: "ఆకు ఫోటోను ఇక్కడ వదలండి",
  uploadHint: "లేదా ఫైల్ ఎంచుకోవడానికి నొక్కండి",
  camera: "కెమెరా",
  browse: "ఫోటో ఎంచుకోండి",
  replace: "ఫోటో మార్చు",
  scan: "ఆకును స్కాన్ చేయి",
  scanning: "ఆకును విశ్లేషిస్తోంది…",
  confident: "నమ్మకమైన నిర్ధారణ",
  uncertain: "అనిశ్చితం — చర్యకు ముందు నిర్ధారించండి",
  not_recognised: "గుర్తించబడలేదు",
  poorQuality: "ఫోటో నాణ్యత తక్కువగా ఉంది",
  notAPlant: "మొక్క ఆకు కాదు",
  unknownCrop: "తెలియదు",
  crop: "పంట",
  disease: "వ్యాధి",
  latency: "సమయం",
  confidence: "నమ్మకం",
  differentials: "మొదటి 3 అవకాశాలు",
  gradcam: "Grad-CAM వీక్షణ",
  slider: "స్లైడర్",
  sideBySide: "పక్కపక్కన",
  original: "అసలు",
  heatmap: "హీట్‌మ్యాప్",
  noHeatmap: "హీట్‌మ్యాప్ రాలేదు.",
  advisory: "IPM క్షేత్ర సలహా",
  triage: "సురక్షిత ప్రాథమిక చర్యలు",
  symptomsToVerify: "నిర్ధారించాల్సిన లక్షణాలు",
  culturalControls: "సాగు నియంత్రణ చర్యలు",
  organicBiological: "సేంద్రీయ & జీవ నియంత్రణ",
  chemicalActiveIngredients: "రసాయన క్రియాశీల పదార్థాలు",
  prevention: "నివారణ చర్యలు",
  safetyNote: "భద్రతా గమనిక",
  treatment: "చికిత్స సలహా",
  lowWarning: "తక్కువ నమ్మకం: నిపుణుడు నిర్ధారించే వరకు రసాయనాలు వాడవద్దు.",
  noAdvisory: "ఈ స్కాన్‌కు IPM సలహా వివరాలు అందుబాటులో లేవు.",
  untranslatedAdvisoryNote: "గమనిక: వ్యాధి-నిర్దిష్ట IPM వివరాలు ప్రస్తుతం ఆంగ్లంలో చూపబడుతున్నాయి.",
  demoHint: "డెమో మోడ్ ఆన్‌లో ఉంది — నమూనా డేటా.",
  emptyResult: "ఆకు ఫోటో అప్‌లోడ్ చేసి స్కాన్ నొక్కండి.",
  cropLabel: "పంట (ఐచ్ఛికం)",
  cropAuto: "స్వయంచాలకంగా గుర్తించు",
  confirmCropTitle: "నిర్ధారణ కోసం పంటను ఖరారు చేయండి",
  confirmCropHint: "లక్షణాలు ఒకటి కంటే ఎక్కువ పంటలకు దగ్గరగా ఉన్నాయి. మళ్లీ స్కాన్ చేయడానికి పంటను ఎంచుకోండి:",
  confirmCropKeepAuto: "ఆటో-డిటెక్ట్‌లో ఉంచండి",
  cropFilteredBadge: "ఫిల్టర్ చేయబడింది",
  plotIdLabel: "పొలం / ప్లాట్ ID (ఐచ్ఛికం)",
  plotIdPlaceholder: "ఉదా. north-block-2",
  weatherToggleLabel: "పిచికారీ వాతావరణం తనిఖీ (GPS)",
  gradcamToggleLabel: "Grad-CAM హీట్‌మ్యాప్ చేర్చు",
  precheckWarningTitle: "ఫోటో ప్రాథమిక తనిఖీ",
  precheckDark: "ఫోటో చీకటిగా ఉంది — ప్రకాశవంతమైన పరోక్ష వెలుతురులోకి వెళ్ళండి.",
  precheckBright: "ఎండ మెరుపు ఎక్కువగా ఉంది — నేరుగా ఎండ పడకుండా తిప్పండి.",
  precheckBlurry: "ఫోటో మసకగా ఉంది — ఫోకస్ చేసి మళ్ళీ తీయండి.",
  precheckLowGreen: "ఆకు తక్కువగా కనిపిస్తోంది — ఒకే ఆకును దగ్గరగా ఫ్రేమ్ చేయండి.",
  retakeTitle: "స్పష్టమైన పరీక్ష కోసం ఫోటోను మళ్లీ తీయండి",
  retakeReasonLabel: "కారణం",
  retakeAction: "కొత్త ఫోటో తీయండి / ఎంచుకోండి",
  retakeChecklist: "ప్రకాశవంతమైన పరోక్ష పగటి వెలుతురులో 15–30 సెం.మీ. దూరం నుండి ఒకే ఆకును స్పష్టంగా తీయండి.",
  severityLabel: "అంచనా తీవ్రత (ప్రాక్సీ)",
  severityProxyNote: "రంగు/Grad-CAM ఆధారిత అంచనా మాత్రమే — పొలంలో స్వయంగా నిర్ధారించండి.",
  affectedArea: "ప్రభావిత ప్రాంతం (అంచనా)",
  weatherTitle: "Open-Meteo పిచికారీ వాతావరణం",
  spraySafeBadge: "పిచికారీకి అనుకూలం",
  sprayHoldBadge: "పిచికారీ ఆపండి (24గం)",
  blightRiskBadge: "48గం శిలీంధ్ర/బ్లైట్ ప్రమాదం",
  rainLabel: "వర్షం",
  windLabel: "గాలి",
  humidityLabel: "48గం తేమ",
  opacityMode: "పారదర్శకత",
  overlayOpacity: "హీట్‌మ్యాప్ పారదర్శకత",
  plotFilterPlaceholder: "ప్లాట్ ID ద్వారా ఫిల్టర్…",
  filterBtn: "ఫిల్టర్",
  plotTimelineTitle: "తీవ్రత పురోగతి (అంచనా %)",
  diagnosticsTitle: "మోడల్ డయాగ్నస్టిక్స్",
  diagnosticsBackend: "బ్యాకెండ్",
  diagnosticsMode: "మోడ్",
  diagnosticsModels: "మోడళ్లు",
  diagnosticsEnergy: "తాజా Energy OOD",
  diagnosticsThreshold: "Energy పరిమితి",
  diagnosticsOodNegEnt: "తాజా Neg-Entropy OOD",
  diagnosticsOodThreshold: "OOD పరిమితి",
  diagnosticsNoScan: "లైవ్ OOD స్కోర్ చూడటానికి స్కాన్ చేయండి.",
  kvkTitle: "KVK / వ్యవసాయ నిపుణుడికి పంపండి",
  kvkSubtitle: "పిచికారీకి ముందు ఈ అనిశ్చిత స్కాన్ వివరాలను స్థానిక అధికారితో పంచుకోండి.",
  kvkCopy: "సారాంశం కాపీ",
  kvkCopied: "కాపీ అయింది!",
  kvkShare: "పంచుకోండి",
  kvkPrint: "ప్రింట్",
  tabAll: "అన్నీ",
  tabVerify: "తనిఖీ",
  tabOrganic: "సేంద్రీయ",
  tabChemical: "రసాయన",
  tabPrevention: "నివారణ",
  ttsListen: "వినండి",
  ttsStop: "ఆపు",
  ttsNoVoiceNotice: "ఈ పరికరంలో తెలుగు వాయిస్ ప్యాక్ అందుబాటులో లేదు; ఆడియో పనిచేయకపోవచ్చు.",
  feedbackTitle: "నిర్ధారణను ధృవీకరించండి / సవరించండి",
  feedbackSubtitle: "మీ క్షేత్ర ఫీడ్‌బ్యాక్ భవిష్యత్తు స్మార్ట్‌ఫోన్ పరీక్ష ఖచ్చితత్వాన్ని మెరుగుపరుస్తుంది.",
  feedbackCorrectBtn: "సరిగ్గా ఉంది",
  feedbackWrongBtn: "సరైన లేబుల్ ఎంచుకోండి",
  feedbackSelectLabel: "సరైన పంట & వ్యాధిని ఎంచుకోండి",
  feedbackNotesPlaceholder: "పొలం గమనికలు (ఐచ్ఛికం: ఆకు అడుగు భాగం, వెలుతురు, పంట దశ)…",
  feedbackSubmit: "ఫీడ్‌బ్యాక్ పంపండి",
  feedbackSubmitted: "ధన్యవాదాలు — ఫీడ్‌బ్యాక్ నమోదైంది.",
  feedbackError: "ప్రస్తుతం ఫీడ్‌బ్యాక్ పంపడం సాధ్యం కాలేదు.",
};

const hi: Dict = {
  lang: "hi",
  tagline: "पत्ती रोग निदान",
  online: "सर्वर ऑनलाइन",
  offline: "सर्वर ऑफ़लाइन",
  checking: "जाँच…",
  demo: "डेमो मोड",
  history: "इतिहास",
  historyEmpty: "अभी कोई स्कैन नहीं।",
  clear: "इतिहास मिटाएँ",
  uploadTitle: "पत्ती की फ़ोटो यहाँ छोड़ें",
  uploadHint: "या फ़ाइल चुनने के लिए टैप करें",
  camera: "कैमरा",
  browse: "फ़ोटो चुनें",
  replace: "फ़ोटो बदलें",
  scan: "पत्ती स्कैन करें",
  scanning: "पत्ती का विश्लेषण…",
  confident: "विश्वसनीय निदान",
  uncertain: "अनिश्चित — कार्रवाई से पहले पुष्टि करें",
  not_recognised: "पहचाना नहीं गया",
  poorQuality: "फ़ोटो की गुणवत्ता कम है",
  notAPlant: "पौधे की पत्ती नहीं है",
  unknownCrop: "अज्ञात",
  crop: "फसल",
  disease: "रोग",
  latency: "समय",
  confidence: "विश्वास",
  differentials: "शीर्ष 3 संभावित निदान",
  gradcam: "Grad-CAM दृश्य",
  slider: "स्लाइडर",
  sideBySide: "साथ-साथ",
  original: "मूल",
  heatmap: "हीटमैप",
  noHeatmap: "हीटमैप नहीं मिला।",
  advisory: "IPM खेत सलाह",
  triage: "सुरक्षित प्राथमिक कदम",
  symptomsToVerify: "पुष्टि करने के लक्षण",
  culturalControls: "कृषि नियंत्रण उपाय",
  organicBiological: "जैविक व ऑर्गेनिक उपाय",
  chemicalActiveIngredients: "रासायनिक सक्रिय घटक",
  prevention: "रोकथाम उपाय",
  safetyNote: "सुरक्षा नोट",
  treatment: "उपचार सलाह",
  lowWarning: "कम विश्वास: विशेषज्ञ की पुष्टि तक रासायनिक उपचार न करें।",
  noAdvisory: "इस स्कैन के लिए कोई IPM सलाह उपलब्ध नहीं है।",
  untranslatedAdvisoryNote: "नोट: रोग-विशिष्ट IPM विवरण फ़िलहाल अंग्रेज़ी में दिखाए जा रहे हैं।",
  demoHint: "डेमो मोड चालू है — नमूना डेटा।",
  emptyResult: "पत्ती की फ़ोटो अपलोड करें और स्कैन दबाएँ।",
  cropLabel: "फ़सल (वैकल्पिक)",
  cropAuto: "स्वतः पहचानें",
  confirmCropTitle: "सटीक निदान के लिए फ़सल की पुष्टि करें",
  confirmCropHint: "लक्षण एक से अधिक फ़सलों से मिलते-जुलते हैं। पुनः स्कैन करने के लिए नीचे फ़सल चुनें:",
  confirmCropKeepAuto: "ऑटो-पहचान रखें",
  cropFilteredBadge: "फ़िल्टर किया गया",
  plotIdLabel: "खेत / प्लॉट ID (वैकल्पिक)",
  plotIdPlaceholder: "जैसे north-block-2",
  weatherToggleLabel: "छिड़काव मौसम जाँचें (GPS)",
  gradcamToggleLabel: "Grad-CAM हीटमैप शामिल करें",
  precheckWarningTitle: "त्वरित फ़ोटो जाँच",
  precheckDark: "फ़ोटो धुंधली/अंधेरी है — उजली अप्रत्यक्ष रोशनी में जाएँ।",
  precheckBright: "तेज़ चमक है — सीधी धूप से थोड़ा मोड़कर लें।",
  precheckBlurry: "फ़ोटो फ़ोकस में नहीं है — पत्ती पर टैप कर स्थिर पकड़ें।",
  precheckLowGreen: "हरी पत्ती कम दिख रही है — एक पत्ती को पास से फ़्रेम करें।",
  retakeTitle: "स्पष्ट जाँच के लिए फ़ोटो दोबारा लें",
  retakeReasonLabel: "कारण",
  retakeAction: "नई फ़ोटो लें या चुनें",
  retakeChecklist: "दिन के उजाले में 15–30 सेमी दूर से एक पत्ती की साफ़ फ़ोटो लें।",
  severityLabel: "अनुमानित गंभीरता (प्रॉक्सी)",
  severityProxyNote: "केवल रंग/Grad-CAM अनुमान — खेत में स्वयं पुष्टि करें।",
  affectedArea: "अनुमानित प्रभावित क्षेत्र",
  weatherTitle: "Open-Meteo छिड़काव मौसम",
  spraySafeBadge: "छिड़काव के लिए अनुकूल",
  sprayHoldBadge: "छिड़काव रोकें (24घं)",
  blightRiskBadge: "48घं फफूंद/झुलसा जोखिम",
  rainLabel: "बारिश",
  windLabel: "हवा",
  humidityLabel: "48घं नमी",
  opacityMode: "पारदर्शिता",
  overlayOpacity: "हीटमैप पारदर्शिता",
  plotFilterPlaceholder: "प्लॉट ID से फ़िल्टर…",
  filterBtn: "फ़िल्टर",
  plotTimelineTitle: "गंभीरता प्रगति (अनुमानित %)",
  diagnosticsTitle: "मॉडल डायग्नोस्टिक्स",
  diagnosticsBackend: "बैकएंड",
  diagnosticsMode: "मोड",
  diagnosticsModels: "मॉडल",
  diagnosticsEnergy: "नवीनतम Energy OOD",
  diagnosticsThreshold: "Energy सीमा",
  diagnosticsOodNegEnt: "नवीनतम Neg-Entropy OOD",
  diagnosticsOodThreshold: "OOD सीमा",
  diagnosticsNoScan: "लाइव OOD स्कोर देखने के लिए स्कैन करें।",
  kvkTitle: "KVK / कृषि विशेषज्ञ को भेजें",
  kvkSubtitle: "छिड़काव से पहले यह अनिश्चित रिपोर्ट स्थानीय कृषि अधिकारी को साझा करें।",
  kvkCopy: "सारांश कॉपी करें",
  kvkCopied: "कॉपी हो गया!",
  kvkShare: "साझा करें",
  kvkPrint: "प्रिंट",
  tabAll: "सभी",
  tabVerify: "जाँचें",
  tabOrganic: "जैविक",
  tabChemical: "रासायनिक",
  tabPrevention: "रोकथाम",
  ttsListen: "सुनें",
  ttsStop: "रोकें",
  ttsNoVoiceNotice: "इस डिवाइस पर इस भाषा का वॉइस पैक उपलब्ध नहीं है; ऑडियो काम न कर सकता है।",
  feedbackTitle: "निदान की पुष्टि / सुधार करें",
  feedbackSubtitle: "आपका खेत फ़ीडबैक भविष्य में स्मार्टफोन जांच की सटीकता बढ़ाता है।",
  feedbackCorrectBtn: "सही है",
  feedbackWrongBtn: "सही लेबल चुनें",
  feedbackSelectLabel: "सही फसल व रोग चुनें",
  feedbackNotesPlaceholder: "वैकल्पिक टिप्पणी (जैसे पत्ती की निचली सतह, रोशनी, फसल अवस्था)…",
  feedbackSubmit: "फ़ीडबैक भेजें",
  feedbackSubmitted: "धन्यवाद — फ़ीडबैक सक्रिय शिक्षण के लिए दर्ज हो गया।",
  feedbackError: "अभी फ़ीडबैक भेजा नहीं जा सका।",
};

export const dictionaries: Record<Lang, Dict> = { en, te, hi };
export type T = Dict;

type LocalizedPair = { te: string; hi: string };

const REJECTION_REASON_MESSAGES: Record<string, LocalizedPair> = {
  image_too_dark: {
    te: "అప్‌లోడ్ చేసిన ఫోటో ఆకు లక్షణాలను స్పష్టంగా చూడటానికి చాలా చీకటిగా ఉంది.",
    hi: "अपलोड की गई फ़ोटो पत्ती के लक्षणों को स्पष्ट रूप से देखने के लिए बहुत अंधेरी है।",
  },
  image_overexposed: {
    te: "అప్‌లోడ్ చేసిన ఫోటో అధిక వెలుతురు లేదా తీవ్రమైన మెరుపు వల్ల మసకబారింది.",
    hi: "अपलोड की गई फ़ोटो अत्यधिक रोशनी या तेज़ चमक के कारण धुंधली हो गई है।",
  },
  image_too_blurry: {
    te: "అప్‌లోడ్ చేసిన ఫోటో ఫోకస్ లేకుండా మసకగా ఉంది, దీనివల్ల వ్యాధి మచ్చలు స్పష్టంగా కనిపించడం లేదు.",
    hi: "अपलोड की गई फ़ोटो फ़ोकस से बाहर या धुंधली है, जिससे रोग के बारीक धब्बे छिप रहे हैं।",
  },
  flat_or_blank_image: {
    te: "అప్‌లోడ్ చేసిన చిత్రం ఆకు ఆకృతి లేకుండా ఖాళీగా లేదా ఒకే రంగులో కనిపిస్తోంది. దయచేసి మంచి వెలుతురులో ఒక మొక్క ఆకు యొక్క స్పష్టమైన ఫోటోను అప్‌లోడ్ చేయండి.",
    hi: "अपलोड की गई छवि पत्ती की बनावट के बिना खाली या एकसमान दिखती है। कृपया अच्छी रोशनी में एक पौधे की पत्ती की स्पष्ट फ़ोटो अपलोड करें।",
  },
  document_or_achromatic_image: {
    te: "అప్‌లోడ్ చేసిన చిత్రం మొక్క ఆకులా కాకుండా పత్రం, స్క్రీన్‌షాట్ లేదా సాధారణ దృశ్యంలా ఉంది. దయచేసి మంచి వెలుతురులో ఒక మొక్క ఆకు యొక్క స్పష్టమైన ఫోటోను అప్‌లోడ్ చేయండి.",
    hi: "अपलोड की गई छवि पौधे की पत्ती के बजाय दस्तावेज़, स्क्रीनशॉट या सामान्य दृश्य जैसी प्रतीत होती है। कृपया अच्छी रोशनी में एक पौधे की पत्ती की स्पष्ट फ़ोटो अपलोड करें।",
  },
  insufficient_foliage: {
    te: "అప్‌లోడ్ చేసిన చిత్రంలో మొక్క ఆకులు ఉన్నట్లు కనిపించడం లేదు. దయచేసి మంచి వెలుతురులో ఒక మొక్క ఆకు యొక్క స్పష్టమైన ఫోటోను అప్‌లోడ్ చేయండి.",
    hi: "अपलोड की गई छवि में पौधे की पत्तियाँ दिखाई नहीं दे रही हैं। कृपया अच्छी रोशनी में एक पौधे की पत्ती की स्पष्ट फ़ोटो अपलोड करें।",
  },
};

const REJECTION_REASON_RETAKE_TIPS: Record<string, LocalizedPair> = {
  image_too_dark: {
    te: "ఆకును ప్రకాశవంతమైన పరోక్ష పగటి వెలుతురులో లేదా నీడ లేని బయటి వెలుతురులో ఉంచి, ఆకుపై నీడ పడకుండా మళ్లీ ఫోటో తీయండి.",
    hi: "पत्ती को तेज़ अप्रत्यक्ष दिन की रोशनी या बिना छाया वाली खुली रोशनी में ले जाएँ और पत्ती पर परछाई डाले बिना दोबारा फ़ोटो लें।",
  },
  image_overexposed: {
    te: "నేరుగా పడే ఎండ నుండి పక్కకు జరిగి, కెమెరా ఫ్లాష్ వాడకుండా, మెరుపు తగ్గడానికి ఆకును కొద్దిగా వాలుగా పట్టుకుని మళ్లీ ఫోటో తీయండి.",
    hi: "सीधी तेज़ धूप से हटें, कैमरे के फ़्लैश का उपयोग न करें, और चमक से बचने के लिए पत्ती को हल्के कोण पर पकड़कर दोबारा फ़ोटो लें।",
  },
  image_too_blurry: {
    te: "ఫోన్‌ను ఆకు నుండి 15–30 సెం.మీ. దూరంలో స్థిరంగా పట్టుకుని, ఫోకస్ కోసం స్క్రీన్‌పై ఆకుపై నొక్కి, ఈనెలు మరియు మచ్చలు స్పష్టంగా కనిపించిన తర్వాత ఫోటో తీయండి.",
    hi: "फ़ोन को पत्ती से 15–30 सेमी दूर स्थिर पकड़ें, फ़ोकस करने के लिए स्क्रीन पर पत्ती पर टैप करें, और नसें व धब्बे साफ़ दिखने के बाद ही फ़ोटो लें।",
  },
};

const STANDARD_TEXT_TRANSLATIONS: Record<string, LocalizedPair> = {
  // Quality Gate messages & retake tips
  "Uploaded photo is too dark to clearly inspect leaf symptoms.": REJECTION_REASON_MESSAGES["image_too_dark"]!,
  "Move the leaf into brighter indirect daylight or shade-free outdoor light and retake the photo without casting a shadow over the leaf.":
    REJECTION_REASON_RETAKE_TIPS["image_too_dark"]!,
  "Uploaded photo is overexposed or washed out by harsh glare.": REJECTION_REASON_MESSAGES["image_overexposed"]!,
  "Step out of direct harsh sunlight, avoid camera flash, and hold the leaf at a slight angle to prevent bright glare before retaking.":
    REJECTION_REASON_RETAKE_TIPS["image_overexposed"]!,
  "Uploaded photo appears out of focus or blurry, hiding fine disease spots.": REJECTION_REASON_MESSAGES["image_too_blurry"]!,
  "Hold the phone steady 15-30 cm from the leaf, tap the leaf on screen to focus, and wait until the veins and spots look sharp before capturing.":
    REJECTION_REASON_RETAKE_TIPS["image_too_blurry"]!,

  // Plant Gate messages
  "Uploaded image appears blank or uniform without leaf texture. Please upload a clear, well-lit photo of a single plant leaf.":
    REJECTION_REASON_MESSAGES["flat_or_blank_image"]!,
  "Uploaded image appears to be a document, screenshot, or neutral scene rather than a plant leaf. Please upload a clear, well-lit photo of a single plant leaf.":
    REJECTION_REASON_MESSAGES["document_or_achromatic_image"]!,
  "Uploaded image does not appear to contain plant foliage. Please upload a clear, well-lit photo of a single plant leaf.":
    REJECTION_REASON_MESSAGES["insufficient_foliage"]!,

  // Standard uncertain / not_recognised summary & triage steps
  "Confidence is too low for a reliable disease identification. Do not apply chemical sprays based on an uncertain scan.": {
    te: "నమ్మకమైన వ్యాధి నిర్ధారణకు విశ్వసనీయత చాలా తక్కువగా ఉంది. అనిశ్చిత స్కాన్ ఆధారంగా రసాయన పిచికారీ చేయవద్దు.",
    hi: "विश्वसनीय रोग पहचान के लिए विश्वास स्तर बहुत कम है। अनिश्चित स्कैन के आधार पर रासायनिक छिड़काव न करें।",
  },
  "Condition not recognised with sufficient confidence. Follow safe field triage before treating.": {
    te: "తగినంత విశ్వసనీయతతో వ్యాధి గుర్తించబడలేదు. చికిత్సకు ముందు సురక్షిత ప్రాథమిక చర్యలు పాటించండి.",
    hi: "पर्याप्त विश्वास के साथ स्थिति की पहचान नहीं हो सकी। उपचार से पहले सुरक्षित प्राथमिक कदम अपनाएँ।",
  },
  "Retake a close-up, sharp photo of a single affected leaf in bright indirect daylight.": {
    te: "ప్రకాశవంతమైన పరోక్ష పగటి వెలుతురులో బాధిత ఆకు యొక్క దగ్గరి, స్పష్టమైన ఫోటోను మళ్లీ తీయండి.",
    hi: "तेज़ अप्रत्यक्ष दिन की रोशनी में प्रभावित पत्ती की पास से स्पष्ट फ़ोटो दोबारा लें।",
  },
  "Inspect leaf undersides, stems, crown/collar, and roots for insects, webbing, ooze, or rot.": {
    te: "కీటకాలు, గూడు, స్రావం లేదా కుళ్లు ఉన్నాయో లేదో ఆకుల అడుగు భాగం, కాండం, మొదలు మరియు వేర్లను పరిశీలించండి.",
    hi: "कीट, जाले, रिसाव या सड़न के लिए पत्ती के निचले हिस्से, तने, कॉलर और जड़ों की जाँच करें।",
  },
  "Check recent irrigation, fertilizer burn, or micronutrient deficiency patterns across the field.": {
    te: "పొలంలో ఇటీవలి నీటిపారుదల, ఎరువుల దహనం లేదా సూక్ష్మపోషక లోపం లక్షణాలను పరిశీలించండి.",
    hi: "खेत में हाल की सिंचाई, उर्वरक से झुलसाव या सूक्ष्म पोषक तत्वों की कमी के पैटर्न की जाँच करें।",
  },
  "Share clear photos and field history with a local agronomist or Krishi Vigyan Kendra (KVK) before treating.": {
    te: "చికిత్సకు ముందు స్పష్టమైన ఫోటోలు మరియు పొలం వివరాలను స్థానిక వ్యవసాయ శాస్త్రవేత్త లేదా కృషి విజ్ఞాన కేంద్రం (KVK) తో పంచుకోండి.",
    hi: "उपचार से पहले स्पष्ट फ़ोटो और खेत का विवरण स्थानीय कृषि विशेषज्ञ या कृषि विज्ञान केंद्र (KVK) के साथ साझा करें।",
  },

  // Standard safety note & caution
  "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and strictly follow local agricultural extension label rates, crop-stage restrictions, protective equipment rules, and pre-harvest intervals (PHI).":
    {
      te: "క్రియాశీల పదార్థాలు ప్రాథమిక IPM మార్గదర్శకత్వం కోసం మాత్రమే ఇవ్వబడ్డాయి. క్షేత్రంలో నిర్ధారణను ఎల్లప్పుడూ ధృవీకరించి, స్థానిక వ్యవసాయ విస్తరణ లేబుల్ మోతాదులు, పంట దశ నిబంధనలు, రక్షణ పరికరాల నియమాలు మరియు పంట కోతకు ముందు విరామ కాలాన్ని (PHI) ఖచ్చితంగా పాటించండి.",
      hi: "सक्रिय घटक केवल प्रारंभिक IPM मार्गदर्शन के लिए सूचीबद्ध हैं। हमेशा खेत में निदान की पुष्टि करें और स्थानीय कृषि विस्तार लेबल दरों, फसल-अवस्था प्रतिबंधों, सुरक्षात्मक उपकरण नियमों तथा पूर्व-कटाई अंतराल (PHI) का कड़ाई से पालन करें।",
    },
  "Active ingredients are listed for preliminary IPM guidance only. Always verify the diagnosis in the field and follow local agricultural extension label rates and pre-harvest intervals (PHI).":
    {
      te: "క్రియాశీల పదార్థాలు ప్రాథమిక IPM మార్గదర్శకత్వం కోసం మాత్రమే ఇవ్వబడ్డాయి. క్షేత్రంలో నిర్ధారణను ఎల్లప్పుడూ ధృవీకరించి, స్థానిక వ్యవసాయ విస్తరణ లేబుల్ మోతాదులు మరియు పంట కోతకు ముందు విరామ కాలాన్ని (PHI) పాటించండి.",
      hi: "सक्रिय घटक केवल प्रारंभिक IPM मार्गदर्शन के लिए सूचीबद्ध हैं। हमेशा खेत में निदान की पुष्टि करें और स्थानीय कृषि विस्तार लेबल दरों तथा पूर्व-कटाई अंतराल (PHI) का पालन करें।",
    },
  "This diagnosis is a preliminary screening aid and not a certified expert diagnosis. For severe crop symptoms, consult a certified local agricultural extension officer or agronomist.":
    {
      te: "ఈ నిర్ధారణ ప్రాథమిక పరీక్ష సహాయం మాత్రమే, ధృవీకరించబడిన నిపుణుల నిర్ధారణ కాదు. తీవ్రమైన పంట లక్షణాల కోసం ధృవీకరించబడిన స్థానిక వ్యవసాయ విస్తరణ అధికారిని లేదా వ్యవసాయ శాస్త్రవేత్తను సంప్రదించండి.",
      hi: "यह निदान केवल प्रारंभिक जांच सहायता है, प्रमाणित विशेषज्ञ निदान नहीं। गंभीर फसल लक्षणों के लिए प्रमाणित स्थानीय कृषि विस्तार अधिकारी या कृषि विज्ञानी से परामर्श करें।",
    },
};

export function translateStandardText(
  text: string,
  lang: Lang,
  rejectionMap?: Record<string, LocalizedPair>,
  rejectionReason?: string,
): { text: string; translated: boolean } {
  if (!text) return { text: "", translated: true };
  if (lang === "en") return { text, translated: true };

  if (rejectionReason && rejectionMap?.[rejectionReason]) {
    return { text: rejectionMap[rejectionReason][lang], translated: true };
  }

  const matched = STANDARD_TEXT_TRANSLATIONS[text.trim()];
  if (matched) {
    return { text: matched[lang], translated: true };
  }

  return { text, translated: false };
}

const CROP_LABELS: Record<string, LocalizedPair> = {
  Apple: { te: "యాపిల్", hi: "सेब" },
  Banana: { te: "అరటి", hi: "केला" },
  Bean: { te: "చిక్కుడు", hi: "सेम / बीन्स" },
  Blueberry: { te: "బ్లూబెర్రీ", hi: "ब्लूबेरी" },
  Cabbage: { te: "క్యాబేజీ", hi: "पत्तागोभी" },
  Cauliflower: { te: "కాలీఫ్లవర్", hi: "फूलगोभी" },
  "Cherry (including sour)": { te: "చెర్రీ", hi: "चेरी" },
  "Corn (maize)": { te: "మొక్కజొన్న", hi: "मक्का" },
  Cotton: { te: "పత్తి", hi: "कपास" },
  Cucumber: { te: "దోసకాయ", hi: "खीरा" },
  Garlic: { te: "వెల్లుల్లి", hi: "लहसुन" },
  Ginger: { te: "అల్లం", hi: "अदरक" },
  Grape: { te: "ద్రాక్ష", hi: "अंगूर" },
  Lettuce: { te: "లెట్యూస్", hi: "लेट्यूस" },
  Mango: { te: "మామిడి", hi: "आम" },
  Orange: { te: "నారింజ / బత్తాయి", hi: "संतरा" },
  Peach: { te: "పీచ్", hi: "आड़ू" },
  "Pepper, bell": { te: "బెల్ పెప్పర్ (క్యాప్సికం)", hi: "शिमला मिर्च" },
  Potato: { te: "బంగాళాదుంప", hi: "आलू" },
  Raspberry: { te: "రాస్ప్‌బెర్రీ", hi: "रास्पबेरी" },
  Rice: { te: "వరి", hi: "धान" },
  Soybean: { te: "సోయాబీన్", hi: "सोयाबीन" },
  Squash: { te: "సొర / గుమ్మడి", hi: "कद्दू / लौकी" },
  Strawberry: { te: "స్ట్రాబెర్రీ", hi: "स्ट्रॉबेरी" },
  Sugarcane: { te: "చెరకు", hi: "गन्ना" },
  Tomato: { te: "టమాటా", hi: "टमाटर" },
  Wheat: { te: "గోధుమ", hi: "गेहूँ" },
};

const CONDITION_LABELS: Record<string, LocalizedPair> = {
  "alternaria leaf spot": { te: "ఆల్టర్నేరియా ఆకు మచ్చ", hi: "अल्टरनेरिया पत्ती धब्बा" },
  "angular leaf spot": { te: "కోణాకార ఆకు మచ్చ", hi: "कोणीय पत्ती धब्बा" },
  anthracnose: { te: "ఆంత్రాక్నోస్ (మచ్చ తెగులు)", hi: "एन्थ्रेक्नोज़" },
  "apple scab": { te: "యాపిల్ స్కాబ్", hi: "सेब का स्कैब" },
  "bacterial blight": { te: "బాక్టీరియల్ బ్లైట్ (ఎండు తెగులు)", hi: "जीवाणु झुलसा" },
  "bacterial canker": { te: "బాక్టీరియల్ క్యాంకర్", hi: "जीवाणु कैंकर" },
  "bacterial spot": { te: "బాక్టీరియల్ మచ్చ తెగులు", hi: "जीवाणु धब्बा रोग" },
  "bacterial wilt": { te: "బాక్టీరియల్ వాడు తెగులు", hi: "जीवाणु उकठा / म्लानि" },
  "black leaf streak": { te: "బ్లాక్ లీఫ్ స్ట్రీక్ (సిగటోకా)", hi: "ब्लैक लीफ स्ट्रीक (सिगाटोका)" },
  "black rot": { te: "బ్లాక్ రాట్ (నల్ల కుళ్ళు)", hi: "ब्लैक रॉट (काला सड़न)" },
  "brown rot": { te: "బ్రౌన్ రాట్ (గోధుమ కుళ్ళు)", hi: "भूरा सड़न (ब्राउन रॉट)" },
  "brown spot": { te: "గోధుమ మచ్చ తెగులు", hi: "भूरा धब्बा रोग" },
  "bunchy top": { te: "బంచీ టాప్ వైరస్", hi: "बंची टॉप (गुच्छा शीर्ष)" },
  "cedar apple rust": { te: "సిడార్ యాపిల్ తుప్పు వ్యాధి", hi: "सीडर एप्पल रस्ट" },
  "cercospora leaf spot gray leaf spot": { te: "గ్రే లీఫ్ స్పాట్ (బూడిద మచ్చ)", hi: "ग्रे लीफ स्पॉट" },
  "common rust": { te: "సాధారణ తుప్పు వ్యాధి", hi: "सामान्य रस्ट" },
  "curl virus": { te: "ఆకు ముడుత వైరస్", hi: "पत्ती मरोड़ वायरस (कर्ल वायरस)" },
  "downy mildew": { te: "దూది బూజు (డౌనీ మిల్డ్యూ)", hi: "मृदुरोमिल आसिता (डाउनी मिल्ड्यू)" },
  "early blight": { te: "ప్రారంభ ఆకు మాడు (ఎర్లీ బ్లైట్)", hi: "अगेती झुलसा" },
  "esca (black measles)": { te: "ఎస్కా (బ్లాక్ మీజిల్స్)", hi: "एस्का (ब्लैक मीज़ल्स)" },
  "frog eye leaf spot": { te: "ఫ్రాగ్-ఐ ఆకు మచ్చ", hi: "फ्रॉग-आई पत्ती धब्बा" },
  "gall midge": { te: "గాల్ మిడ్జ్ (గడ్డల ఈగ)", hi: "गॉल मिज (पत्ती गांठ कीट)" },
  "halo blight": { te: "హాలో బ్లైట్", hi: "हेलो ब्लाइट" },
  "haunglongbing (citrus greening)": { te: "సిట్రస్ గ్రీనింగ్ (HLB)", hi: "सिट्रस ग्रीनिंग (HLB)" },
  "head scab": { te: "కంకి స్కాబ్ (హెడ్ బ్లైట్)", hi: "बाली स्कैब (हेड ब्लाइट)" },
  healthy: { te: "ఆరోగ్యకరం", hi: "स्वस्थ" },
  "herbicide growth damage": { te: "కలుపు మందు నష్టం", hi: "खरपतवारनाशी वृद्धि क्षति" },
  "late blight": { te: "ఆలస్య ఆకు మాడు (లేట్ బ్లైట్)", hi: "पछेती झुलसा" },
  "leaf blast": { te: "అగ్గి తెగులు (లీఫ్ బ్లాస్ట్)", hi: "पत्ती झोंका (लीफ ब्लास्ट)" },
  "leaf blight": { te: "ఆకు మాడు (లీఫ్ బ్లైట్)", hi: "पत्ती झुलसा" },
  "leaf blight (isariopsis leaf spot)": { te: "ఇసారియోప్సిస్ ఆకు మాడు", hi: "इसारियोप्सिस पत्ती झुलसा" },
  "leaf curl": { te: "ఆకు ముడుత (లీఫ్ కర్ల్)", hi: "पत्ती मरोड़ (लीफ कर्ल)" },
  "leaf hopper jassids": { te: "పచ్చదోమ (జాసిడ్స్)", hi: "पत्ती फुदका (जैसिड्स)" },
  "leaf mold": { te: "ఆకు బూజు (లీఫ్ మోల్డ్)", hi: "पत्ती फफूंद (लीफ मोल्ड)" },
  "leaf redding": { te: "ఆకులు ఎరుపెక్కడం", hi: "पत्ती लाल होना" },
  "leaf rust": { te: "ఆకు తుప్పు తెగులు", hi: "पत्ती रतुआ (लीफ रस्ट)" },
  "leaf scorch": { te: "లీఫ్ స్కార్చ్ (ఆకు మాడు)", hi: "पत्ती झुलसन" },
  "leaf spot": { te: "ఆకు మచ్చ తెగులు", hi: "पत्ती धब्बा" },
  "leafroll disease": { te: "ఆకు చుట్టుట వైరస్", hi: "लीफरॉल रोग" },
  "loose smut": { te: "లూజ్ స్మట్ (కాటుక తెగులు)", hi: "लूज़ स्मट (अनावृत कंडुआ)" },
  mosaic: { te: "మొజాయిక్ వైరస్", hi: "मोज़ेक रोग" },
  "mosaic virus": { te: "మొజాయిక్ వైరస్", hi: "मोज़ेक वायरस" },
  "northern leaf blight": { te: "నార్దర్న్ లీఫ్ బ్లైట్", hi: "उत्तरी पत्ती झुलसा" },
  "panama disease": { te: "పనామా వాడు తెగులు", hi: "पनामा उकठा रोग" },
  "powdery mildew": { te: "బూజు తెగులు", hi: "चूर्णिल आसिता" },
  "red rot": { te: "ఎర్ర కుళ్ళు తెగులు", hi: "लाल सड़न (रेड रॉट)" },
  rust: { te: "తుప్పు తెగులు", hi: "रतुआ रोग (रस्ट)" },
  "septoria blotch": { te: "సెప్టోరియా మచ్చ", hi: "सेप्टोरिया धब्बा (ब्लॉच)" },
  "septoria leaf spot": { te: "సెప్టోరియా ఆకు మచ్చ", hi: "सेप्टोरिया पत्ती धब्बा" },
  "sheath blight": { te: "పొద కుళ్ళు (షీత్ బ్లైట్)", hi: "शीथ ब्लाइट (आवरण झुलसा)" },
  smut: { te: "కాటుక తెగులు (స్మట్)", hi: "कंडुआ रोग (स्मट)" },
  "sooty mould": { te: "మసి బూజు", hi: "कालिख फफूंद (सूटी मोल्ड)" },
  "spider mites two-spotted spider mite": { te: "రెండు-చుక్కల ఎర్ర నల్లి", hi: "दो-धब्बेदार मकड़ी माइट" },
  "stripe rust": { te: "పసుపు చారల తుప్పు (స్ట్రైప్ రस्ट)", hi: "पीला धारीदार रस्ट" },
  "target spot": { te: "టార్గెట్ స్పాట్", hi: "टारगेट स्पॉट" },
  "tomato mosaic virus": { te: "టమాటా మొజాయిక్ వైరస్ (ToMV)", hi: "टमाटर मोज़ेक वायरस (ToMV)" },
  "tomato yellow leaf curl virus": { te: "టమాటా పసుపు ఆకు ముడుత వైరస్ (TYLCV)", hi: "टमाटर पीली पत्ती मोड़ वायरस (TYLCV)" },
  "yellow leaf": { te: "పసుపు ఆకు వ్యాధి", hi: "पीली पत्ती रोग" },
};

export function localizeCropName(crop: string, lang: Lang): string {
  if (!crop || lang === "en") return crop;
  if (crop === "Unknown" || crop === "Unknown crop") return dictionaries[lang].unknownCrop;
  const hit = CROP_LABELS[crop];
  return hit ? hit[lang] : crop;
}

export function localizeConditionName(condition: string, lang: Lang): string {
  if (!condition || lang === "en") return condition;
  const norm = condition.trim().toLowerCase().replace(/_/g, " ").replace(/\s+/g, " ");
  const hit = CONDITION_LABELS[norm];
  return hit ? hit[lang] : condition;
}

const SCRIPT_RE: Record<Exclude<Lang, "en">, RegExp> = {
  te: /[\u0C00-\u0C7F]/,
  hi: /[\u0900-\u097F]/,
};

export function localizeResultText(d: Diagnosis, t: Dict): { banner: string; crop: string; disease: string } {
  const banner = d.status === "poor_quality" ? t.poorQuality : d.status === "not_a_plant" ? t.notAPlant : t[d.tier];

  if (t.lang === "en") {
    return { banner, crop: d.crop, disease: d.disease };
  }

  const crop = localizeCropName(d.crop, t.lang);
  const disease =
    d.disease === "Poor image quality"
      ? t.poorQuality
      : d.disease === "Not a plant leaf"
        ? t.notAPlant
        : d.disease === "Not recognised"
          ? t.not_recognised
          : localizeConditionName(d.disease, t.lang);

  return { banner, crop, disease };
}

export function localizeAdvisoryText(
  d: Diagnosis,
  lang: Lang,
  triageItems: string[],
  treatmentItems: string[],
): {
  summary: string;
  triageItems: string[];
  safetyText: string;
  hasUntranslatedText: boolean;
} {
  const adv = d.advisory;
  const targetRe = lang === "en" ? null : SCRIPT_RE[lang];
  const hasNativeSummary = Boolean(targetRe && targetRe.test(adv.summary));
  const summaryRes = hasNativeSummary
    ? { text: adv.summary, translated: true }
    : translateStandardText(adv.summary, lang, REJECTION_REASON_MESSAGES, d.rejectionReason);

  const localizedTriage = triageItems.map((step) => {
    if (targetRe && targetRe.test(step)) return { text: step, translated: true };
    const tipMap = d.status === "poor_quality" ? REJECTION_REASON_RETAKE_TIPS : undefined;
    return translateStandardText(step, lang, tipMap, d.rejectionReason);
  });

  const rawSafetyText = adv.safetyNote || d.caution;
  const safetyRes =
    targetRe && targetRe.test(rawSafetyText)
      ? { text: rawSafetyText, translated: true }
      : translateStandardText(rawSafetyText, lang);

  const dynamicLists = [
    ...adv.symptomsToVerify,
    ...adv.culturalControls,
    ...adv.organicBiological,
    ...adv.prevention,
  ];
  const hasLocalizedCardContent =
    Boolean(targetRe) && dynamicLists.some((line) => targetRe!.test(line));
  const hasUntranslatedDynamicItems =
    (dynamicLists.length > 0 || adv.chemicalActiveIngredients.length > 0 || treatmentItems.length > 0) &&
    !hasLocalizedCardContent;

  const hasUntranslatedText =
    lang !== "en" &&
    (!summaryRes.translated ||
      localizedTriage.some((item) => !item.translated) ||
      !safetyRes.translated ||
      hasUntranslatedDynamicItems);

  return {
    summary: summaryRes.text,
    triageItems: localizedTriage.map((item) => item.text),
    safetyText: safetyRes.text,
    hasUntranslatedText,
  };
}
