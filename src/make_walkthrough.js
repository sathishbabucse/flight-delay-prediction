// Builds the Word walkthrough from model/results.json and the chart PNGs.
// Usage: node make_walkthrough.js <results.json> <charts_dir> <out.docx>
const fs = require("fs");
const path = require("path");
const d = require("docx");
const { Document, Packer, Paragraph, TextRun, HeadingLevel, ImageRun, Table, TableRow, TableCell, WidthType,
  ShadingType, AlignmentType, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber, TableOfContents } = d;

const [RES, CH, OUT] = process.argv.slice(2);
const R = JSON.parse(fs.readFileSync(RES, "utf8"));
const W_ = R.has_weather;
const pct = (v, dp = 0) => `${(v * 100).toFixed(dp)}%`;
const n0 = (v) => Math.round(v).toLocaleString("en-US");
const FONT = "Arial";
const W = 9026; // A4 text width in DXA with 1" margins

const P = (text, opts = {}) => new Paragraph({ spacing: { after: 120 }, ...opts,
  children: (Array.isArray(text) ? text : [text]).map(t => typeof t === "string" ? new TextRun(t) : t) });
const B = (t) => new TextRun({ text: t, bold: true });
const I = (t) => new TextRun({ text: t, italics: true });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60 },
  children: (Array.isArray(t) ? t : [t]).map(x => typeof x === "string" ? new TextRun(x) : x) });
const box = (title, lines) => new Table({ width: { size: W, type: WidthType.DXA }, columnWidths: [W],
  rows: [new TableRow({ children: [new TableCell({ width: { size: W, type: WidthType.DXA },
    shading: { type: ShadingType.CLEAR, color: "auto", fill: "EAF1FB" },
    margins: { top: 120, bottom: 120, left: 180, right: 180 },
    borders: { top: { style: BorderStyle.SINGLE, size: 4, color: "B7CBEA" }, bottom: { style: BorderStyle.SINGLE, size: 4, color: "B7CBEA" },
      left: { style: BorderStyle.SINGLE, size: 4, color: "B7CBEA" }, right: { style: BorderStyle.SINGLE, size: 4, color: "B7CBEA" } },
    children: [new Paragraph({ spacing: { after: 80 }, children: [new TextRun({ text: title, bold: true })] }),
      ...lines.map(l => new Paragraph({ spacing: { after: 60 }, children: (Array.isArray(l) ? l : [l]).map(x => typeof x === "string" ? new TextRun(x) : x) }))] })] })] });
function table(head, rows, widths) {
  const cell = (t, i, hdr) => new TableCell({ width: { size: widths[i], type: WidthType.DXA },
    shading: hdr ? { type: ShadingType.CLEAR, color: "auto", fill: "DDE7F3" } : undefined,
    margins: { top: 60, bottom: 60, left: 100, right: 100 },
    children: [new Paragraph({ alignment: i > 0 && !hdr && /^[-+\d.,%x ]+$/.test(String(t)) ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: [new TextRun({ text: String(t), bold: hdr, size: 19 })] })] });
  return new Table({ width: { size: widths.reduce((a, b) => a + b), type: WidthType.DXA }, columnWidths: widths,
    rows: [new TableRow({ tableHeader: true, children: head.map((h, i) => cell(h, i, true)) }),
      ...rows.map(r => new TableRow({ children: r.map((c, i) => cell(c, i, false)) }))] });
}
function img(file, widthPx = 600, caption) {
  const f = path.join(CH, file);
  if (!fs.existsSync(f)) return [];
  const buf = fs.readFileSync(f);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
  const out = [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 },
    children: [new ImageRun({ type: "png", data: buf, transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
      altText: { title: caption || file, description: caption || file, name: file } })] })];
  if (caption) out.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: caption, italics: true, size: 18, color: "555555" })] }));
  return out;
}

const m = Object.fromEntries(R.metrics.map(x => [x.model, x]));
const base = m["Always 'on time' (baseline)"], gate = m["Logistic regression, gate model"],
  book = m["Logistic regression, booking model"], tuned = m["Logistic regression, gate model (tuned threshold)"];
const comp = R.comparison;
const gb = comp.find(c => c.model === "Gradient boosting"), dt = comp.find(c => c.model.startsWith("Decision"));
const odds = R.odds;
const o = (start) => (odds.find(x => x.feature.startsWith(start)) || {}).odds_ratio;
const cm = R.confusion;
const airlines = odds.filter(x => x.feature.startsWith("airline_code")).sort((a, b) => a.odds_ratio - b.odds_ratio);
const tods = odds.filter(x => x.feature.startsWith("time_of_day"));
const turns = odds.filter(x => x.feature.startsWith("turnaround_band"));
const wx = odds.filter(x => /temp|wind|visib|rain|freezing/.test(x.feature));

const children = [
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("Predicting late US flights with logistic regression")] }),
  P([I(`A step-by-step walkthrough of the project: data, features, exploration, model, evaluation and app. Data: ${n0(R.n_flights)} flights from the 10 busiest US airports, January 2024${W_ ? ", with hourly weather" : ""}.`)]),
  box("The result in one paragraph", [
    `We predict whether a flight will arrive 15 or more minutes late. A logistic regression using information available about an hour before departure reaches a ROC-AUC of ${gate.roc_auc.toFixed(2)} on flights it never saw (0.5 = coin flip, 1.0 = perfect). With the tuned cut-off it is right ${pct(tuned.accuracy)} of the time, catches ${pct(tuned.recall)} of late flights, and ${pct(tuned.precision)} of the flights it flags really are late.`,
    `The biggest driver by far is how late the incoming plane is: each extra 10 minutes multiplies the odds of a late arrival by about ${o("per 10 min the incoming").toFixed(2)}. Evening departures, tight turnarounds${W_ ? `, strong wind (odds x${o("per 10 knots").toFixed(2)} per 10 knots), rain or snow, freezing temperatures` : ", a bad recent week at the airport"} and some airlines also raise the risk.`,
    `A more complex model (gradient boosting) scores ${gb.roc_auc.toFixed(2)}, so logistic regression gives up some accuracy in exchange for being simple to explain.`]),
  new TableOfContents("Contents", { hyperlink: true, headingStyleRange: "1-2" }),
  new Paragraph({ children: [new PageBreak()] }),

  H1("1. The question and the data"),
  P("Question: given what we know shortly before a flight departs, will it arrive on time or late?"),
  P([B("Target (what we predict): "), "is_late = 1 if the flight arrived 15 or more minutes after its scheduled time, otherwise 0. Fifteen minutes is the official US definition of a late flight."]),
  P([B("Source: "), "US Bureau of Transportation Statistics (BTS), “Reporting Carrier On-Time Performance”. Every large US airline must report every domestic flight to the government, so this is the official record, not a survey. Download page: transtats.bts.gov."]),
  P([B("What we kept: "), `January 2024 (the month uploaded so far), flights leaving the 10 busiest airports (ATL, DFW, DEN, ORD, CLT, PHX, LAX, LAS, MCO, LGA). Cancelled and diverted flights were set aside because they never arrive normally, so they have no arrival delay. That leaves ${n0(R.n_flights)} flights, of which ${pct(R.late_rate)} were late.`]),
  H2("Leakage: the trap to avoid"),
  P("Some columns in the BTS file are only known after the flight, for example the departure delay or the minutes of delay blamed on weather. They explain delays very well, but using them to predict lateness would be cheating, because they already contain the answer. This is called leakage. We kept those columns in a separate sheet of the Excel file, clearly marked “DO NOT USE”, so they can be studied but never fed to the model."),

  H1("2. Step 1: calculated features"),
  P("A feature is an input column for the model. We built new ones, each known before departure:"),
  bullet([B("Busyness: "), "flights scheduled to leave the airport in the same hour and on the same day, and flights scheduled to land at the destination in the same hour."]),
  bullet([B("Incoming plane: "), "we followed each plane by its tail number to its previous flight that day, then recorded how late it arrived and how much time the schedule leaves to turn it around."]),
  bullet([B("Past performance: "), "how often the airport and the airline ran late over the previous 7 days. Today is never included, so the model can't peek at the answer."]),
  bullet([B("Calendar and clock: "), "holiday, days to the nearest holiday, red-eye, morning rush, evening rush, and part of the day."]),
  box("Learning point: when is a feature “known”?", [
    "The incoming plane's delay is only known once that plane lands, shortly before our flight leaves. So our main model answers the question at the gate, about an hour before departure. For a prediction at booking time we also trained a “booking model” without that column. Always state which moment your model is for."]),

  H1("3. Step 2: weather"),
  ...(W_ ? [
    P("We joined hourly weather reports from the official weather station at each departure airport (NOAA airport stations, METAR reports, downloaded from the Iowa Environmental Mesonet archive). For each flight we took the last report at or before the scheduled departure time, within 90 minutes, after converting local times to UTC. The columns added were temperature (°F), wind speed (knots), visibility (miles) and rain or melted snow in the past hour (inches), plus an is_freezing flag (32°F or below)."),
    P("Only 0.6% of flights had no report within 90 minutes; these were filled with typical values in Step 4."),
    ...img("12b_weather.png", 600, "Late share by temperature, wind, visibility and rain or snow at the departure airport."),
    P("All four measures matter: with wind over 20 knots about 49% of flights were late (22% in calm air); under 3 miles of visibility, over 40%; any rain or snow in the past hour, 39% to 49% (22% when dry); and at or below freezing, 34% (23% otherwise). Adding weather raised the model's ROC-AUC from 0.78 to 0.79 and its precision at the chosen cut-off."),
  ] : [
    P("Weather is not included in this version because the weather file has not been added yet. The code is ready: when the file is added, re-running the scripts joins temperature, wind, visibility and rain at the departure airport to every flight."),
  ]),

  H1("4. Step 3: exploring the data"),
  P("Before modelling we looked at how the late share changes with each factor. The full notebook (01_explore_data) has 13 charts with notes; the key ones are below."),
  ...img("07_late_by_hour.png", 560, "Delays build up through the day: 12% late at 6 am, about 30% in the evening."),
  ...img("09_late_by_inbound_delay.png", 560, "The strongest pattern: a late incoming plane usually means a late flight."),
  ...img("06_late_by_day.png", 560, "Some January days were far worse than others, around the winter storms of 9 and 12 to 16 January."),
  P("Other findings: airline and departure airport both matter (18% to 30% late); a bad previous week at the airport predicts more delays; tight turnarounds are riskier; distance and weekend have almost no effect. Missing values each had a clear reason (for example, no earlier flight that day) and extreme delays of many hours were real events, not errors."),

  H1("5. Step 4: preparing the data for the model"),
  bullet([B("Choosing columns. "), "We dropped IDs, the answer itself (arrival delay), and columns that repeat another column, such as scheduled duration (same as distance) or is_weekend (same as Saturday/Sunday). Keeping exact copies makes the coefficients meaningless (multicollinearity)."]),
  bullet([B("Destination in 11 groups. "), "Flights go to 272 different airports, many with only a few flights. We keep the 10 busiest destinations (" + (JSON.parse(fs.readFileSync(path.join(path.dirname(RES), "model_for_app.json"), "utf8")).top_destinations || []).join(", ") + ") and group every other airport as \u201COther\u201D. Fewer, better-filled categories give steadier odds ratios. It made little difference to accuracy (the model already knew distance and destination busyness), but it lets the app ask where the flight is going."]),
  bullet([B("Bands for up-and-down effects. "), "Logistic regression draws a straight-line effect for each number. Departure hour and turnaround time go up and then down, so we used categories instead: part of the day, and turnaround bands (including “first flight” for planes with no earlier trip)."]),
  bullet([B("Train/test split. "), `80% of flights (${n0(R.n_train)}) to learn from, 20% (${n0(R.n_test)}) kept aside for testing, with the same 25% late share in both.`]),
  bullet([B("Filling blanks and capping extremes. "), "Blank 7-day rates on 1 January were filled with the training average; an incoming-plane delay was capped at 300 minutes so a 30-hour delay counts the same as “very late”. Fill values come from the training set only, so no information leaks from the test set."]),
  bullet([B("One-hot encoding. "), "Text columns such as airline become 0/1 columns. One category per group is left out as the reference, and every other category is compared with it. Our references are the most common ones: " + Object.entries(R.reference).map(([k, v]) => `${k} = ${v}`).join(", ") + "."]),
  bullet([B("Scaling. "), "Numbers are put on the same scale (mean 0, standard deviation 1) so that large numbers such as distance don't drown out small ones such as rates."]),

  H1("6. Step 5: the logistic regression"),
  P("Logistic regression adds the inputs up, each multiplied by a learned weight (its coefficient), then squeezes the total into a probability between 0 and 1 with the S-shaped sigmoid curve:"),
  P([I("probability of late = 1 / (1 + e^−(b0 + b1·x1 + b2·x2 + …))")], { alignment: AlignmentType.CENTER }),
  P("Because only 25% of flights are late, we used class_weight = “balanced”. That tells the model a missed late flight matters as much as a false alarm. Without it, the model leans towards always saying “on time”."),
  H2("Reading the model: odds ratios"),
  P("Odds = chance of late ÷ chance of on time (25% late means odds of 25:75, about 0.33). An odds ratio (OR) is e raised to the coefficient. OR = 1 means no effect, OR = 1.5 means 50% higher odds of being late, and OR = 0.7 means 30% lower."),
  ...img("21_odds_ratios.png", 600, "Odds ratios for the number columns, part of day and turnaround (log scale)."),
  table(["Factor", "Odds ratio", "In words"], [
    ["Incoming plane: each extra 10 min late", o("per 10 min the incoming").toFixed(2), `${((o("per 10 min the incoming") - 1) * 100).toFixed(0)}% higher odds per 10 minutes`],
    ["Airport's 7-day late rate +10 points", o("per +10 points in airport").toFixed(2), "a bad recent week carries over"],
    ["Airline's 7-day late rate +10 points", o("per +10 points in airline").toFixed(2), "same idea for the airline"],
    ...tods.map(t => [t.feature.replace("time_of_day: ", "Time of day: "), t.odds_ratio.toFixed(2), t.odds_ratio > 1 ? "riskier than the reference" : "safer than the reference"]),
    ...turns.map(t => [t.feature.replace("turnaround_band: ", "Turnaround: "), t.odds_ratio.toFixed(2), t.odds_ratio > 1 ? "riskier than the reference" : "safer than the reference"]),
    ...wx.map(t => [t.feature, t.odds_ratio.toFixed(2), t.odds_ratio > 1 ? "raises the odds" : "lowers the odds"]),
    [airlines[0].feature.replace("airline_code: ", "Best airline: "), airlines[0].odds_ratio.toFixed(2), "compared with the reference airline"],
    [airlines[airlines.length - 1].feature.replace("airline_code: ", "Worst airline: "), airlines[airlines.length - 1].odds_ratio.toFixed(2), "compared with the reference airline"],
  ], [4300, 1300, 3426]),
  P(""),
  box("How to say it in a presentation", [
    `“Holding everything else the same, each extra 10 minutes the incoming plane is late raises the odds of our flight arriving late by about ${((o("per 10 min the incoming") - 1) * 100).toFixed(0)}%.”`,
    "Odds ratios describe association, not proof of cause. The odd “plane due after departure” band (the plane's previous flight was scheduled to land after this one leaves, usually an aircraft swap during a disruption) has a huge odds ratio because almost all of those flights were late."]),

  H1("7. Step 6: how good is it?"),
  P("We test on the 20% of flights the model never saw. The measures:"),
  bullet([B("Accuracy: "), "the share of all predictions that were right."]),
  bullet([B("Precision: "), "of the flights we flagged as late, how many really were late? (Can you trust an alarm?)"]),
  bullet([B("Recall: "), "of the flights that really were late, how many did we catch?"]),
  bullet([B("F1: "), "one number balancing precision and recall."]),
  bullet([B("ROC-AUC: "), "how well the model ranks flights from risky to safe, ignoring the cut-off. 0.5 = coin flip, 1.0 = perfect."]),
  table(["Model", "Cut-off", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    [base, gate, tuned, book].map(r => [r.model.replace("Logistic regression, ", "LogReg ").replace(" (tuned threshold)", ", tuned"), r.threshold.toFixed(2), pct(r.accuracy, 1), pct(r.precision, 1), pct(r.recall, 1), pct(r.f1, 1), r.roc_auc.toFixed(3)]),
    [3026, 900, 1050, 1050, 1000, 900, 1100]),
  P(""),
  P(`Notice the baseline: always saying “on time” is ${pct(base.accuracy)} accurate but catches no late flights at all. That is why accuracy alone is misleading for an imbalanced target. The booking model (no incoming-plane information) is clearly weaker (AUC ${book.roc_auc.toFixed(2)}), which shows how much of the predictive power comes from what happens on the day.`),
  H2("Choosing the cut-off"),
  P(`The model outputs a probability, and we call a flight late above a cut-off. A lower cut-off catches more late flights but raises more false alarms. We picked the cut-off with the best F1 on a validation slice of the training data (never the test set): ${R.best_threshold.toFixed(2)}.`),
  ...img("22_confusion_matrix.png", 380, `Confusion matrix on the test set: ${n0(cm.tp)} late flights caught, ${n0(cm.fn)} missed, ${n0(cm.fp)} false alarms.`),
  ...img("23_roc_curve.png", 400, "ROC curve: the gate model sits well above the coin-flip line; the booking model less so."),
  box("Learning point: probabilities with balanced class weights", [
    "Balanced class weights push the probabilities up, because the model trains as if late flights were as common as on-time ones. Treat the output as a risk score for ranking. The calibration table in the notebook shows the real late share for each score band, and the app uses it."]),

  H1("8. Step 7: comparison with other models"),
  table(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
    comp.map(r => [r.model, pct(r.accuracy, 1), pct(r.precision, 1), pct(r.recall, 1), pct(r.f1, 1), r.roc_auc.toFixed(3)]),
    [3226, 1150, 1150, 1150, 1100, 1250]),
  ...img("24_model_comparison.png", 520, "ROC-AUC of the three models on the same test set."),
  P(`Gradient boosting (hundreds of small decision trees) is the most accurate (AUC ${gb.roc_auc.toFixed(2)} vs ${gate.roc_auc.toFixed(2)}), because it can find combinations a straight-line model can't, for example “evening + bad week + tight turnaround” being worse than the three effects added up. The decision tree sits in between (${dt.roc_auc.toFixed(2)}).`),
  P("Why logistic regression is still a fair choice: every coefficient has a plain meaning (the odds ratios above), it is quick to train, it rarely overfits, and its formula is simple enough to run in a web page. A good report presents it as the explainable model and mentions boosting as the accuracy ceiling."),

  H1("9. Limitations and next steps"),
  bullet("One month only (January), which is winter with several storms. Patterns such as day of week and airport differences may change across the year. Adding the other 11 months is the most valuable next step."),
  bullet(W_ ? "Weather is measured at the departure airport only, not at the destination or along the route." : "No weather yet. The storm days in mid-January are visible in the data but the model can only see them indirectly (through recent late rates)."),
  bullet("The incoming-plane features use the aircraft that actually flew. Airlines sometimes swap planes during disruptions, which is only known on the day."),
  bullet("Straight-line effects: logistic regression can't capture combinations unless we add them by hand (interaction terms)."),
  bullet("The random 80/20 split mixes days. A stricter test trains on earlier weeks and tests on later ones, as you would in real use."),

  H1("10. The app"),
  P("The app (Streamlit version in the GitHub repository, plus a stand-alone web page) runs the trained model. You set the airline, departure and destination airports, a date between December 2026 and January 2027, departure time, how late the incoming plane is, the turnaround and the recent late rates, and a boarding-pass style card shows the risk score, a risk level and the factors that moved the score most. It uses exactly the same formula as the notebook; the notebook checks that both give the same probability."),
  P("The model learned from January 2024. December and January are winter months like the training data, so the patterns should carry over reasonably, but airline schedules, staffing and performance may have changed since 2024. Holidays in this window are Christmas (25 Dec 2026), New Year (1 Jan 2027) and Martin Luther King Jr. Day (18 Jan 2027)."),

  H1("11. Files and how to re-run"),
  table(["File", "What it is"], [
    ["output/US_Flights_2024_OnTime_Top10_Airports.xlsx", "The dataset in Excel: Read Me, Summary, Data Dictionary, Flights, Leakage, Cancelled & Diverted"],
    ["output/flights_2024_top10_full.csv", "The full dataset as CSV (used by the notebooks)"],
    ["notebooks/01_explore_data.ipynb", "Step 3: exploration with 13 charts and notes"],
    ["notebooks/02_model.ipynb", "Steps 4 to 7: preparation, model, evaluation, comparison"],
    ["charts/*.png", "All charts, ready for slides"],
    ["model/model_for_app.json, results.json", "The trained model's numbers and the results used in this document"],
    ["app/flight_delay_app.html", "The prediction app (open in any browser)"],
    ["code/*.py, code/*.js", "Scripts that rebuild everything: build_dataset, make_excel, make_eda_notebook, make_model_notebook, make_app, make_walkthrough"],
  ], [3900, 5126]),
  P(""),
  P("To add more months or the weather file: put the files in the raw folder and run build_dataset.py, make_excel.py, make_eda_notebook.py, make_model_notebook.py, make_app.py and make_walkthrough.js in that order. The README in the code folder has the exact commands."),

  H1("12. Glossary"),
  table(["Term", "Meaning"], [
    ["Feature", "An input column the model uses to predict."],
    ["Target", "The column we predict (is_late)."],
    ["Leakage", "Using information that would not be known at prediction time, which makes a model look better than it really is."],
    ["Imbalanced target", "One outcome is much more common than the other (75% on time vs 25% late)."],
    ["One-hot encoding", "Turning a text category into 0/1 columns."],
    ["Scaling", "Putting numbers on a common scale (mean 0, standard deviation 1)."],
    ["Odds / odds ratio", "Odds = chance of late ÷ chance of on time. An odds ratio shows how much a factor multiplies the odds."],
    ["Threshold (cut-off)", "The score above which we call a flight late."],
    ["Precision / recall", "Trustworthiness of alarms / share of late flights caught."],
    ["ROC-AUC", "Ranking quality from 0.5 (coin flip) to 1 (perfect)."],
    ["Multicollinearity", "Two inputs carrying the same information, which makes coefficients unstable."],
    ["Overfitting", "A model memorising the training data instead of learning patterns that hold for new data."],
  ], [2600, 6426]),
];

const doc = new Document({
  creator: "Flight delay project", title: "Predicting late US flights with logistic regression",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: "123A7A" }, paragraph: { spacing: { before: 0, after: 160 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 32, bold: true, color: "123A7A" }, paragraph: { spacing: { before: 360, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 26, bold: true, color: "1F5FD6" }, paragraph: { spacing: { before: 240, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  features: { updateFields: true },
  sections: [{ properties: { page: { margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: ["Page ", PageNumber.CURRENT], size: 18, color: "777777" })] })] }) },
    children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log("saved", OUT); });
