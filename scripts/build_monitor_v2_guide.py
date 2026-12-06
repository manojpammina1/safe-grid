"""Build the advisor handover and beginner's guide from the verified V2 state."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safegrid.monitor.config import STATE

OUT = ROOT / "reports/monitor_v2_20261205"
OUT.mkdir(parents=True, exist_ok=True)

CHAPTERS = [
    (
        "The whole idea, in everyday words",
        [
            (
                "Imagine a school cafeteria",
                "The cook must estimate tomorrow's lunch demand tonight. Too few lunches leaves children hungry; too many wastes food. Electricity operators face a harder version: they must arrange generators before tomorrow's demand arrives.",
            ),
            (
                "Your cybersecurity problem",
                "The estimate depends on incoming data. What if a weather update is missing, changed, late or misleading? A normal network outage and deliberate withholding can look identical. Even an authenticated source can send a wrong value.",
            ),
            (
                "What SAFE-GRID V2 does",
                "It saves the exact incoming bytes, records when they arrived, verifies a timestamp proof, freezes several forecasts, and later compares them against explicitly versioned demand observations. It also lets you test copied inputs without touching the clean record.",
            ),
            (
                "The computer-science translation",
                "Think of it as an event-sourced data pipeline with an audit log, a deadline, immutable model outputs and controlled fault injection. The grid supplies the application; trustworthy input handling supplies the cybersecurity question.",
            ),
            (
                "The important distinction",
                "The dashboard is a research instrument. Building it does not prove a new defense works. Your previous coupled gate did not beat the strongest simple baselines. The honest next question is whether a better evidence-aware defense can beat those baselines on new data.",
            ),
            (
                "Say this first",
                "I built a shadow-mode platform to study how trustworthy forecast inputs are before an operational deadline. It does not control the grid or claim to detect real attacks.",
            ),
        ],
    ),
    (
        "Electricity concepts translated into CS",
        [
            (
                "Balancing authority (BA)",
                "A team responsible for balancing electricity supply and demand within an operating area. Similar to a regional traffic controller or load balancer. A BA is not automatically a state, a power plant, or an individual electricity company.",
            ),
            (
                "Load or demand",
                "The electricity being used by homes, factories, offices and other customers at a moment. In CS terms, it is incoming workload. This project studies aggregate hourly demand, not private household smart-meter records.",
            ),
            (
                "MW versus MWh",
                "MW measures a rate: how fast electricity is used or produced. MWh measures a quantity over time. A constant 100 MW for one hour equals 100 MWh. Compare network speed in megabytes/second with total megabytes transferred.",
            ),
            (
                "Generation, imports and interchange",
                "Generation is electricity made locally; imports arrive from connected areas. Interchange is power exchanged between areas. Roughly, supply plus net imports must meet demand and losses. V2 does not solve a full physical network model.",
            ),
            (
                "Unit commitment versus dispatch",
                "Unit commitment decides which generators should be started in advance, like booting slow servers. Dispatch decides how much each running generator produces, like allocating work to available servers.",
            ),
            (
                "Ramp rate, reserves and shortage",
                "A generator cannot change output instantly: that is a ramp limit. Reserve is spare available capability, not necessarily a battery. A simulated shortage in a benchmark is not evidence of an actual blackout.",
            ),
        ],
    ),
    (
        "What data we use, and what it cannot tell us",
        [
            (
                "EIA-930: regional electricity demand",
                "EIA publishes hourly operating data reported by U.S. balancing authorities. V2 fetches raw demand for the 20 study BAs. The period identifies the END of an hour, so we subtract one hour for a start-of-hour timestamp. Values can be provisional, missing, implausible or revised later.",
            ),
            (
                "HRRR: NOAA's weather forecast",
                "HRRR is a U.S. numerical weather model. An issue time tells you when a model run starts; a forecast lead says how many hours ahead it predicts. The extended runs used here reach 48 hours. V2 verifies the actual GRIB parameter, units, grid, issue and valid times.",
            ),
            (
                "ECMWF IFS: another producer",
                "IFS is a separate weather-model reference. V2 uses its open 0.25-degree forecast and explicitly interpolates between bracketing three-hour points. Two producers can share observations and make similar mistakes. Their disagreement is evidence to investigate, not proof of an attack.",
            ),
            (
                "METAR: measured airport weather",
                "A METAR reports weather already measured at an airport. It is useful for observing recent conditions and later checking a forecast. Tomorrow's actual METAR cannot be used in tonight's forecast. V2 keeps METAR outside tomorrow's model inputs.",
            ),
            (
                "One weather location per BA",
                "This remains a limitation. A large operating area may contain several climates and cities. A future improvement is multiple stations or population/load-weighted gridded weather. The V2 dashboard does not pretend one station represents the whole area.",
            ),
            (
                "What is absent",
                "No verified attack labels, private SCADA traces, live utility control, operator dispatch records or guaranteed final demand truth. Do not describe this as a deployed grid-protection system.",
            ),
        ],
    ),
    (
        "The deadline: the easiest way to understand leakage",
        [
            (
                "A school-exam analogy",
                "You must hand in the answer at 23:55 tonight. A correct answer obtained tomorrow is not a legitimate tonight prediction. If we allow it into the model, the score looks good for the wrong reason. That is look-ahead leakage.",
            ),
            (
                "Five different times",
                "Event/valid time: when the value describes the world. Issue time: which weather run produced it. Receipt time: when our collector got the bytes. Timestamp time: when the TSA signed the hash. Cutoff time: the last permissible time for the decision. EIA publication time is UNKNOWN when the response does not supply it.",
            ),
            (
                "CS mapping",
                "Valid time resembles event time; receipt time resembles processing time. A later revision is a new database vintage. Asking what was known at a deadline is an as-of query, not just a filter on the date being predicted.",
            ),
            (
                "Exact demand lags",
                "A lag of 168 hours means the same UTC instant seven days earlier. V2 does not pick a nearby timestamp if the exact one is missing. Short 24/48-hour lags may use an explicitly recorded exact weekly fallback. If safe weekly history is absent, the forecast is skipped.",
            ),
            (
                "Different time zones and daylight saving",
                "23:55 in New York is a different UTC instant from 23:55 in California. On a daylight-saving transition, a local day can have 23 or 25 hours. V2 constructs the day in UTC so a repeated local clock hour remains two distinct observations.",
            ),
            (
                "What happens if the computer is late?",
                "The dispatcher starts before the cutoff and records completion after computation and timestamping. A run finishing late is Late, never backdated. Preview means a development demonstration; it never becomes an official forecast just because it has a timestamp.",
            ),
        ],
    ),
    (
        "What the security evidence actually proves",
        [
            (
                "SHA-256: a fingerprint, not a truth detector",
                "Changing one captured byte changes its hash with overwhelming probability. But a perfectly hashed false temperature is still false. Hashing is not encryption, a source signature, or a physical measurement certificate.",
            ),
            (
                "RFC 3161: a signed time receipt",
                "The timestamp authority signs the data fingerprint. V2 checks DER structure, request digest, random nonce, CMS signature, certificate chain and timestamp purpose using a pinned trust bundle and OpenSSL. Malformed or rejected tokens fail; unavailable verification is Unknown.",
            ),
            (
                "Why the nonce matters",
                "A nonce is a fresh random challenge. It helps ensure the received proof answers this request rather than being a replay from a different request. V2 also checks the exact digest, so a genuine proof for a different file cannot pass.",
            ),
            (
                "The current timing limit",
                "The observed FreeTSA responses contain no signed clock-accuracy bound. Their signatures can verify while an independent precise deadline guarantee remains Unknown. V2 says so explicitly. Sealed means integrity-sealed under a trusted collector-clock assumption, not an unconditional proof of midnight receipt.",
            ),
            (
                "Trust boundaries",
                "The collector must honestly record capture times and parsing. V2 does not attest its hardware or check certificate revocation online. SQLite append-only guards prevent accidental edits, but a machine owner can bypass a local database. External proofs and an independent replay audit help detect changed evidence.",
            ),
            (
                "The signed-compromise experiment",
                "A source with valid credentials can still supply a biased number. This is a simulated threat model. NOAA's public weather fields are not claimed to carry per-temperature digital signatures, and a model disagreement is never labeled a real attack.",
            ),
        ],
    ),
    (
        "The six policies, with a simple example",
        [
            (
                "What a model means here",
                "LightGBM is a set of learned decision trees. It learns patterns such as a hot weekday afternoon often needing more electricity. V2 has two local models per BA: one with forecast weather, one without it. The release is separate from the old paper models.",
            ),
            (
                "Fresh and Cached",
                "Fresh uses the newest COMPLETE captured HRRR run covering the full target day. Cached uses the previous complete run. Newer is not guaranteed more accurate. A missing evening forecast hour stays missing; V2 never quietly copies the final weather value to fill the rest of the day.",
            ),
            (
                "No-weather and Hedge",
                "No-weather uses calendar information and safe historical demand. Hedge averages Cached and No-weather. If Cached predicts 100 and No-weather predicts 110, Hedge predicts 105. This is a transparent baseline, not a new security method.",
            ),
            (
                "Robust envelope",
                "This baseline chooses the highest available candidate forecast each hour. If candidates are 100, 105 and 110, it chooses 110. It may reduce underprediction while paying more for overprediction. Calling it robust does not establish a formal worst-case guarantee.",
            ),
            (
                "ExtraTrees selector",
                "This is a generic tree-based baseline that chooses an action using candidate forecast summaries and calendar features. It is trained on 2024 development data. It does not receive tomorrow's actual demand. Missing candidates disable the selector rather than inventing a value.",
            ),
            (
                "Training and fairness",
                "Two models per BA means 40 local models. They use 2022/23 training and 2024 validation, a maximum 300 boosting rounds and validation early stopping. The selector's October check is development-only because the base models also used 2024 validation. No independent performance claim follows from it.",
            ),
        ],
    ),
    (
        "Reading scores without overstating the findings",
        [
            (
                "MAE",
                "Mean absolute error is the typical size of a forecast miss in MW, ignoring direction. A 100 MW miss is not equally important for a tiny and a huge BA, so normalized measures can help when comparing regions.",
            ),
            (
                "The 5:1 asymmetric forecast-loss proxy",
                "Suppose actual demand is 100 MW. Predicting 90 is a 10 MW shortage, multiplied by 5: loss 50. Predicting 110 is a 10 MW excess, multiplied by 1: loss 10. Over hourly intervals we sum weighted MW-h. These units are not dollars.",
            ),
            (
                "Why the 83.3rd percentile appears",
                "For a 5:1 under/over penalty, the optimal quantile is 5 divided by 6, or about 83.3 percent, if the predictive distribution is calibrated. It aims above the median because shortages are penalized more. This is not a guarantee that the grid is safe or that reserve is adequate.",
            ),
            (
                "Versioned actual demand",
                "Tomorrow's demand can arrive later and be revised. V2 records exactly which label vintage was used and freezes comparisons at +24h, +72h and +7d after the day ends. Those labels remain provisional. Partial-day comparisons show coverage and do not receive a full-day ranking.",
            ),
            (
                "What is demonstrated now",
                "Complete development preview forecasts exist for all 20 BAs and six policies. The live audit verified captured objects and real TSA signatures. This demonstrates working engineering, not new forecasting accuracy: future labels have not yet arrived.",
            ),
            (
                "What the old experiments taught us",
                "A stale run was often less harmful than first assumed after cost calibration. Bias direction mattered. The proposed coupled gate did not establish an advantage over strong simple selectors. Therefore we retain these baselines and avoid promising a successful novel defense before the evidence exists.",
            ),
        ],
    ),
    (
        "Your ten-minute advisor demonstration",
        [
            (
                "Minute 0-1: the problem",
                "Say: A forecast can be wrong because the model is weak or because its input pipeline delivered the wrong evidence. I want to study the second problem without confusing a software fault, a benign outage and an attack.",
            ),
            (
                "Minute 1-3: Start and Evidence",
                "Select DUK and a captured target day. Explain that a BA is an operating region. Point to the deadline and complete hour count. Show an actual receipt and the Passed/Failed/Unknown distinction. Explain why the separate independent timing precision can still be Unknown.",
            ),
            (
                "Minute 3-4: Data health",
                "Show raw values and any observed provider revisions. Say: A provider value change is different from changing our local quality rule. A strange spike is a data-quality event; we do not have evidence to call it an attack.",
            ),
            (
                "Minute 4-6: Forecasts",
                "Select one frozen Preview run. Explain Fresh, Cached and No-weather first, then the three controls. Show that all curves use the same decision context. The absent future score is intentional: tomorrow's truth is not available tonight.",
            ),
            (
                "Minute 6-8: Shadow lab",
                "Run the -2 degree C peak-period simulation. It changes arrays in memory, never clean captures. Persistent bias affects both weather versions only from local noon through 20:00. A moved forecast is an effect, not demonstrated operational harm or a detected attack.",
            ),
            (
                "Minute 8-10: ask for the right guidance",
                "Ask whether decision-conditioned input integrity is a defensible cybersecurity research question; what attacker and collector trust assumptions are acceptable; which simple baseline must be beaten; and who could review the power-systems decision model. Supervision, funding and a co-advisor remain unconfirmed.",
            ),
        ],
    ),
    (
        "Questions you should be ready to answer",
        [
            (
                "Is this a proven novel cybersecurity defense?",
                "No. It is a tested measurement platform plus prior exploratory evidence. A defense must still beat matched-information baselines on an untouched evaluation.",
            ),
            (
                "Does a valid timestamp prove weather is correct?",
                "No. It authenticates a signed fingerprint/time statement under explicit trust assumptions. It cannot establish physical truth or honest source content.",
            ),
            (
                "Why not always use the cached forecast?",
                "A cached run may work well in some conditions and fail during rapid weather changes. We need prospective measurements and matched controls rather than assuming a universal winner.",
            ),
            (
                "Did you protect the real grid or save money?",
                "No measured real-world savings are established. This is public-data shadow research. The asymmetric loss is a proxy; RTS-GMLC is a separately labeled simulated benchmark, not actual utility dispatch.",
            ),
            (
                "Why not use a big neural network or the GPU for everything?",
                "The monitor mostly waits for networks, verifies files and runs small tree models. Parallel CPU training is appropriate. Keeping a GPU busy would not itself improve the scientific question. Earlier GPU experiments remain in the archived evidence.",
            ),
            (
                "Who is the author and who funded it?",
                "Manoj Pammina is the sole author for this direction. The research is self-funded. Professor Wang's supervision and government or utility funding are not confirmed.",
            ),
            (
                "Your short pitch",
                "I built SAFE-GRID V2 to preserve the evidence actually captured before a regional forecasting deadline and compare simple fallback choices without hindsight. It verifies cryptographic integrity but keeps source truth and timing uncertainty separate. My next research question is whether an evidence-conditioned decision policy can outperform equally informed simple and robust baselines under delivery faults and simulated source compromise. I would like your advice on the threat model, novelty threshold and a power-systems collaborator.",
            ),
        ],
    ),
    (
        "Operate it safely, then move into research",
        [
            (
                "Open the demo",
                "Double-click START_SAFE_GRID_V2.cmd in Desktop / PhD / safegrid_live_monitor, then open http://127.0.0.1:8502. Start with the Learn tab. The original V1 database and captures remain preserved; V2 uses its own state directory.",
            ),
            (
                "What runs in the background",
                "A Windows task collects hourly. A second task checks every five minutes for BAs in the 23:40-23:50 local forecast window. The hard cutoff is 23:55. The computer must be on and logged in. Sleeping or disconnected computers can miss runs; V2 records gaps instead of backdating them.",
            ),
            (
                "What to check over the next 2-4 weeks",
                "Look for stale collectors, partial coverage, timestamp failures, missed deadlines, provider revisions, bad-value flags and storage growth. Let the 24h/72h/7d label windows mature. A few weeks cannot establish performance across all seasons.",
            ),
            (
                "Backups and sharing",
                "Use the public export for review; it excludes API credentials and encrypted raw EIA bodies. Keep the private backup private because it includes the local decryption key. Restore only into a new empty directory and run the evidence audit. Nothing is pushed or published by these tools.",
            ),
            (
                "Research milestones after the meeting",
                "First agree on the attacker, decision and trust boundary. Then define a defense and stopping criteria. Freeze the protocol before collecting a genuinely fresh confirmatory evaluation. Obtain power-systems feedback before calling proxy changes scheduling savings. Add spatial weather only with a documented aggregation rule.",
            ),
            (
                "The claims you can make today",
                "The engineering prototype is working and tested; exact captures and predictions can be audited; the strong baselines remain visible. You cannot yet claim a superior novel defense, precise independent midnight proof, real attack detection, actual blackout prevention or a completed dissertation.",
            ),
        ],
    ),
]


def build():
    # Use the bundled document runtime when the project environment lacks ReportLab.
    try:
        import reportlab  # noqa: F401
    except ImportError:
        bundle = Path(
            r"C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt\dependencies\python\Lib\site-packages"
        )
        sys.path.append(str(bundle))
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            "SGTitle",
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=27,
            textColor=colors.HexColor("#102a43"),
            spaceAfter=15,
        )
    )
    styles.add(
        ParagraphStyle(
            "SGHeading",
            fontName="Helvetica-Bold",
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#087e8b"),
            spaceBefore=10,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            "SGBody",
            fontName="Helvetica",
            fontSize=10.5,
            leading=15.5,
            textColor=colors.HexColor("#243746"),
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle("SGSmall", fontName="Helvetica", fontSize=8.5, leading=11, alignment=TA_LEFT)
    )
    story, sections = [], []
    for i, (title, items) in enumerate(CHAPTERS, 1):
        story += [
            Paragraph(f"FIELD GUIDE / {i:02}", styles["SGHeading"]),
            Paragraph(title, styles["SGTitle"]),
        ]
        paragraphs = []
        for heading, text in items:
            story += [
                Paragraph(html.escape(heading), styles["SGHeading"]),
                Paragraph(html.escape(text), styles["SGBody"]),
            ]
            paragraphs.append(f"<h3>{html.escape(heading)}</h3><p>{html.escape(text)}</p>")
        sections.append(
            f"<section><span class='eyebrow'>FIELD GUIDE / {i:02}</span><h2>{html.escape(title)}</h2>{''.join(paragraphs)}</section>"
        )
        story.append(PageBreak())
    story += [
        Paragraph("REFERENCE / 11", styles["SGHeading"]),
        Paragraph("The 20 operating regions", styles["SGTitle"]),
        Paragraph(
            "Names below are the respondent names returned by the captured EIA-930 API response. A BA's footprint does not necessarily match state borders.",
            styles["SGBody"],
        ),
    ]
    names = json.loads((STATE / "ba_names.json").read_text())
    rows = [
        [Paragraph("BA", styles["SGSmall"]), Paragraph("EIA respondent name", styles["SGSmall"])]
    ]
    for ba, name in sorted(names.items()):
        rows.append(
            [Paragraph(ba, styles["SGSmall"]), Paragraph(html.escape(name), styles["SGSmall"])]
        )
    table = Table(rows, colWidths=[55, 435], repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dceff1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f8")]),
            ]
        )
    )
    story += [
        table,
        Spacer(1, 12),
        Paragraph("Primary explanations and source documentation", styles["SGHeading"]),
    ]
    sources = [
        "https://www.eia.gov/electricity/930-content/about.html",
        "https://www.rfc-editor.org/rfc/rfc3161.html",
        "https://freetsa.org/index_en.php",
        "https://freetsa.org/freetsa.html",
        "https://www.ecmwf.int/en/forecasts/datasets/open-data",
        "https://aviationweather.gov/data/api/",
        "https://cci.charlotte.edu/directory/weichao-wang/",
    ]
    for url in sources:
        story.append(
            Paragraph(f'<link href="{url}" color="#087e8b">{url}</link>', styles["SGSmall"])
        )

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#087e8b"))
        canvas.line(48, 805, 547, 805)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#607080"))
        canvas.drawString(48, 818, "SAFE-GRID V2 | Manoj Pammina | Learning and advisor handover")
        canvas.drawString(
            48, 27, "Engineering development | 5 December 2026 | No live grid control"
        )
        canvas.drawRightString(547, 27, str(doc.page))

    pdf = OUT / "SAFE_GRID_V2_Learning_and_Advisor_Guide.pdf"
    SimpleDocTemplate(
        str(pdf),
        pagesize=A4,
        rightMargin=50,
        leftMargin=50,
        topMargin=55,
        bottomMargin=48,
        title="SAFE-GRID V2: Learning and Advisor Guide",
        author="Manoj Pammina",
    ).build(story, onFirstPage=footer, onLaterPages=footer)
    header = """<!doctype html><html><head><meta charset='utf-8'><title>SAFE-GRID V2 Learning Guide</title><style>
    body{font:18px/1.65 system-ui;background:#eff4f7;color:#243746;margin:0}main{max-width:920px;margin:auto}header{background:#102a43;color:white;padding:42px;border-radius:0 0 18px 18px}section{background:white;margin:24px 0;padding:38px;border-radius:16px;box-shadow:0 4px 20px #102a4310}h2{font-size:30px;line-height:1.2;color:#102a43}h3,.eyebrow{color:#087e8b}.eyebrow{font-size:13px;font-weight:700;letter-spacing:2px}h3{margin-bottom:6px}p{margin-top:0}a{color:#087e8b}@media print{section{break-before:page;box-shadow:none;margin:0}body{background:white;font-size:12pt}}
    </style></head><body><main><header><div>MANOJ PAMMINA / 5 DECEMBER 2026</div><h1>SAFE-GRID V2</h1><p>From computer science to trustworthy grid forecasts.<br>A plain-language guide and advisor demonstration script.</p></header>"""
    (OUT / "Learning_Guide.html").write_text(
        header + "".join(sections) + "</main></body></html>", encoding="utf-8"
    )
    (OUT / "learning_content.json").write_text(json.dumps(CHAPTERS, indent=2), encoding="utf-8")
    print(pdf)


if __name__ == "__main__":
    build()
