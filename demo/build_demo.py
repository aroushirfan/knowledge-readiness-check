"""Build the demo corpus: a FICTIONAL heat pump company with problems planted on purpose.

Lumivaara Pumps Oy does not exist. Every number, price and rule below is invented.
Run: python demo/build_demo.py   (needs the dev extra, for the PDF files)
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "corpus"

# model: heating kW, noise dB, refrigerant g, breaker A, clearance cm, filter weeks, coldest C, weight kg, price
MODELS = {
    "LV-20": (2.0, 38, 550, 10, 10, 4, -20, 29, 1290),
    "LV-35": (3.5, 41, 720, 10, 12, 4, -25, 33, 1590),
    "LV-50": (5.0, 44, 980, 16, 15, 6, -25, 41, 1990),
    "LV-70": (7.0, 47, 1250, 16, 20, 6, -28, 52, 2490),
    "LVX-40": (4.0, 36, 810, 10, 15, 8, -30, 38, 2190),
    "LVX-60": (6.0, 40, 1100, 16, 20, 8, -32, 49, 2790),
    "LVW-90": (9.0, 49, 1900, 25, 30, 12, -28, 118, 6900),
    "LVW-120": (12.0, 52, 2400, 32, 35, 12, -28, 142, 8400),
}
# model: (code, meaning, fix)
ERRORS = {
    "LV-20": [("E3", "blocked drain", "clear the drain hose and restart"), ("E7", "indoor fan stopped", "check the fan plug")],
    "LV-35": [("E3", "low refrigerant", "stop the unit and call a certified technician"), ("E9", "outdoor sensor fault", "replace the outdoor sensor")],
    "LV-50": [("E4", "compressor overheating", "clean the outdoor coil"), ("E7", "indoor fan stopped", "replace the fan motor")],
    "LV-70": [("E5", "voltage too low", "ask an electrician to measure the supply"), ("E9", "outdoor sensor fault", "check the sensor cable")],
    "LVX-40": [("F1", "lost wireless connection", "hold the reset button for 12 seconds"), ("F6", "ice on the outdoor unit", "run the manual defrost")],
    "LVX-60": [("F1", "lost wireless connection", "hold the reset button for 20 seconds"), ("F8", "expansion valve stuck", "order spare part SP-618")],
    "LVW-90": [("W2", "water pressure too low", "fill the circuit to 1.5 bar"), ("W5", "circulation pump jammed", "bleed the pump")],
    "LVW-120": [("W2", "water pressure too low", "fill the circuit to 1.8 bar"), ("W5", "circulation pump jammed", "replace the pump cartridge")],
}

POLICIES = {
    "sales/returns-policy.md": """# Returns policy
Last updated: 2026-05-12

Private customers can send back an unused heat pump within 30 days of delivery. The original box is needed.
We pay the money back within 14 days after the unit arrives at the Oulu warehouse.

Installed units cannot be returned under this policy. Use the warranty process instead.

The customer pays the return freight unless the unit was damaged on the way.
""",
    # planted conflict with the returns policy
    "support/customer-faq.md": """# Customer questions and answers
Last updated: 2024-10-02

**Can I change my mind?** Yes. Private customers can send back an unused heat pump within 14 days of delivery.

**Does the pump work in summer?** Every LV and LVX model also cools. The LVW models only heat water.

**Who may install it?** Only a certified refrigeration technician. Installing it yourself ends the warranty.

**How loud is it?** See the noise level in the installation guide of your model.
""",
    "support/warranty-terms.md": """# Warranty terms
Last updated: 2026-02-03

All indoor and outdoor units have a warranty of 5 years from the installation date. The compressor is covered for 7 years.
The warranty needs a yearly service visit recorded in the service log.

Damage from lightning, flooding or home-made repairs is not covered.

To make a claim, send the serial number, two photos and the installation certificate to the support desk.
""",
    # planted conflict with the warranty terms
    "sales/sales-handbook.docx": """Sales handbook
Last updated: 2025-11-20

Lead with total running cost, not with the price of the unit.

Tell customers that all indoor and outdoor units have a warranty of 3 years from the installation date.

A salesperson may give a discount of up to 8 percent. Anything above that needs approval from the sales manager.

Quotes stay valid for 21 days. After that, ask the pricing team for new figures.

Dealers who order more than 40 units a year move to the gold tier and get free freight.
""",
    "hr/remote-work.md": """# Remote work
Last updated: 2026-08-18

Office staff may work from home up to three days a week. Agree the days with your team lead.
Everyone comes to the Tampere office on Tuesdays.

Working from another country needs written approval from HR at least 30 days before, and is limited to 20 working days a year.

The company pays for a monitor and a chair, up to 350 euros in total every four years.
""",
    # planted: old version of the same document
    "hr/remote-work_old.md": """# Remote work
Last updated: 2021-03-01

Office staff may work from home up to one day a week during the pandemic. Agree the day with HR.
""",
    "hr/travel-expenses.docx": """Travel and expenses
Last updated: 2026-01-15

Send expense claims within 60 days of the trip. Claims without a receipt are not paid.

Trains come first. Flying inside Finland is allowed only when the train takes longer than five hours.

A hotel night may cost up to 140 euros in Finland and 190 euros abroad.
""",
    "hr/holiday-and-sick-leave.md": """# Holidays and sick leave
Last updated: 2026-04-07

Tell your team lead before 9:00 on the first sick day. You need a doctor's certificate from the fourth day.

Summer holiday wishes must be in the calendar by the end of March.
""",
    "it/password-and-access.md": """# Passwords and access
Last updated: 2026-06-22

Every account needs two-step login. Passwords have at least 14 characters.

Lost your phone? Call the IT desk on the same day so they can block the old login codes.

Contractors get access for 90 days at a time. The project owner renews it.
""",
    # planted: stale
    "it/vpn-guide.md": """# VPN guide
Last updated: 2020-09-14

Install the NorthGate client, choose the server Tampere-1 and sign in with your smart card.

The connection closes after 45 minutes without use.
""",
    "logistics/warehouse-shipping.md": """# Warehouse and shipping
Last updated: 2026-07-30

Orders placed before 13:00 leave the Oulu warehouse on the same day. Northern Lapland gets deliveries on Wednesdays only.

Water heat pumps weigh over 100 kilos and always travel by pallet with a tail lift.

Report transport damage to the carrier within 7 days and add photos of the packaging.
""",
    "safety/refrigerant-handling.pdf": """Refrigerant handling
Last updated: 2026-03-19

All air models use R32, which is mildly flammable. The water models use R290, which is highly flammable.

Keep at least 3 metres from open flames when opening a circuit. Ventilate the room for 20 minutes after a leak.

Write every refill into the F-gas log on the same day.
""",
    # planted: stale
    "safety/ladder-and-roof-work.md": """# Ladder and roof work
Last updated: 2019-05-06

Use a harness above two metres. Nobody works on a roof alone. Stop the work when the wind is above 12 metres per second.
""",
    "support/support-desk.md": """# Support desk
Last updated: 2026-09-01

The desk answers calls from Monday to Friday between 8:00 and 17:00. Dealers have an emergency line on weekends.

A broken heat pump in freezing weather is priority one. A technician contacts the customer within 4 hours.

Normal tickets get an answer within two working days.
""",
    "support/service-contracts.md": """# Service contracts
Last updated: 2026-02-26

The Basic contract costs 129 euros a year and includes one visit. The Plus contract costs 219 euros and adds spare parts.

A contract renews by itself. The customer can end it with one month of notice.
""",
    # planted: undated
    "sales/dealer-training-notes.txt": """Dealer training notes

New dealers take a two-day course in Tampere before they may sell the water models.

The course costs nothing for dealers in the gold tier. Others pay 450 euros per person.
""",
    "support/recycling.md": """# Recycling old units
Last updated: 2025-08-11

We take back one old unit for every new one sold. A technician empties the refrigerant before transport.
""",
}

# Written the way people ask, not the way the documents are worded.
POLICY_QUESTIONS = [
    ("How long does a buyer have to return a pump they never used?", "30 days", "sales/returns-policy.md", ["within 30 days"]),
    ("How soon do customers get their refund?", "within 14 days", "sales/returns-policy.md", ["14 days"]),
    ("Who covers the cost of shipping a returned unit?", "the customer", "sales/returns-policy.md", ["customer pays"]),
    ("For how many years is the compressor guaranteed?", "7 years", "support/warranty-terms.md", ["seven years"]),
    ("What do we need from someone who wants to file a guarantee claim?", "serial number, two photos and the installation certificate", "support/warranty-terms.md", []),
    ("How big a price cut can a salesperson offer without asking anyone?", "8 percent", "sales/sales-handbook.docx", ["8%"]),
    ("When does an offer to a customer expire?", "21 days", "sales/sales-handbook.docx", ["after 21 days"]),
    ("How much must a dealer buy to get free delivery?", "more than 40 units a year", "sales/sales-handbook.docx", ["40 units"]),
    ("How often can I do my job from home?", "three days a week", "hr/remote-work.md", ["three days", "3 days"]),
    ("Which weekday is everybody expected in Tampere?", "Tuesday", "hr/remote-work.md", ["Tuesdays"]),
    ("Can I work from Spain for a while, and for how long?", "20 working days a year", "hr/remote-work.md", ["20 working days"]),
    ("What budget do I have for a home office chair and screen?", "350 euros", "hr/remote-work.md", ["€350", "350"]),
    ("What is the deadline for getting my trip costs back?", "60 days", "hr/travel-expenses.docx", ["within 60 days"]),
    ("When am I allowed to take a plane domestically?", "when the train takes longer than five hours", "hr/travel-expenses.docx", ["five hours", "5 hours"]),
    ("Maximum room price for an overnight stay in Germany?", "190 euros", "hr/travel-expenses.docx", ["€190", "190"]),
    ("I have been ill since Monday, when must I see a physician?", "from the fourth day", "hr/holiday-and-sick-leave.md", ["fourth day"]),
    ("By when should I plan my July vacation?", "by the end of March", "hr/holiday-and-sick-leave.md", ["end of March"]),
    ("How long should my login secret be?", "14 characters", "it/password-and-access.md", ["at least 14"]),
    ("How long can an external consultant use our systems?", "90 days", "it/password-and-access.md", ["90 days at a time"]),
    ("What is the cut-off for same-day dispatch?", "13:00", "logistics/warehouse-shipping.md", ["1 pm", "1:00 pm"]),
    ("On which day can a customer in Inari get a delivery?", "Wednesday", "logistics/warehouse-shipping.md", ["Wednesdays"]),
    ("How quickly must a damaged parcel be reported?", "within 7 days", "logistics/warehouse-shipping.md", ["7 days"]),
    ("Which gas is inside the water heat pumps?", "R290", "safety/refrigerant-handling.pdf", []),
    ("How long should the room be aired after gas escapes?", "20 minutes", "safety/refrigerant-handling.pdf", []),
    ("What are the phone hours for customer help?", "8:00 and 17:00", "support/support-desk.md", ["8:00 to 17:00", "8:00-17:00", "8 to 17"]),
    ("A family has no heating and it is minus 20 outside. How fast do we react?", "within 4 hours", "support/support-desk.md", ["4 hours"]),
    ("What is the yearly price of the cheaper maintenance plan?", "129 euros", "support/service-contracts.md", ["€129", "129"]),
    ("What does a non-gold dealer pay for the course?", "450 euros per person", "sales/dealer-training-notes.txt", ["450 euros", "450"]),
    ("In what wind should roof jobs be stopped?", "12 metres per second", "safety/ladder-and-roof-work.md", ["12 m/s", "12 meters per second"]),
    ("What happens to a customer's old heat pump?", "we take back one old unit for every new one sold", "support/recycling.md", ["take back"]),
]

# (question, field index, how the answer is written)
MODEL_QUESTIONS = [
    ("How loud is the {m}?", 1, "{v} dB"),
    ("Which fuse size does the {m} need?", 3, "{v} A"),
    ("How cold can it get outside before the {m} stops heating?", 6, "{v}"),
    ("How often should I wash the filter in my {m}?", 5, "every {v} weeks"),
    ("What does the {m} cost?", 8, "{v} euros"),
]


def installation(m):
    kw, db, gas, amp, gap, _, cold, kg, price = MODELS[m]
    return f"""# {m} installation guide
Last updated: 2026-04-21

The {m} gives {kw:g} kW of heat and keeps working down to {cold} degrees Celsius. The indoor unit makes {db} dB of sound at one metre. The recommended retail price is {price} euros including VAT.

## Before you start

Only a certified refrigeration technician may install this unit. Check that the wall carries {kg} kg.

## Position

Leave {gap} cm of free space on both sides of the outdoor unit. Do not place it under a roof edge where snow can fall on it.

## Electricity

Connect the unit to its own circuit with a {amp} A breaker. An electrician must sign the installation certificate.

## Refrigerant

The factory charge is {gas} g. Test the pipes for leaks before opening the valves.
"""


def maintenance(m):
    weeks = MODELS[m][5]
    return f"""# {m} care and maintenance
Last updated: 2026-04-21

## Cleaning at home

Clean the air filter every {weeks} weeks. Use lukewarm water and let the filter dry fully before you put it back.

Keep leaves and snow away from the outdoor unit. Never use a sharp tool on ice.

## Yearly service

A technician checks the pressure, the drain and the electrical contacts once a year and signs the service log. Without the signature the warranty can end.
"""


def errors(m):
    rows = "\n".join(f"| {c} | {what} | {fix} |" for c, what, fix in ERRORS[m])
    return f"""# {m} error codes
Last updated: 2026-06-10

Turn the unit off before you touch anything. If the same code comes back twice in one day, call the support desk.

| Code | What it means | What to do |
|---|---|---|
{rows}
"""


def write_docx(path, text):
    import docx

    doc = docx.Document()
    lines = [x for x in text.strip().split("\n") if x.strip()]
    doc.add_heading(lines[0], 0)
    for line in lines[1:]:
        doc.add_paragraph(line)
    doc.core_properties.author = "Fictional demo"
    doc.core_properties.created = doc.core_properties.modified = datetime(2026, 1, 1)
    doc.save(path)


def write_pdf(path, lines):
    from reportlab.pdfgen.canvas import Canvas

    c = Canvas(str(path), invariant=1)
    y = 800
    for line in lines:
        words, cur = line.split(), ""
        for w in [*words, None]:
            if w is None or len(cur) + len(w) > 85:
                c.drawString(50, y, cur)
                y, cur = y - 16, ""
            if w:
                cur = f"{cur} {w}".strip()
        y -= 6
    c.showPage()
    c.save()


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    files = dict(POLICIES)
    for m in MODELS:
        s = m.lower()
        files[f"products/{s}-installation.md"] = installation(m)
        files[f"products/{s}-maintenance.md"] = maintenance(m)
        files[f"products/{s}-errors.md"] = errors(m)
    files["support/warranty-terms-copy.txt"] = POLICIES["support/warranty-terms.md"]  # planted: exact copy
    files["products/spare-parts-list.txt"] = "Spare parts\n\nTo be added.\n"  # planted: nearly empty
    for name, text in files.items():
        p = OUT / name
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix == ".docx":
            write_docx(p, text)
        elif p.suffix == ".pdf":
            write_pdf(p, text.strip().split("\n"))
        else:
            p.write_text(text, encoding="utf-8", newline="\n")
    write_pdf(OUT / "safety/scanned-inspection-form.pdf", [])  # planted: PDF without text

    qs = [{"question": q, "answer": a, "sources": [s], "accept": acc} for q, a, s, acc in POLICY_QUESTIONS]
    for i, m in enumerate(MODELS):
        for j in range(3):  # three of the five question types per model, in rotation
            q, field, fmt = MODEL_QUESTIONS[(i + j) % len(MODEL_QUESTIONS)]
            v = MODELS[m][field]
            part = "maintenance" if field == 5 else "installation"
            qs.append({"question": q.format(m=m), "answer": fmt.format(v=v), "sources": [f"products/{m.lower()}-{part}.md"],
                       "accept": [f"{v} degrees", f"{v}°C"] if field == 6 else [f"{v} amp", f"€{v}", f"{v} weeks"]})
        code, what, fix = ERRORS[m][i % 2]
        qs.append({"question": f"My {m} shows {code}. What is wrong and what should I do?", "answer": fix,
                   "sources": [f"products/{m.lower()}-errors.md"], "accept": []})
    with (HERE / "questions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(qs, 1):
            f.write(json.dumps({"id": f"q{n:03d}", **q, "verified": True}, ensure_ascii=False) + "\n")
    print(f"{len(files) + 1} documents and {len(qs)} questions in {HERE}")


if __name__ == "__main__":
    main()
