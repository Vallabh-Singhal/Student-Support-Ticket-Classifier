"""
Reproducible generator for the synthetic student-support-request dataset.

Run:
    python data/generate_dataset.py

Produces data/support_requests.csv with columns: text,label
Categories: academics, hostel, technical_support, administration

Design notes
------------
- Examples are built by combining category-specific subject/issue/detail
  fragments with light templated variation (not a fixed set of hardcoded
  sentences) so there is lexical diversity within each class, similar to
  what real tickets would look like.
- A fixed random seed makes the dataset reproducible.
- A small number of deliberately ambiguous / cross-category / irrelevant
  examples are added and labelled by their dominant intent; these are the
  hard cases used later for manual-review testing and error analysis.
"""

import csv
import random

SEED = 42
random.seed(SEED)

OUT_PATH = "data/support_requests.csv"

# ---------------------------------------------------------------------------
# Category fragment banks
# ---------------------------------------------------------------------------

TEMPLATES = {
    "academics": {
        "openers": [
            "I need help with", "There is an issue with", "I want to ask about",
            "Can someone assist regarding", "I'm facing a problem with",
            "Requesting clarification on", "I have a query about",
        ],
        "subjects": [
            "my semester exam timetable", "the CGPA calculation on the portal",
            "a missing internal assessment mark", "re-evaluation of my answer script",
            "the course registration for next semester", "my attendance shortage condition",
            "the syllabus for the data structures course", "credit transfer from my minor",
            "the grade shown for my project course", "backlog exam registration",
            "assignment submission deadline extension", "the lab exam schedule clash",
            "my supervisor allotment for the thesis", "the elective course add/drop window",
            "incorrect marks uploaded for my mid-sem test", "makeup exam eligibility",
            "attendance not updated for a medical leave", "the question paper pattern for finals",
            "transcript request for higher studies", "scholarship renewal based on CGPA",
        ],
        "closers": [
            "Please guide me on the next steps.", "Kindly let me know who to contact.",
            "This is affecting my academic record.", "I need this resolved before the deadline.",
            "Could you clarify the procedure?", "Please advise at the earliest.",
            "", "", "",
        ],
    },
    "hostel": {
        "openers": [
            "I want to report", "There is a problem with", "I need help regarding",
            "Requesting action on", "I'm writing about", "Please look into",
            "I have a complaint about",
        ],
        "subjects": [
            "a broken fan in my hostel room", "the water supply being cut off since morning",
            "a leaking tap in the common washroom", "mess food quality in the dining hall",
            "my roommate allotment change request", "the wifi not working in the hostel block",
            "pest control needed in my room", "a non-functional geyser for hot water",
            "the hostel curfew timing extension", "lost hostel room key and lock replacement",
            "noise disturbance from the next room at night", "laundry service delay",
            "an unclean common bathroom on my floor", "mess fee refund for the month I was on leave",
            "a damaged bed and mattress in my room", "the elevator not working in the hostel building",
            "no electricity in the hostel wing since last night", "request to shift to a single occupancy room",
            "visitor entry rules at the hostel gate", "the hostel warden's contact for an emergency",
        ],
        "closers": [
            "Please send someone to fix this soon.", "This has been pending for several days.",
            "Kindly resolve this at the earliest.", "Please let me know the next steps.",
            "It is causing a lot of inconvenience.", "", "", "",
        ],
    },
    "technical_support": {
        "openers": [
            "I'm unable to", "Facing an issue trying to", "I need help to",
            "There is a technical problem when I try to", "I can't seem to",
            "Getting an error while trying to", "Need assistance to",
        ],
        "subjects": [
            "log in to the student portal", "reset my university email password",
            "connect to the campus wifi network", "access the online library database",
            "submit my assignment on the LMS", "upload my resume on the placement portal",
            "join the online class link on time", "access shared drive folder for my project",
            "fix a payment gateway error during fee submission", "print documents from the computer lab",
            "get the VPN working for remote access", "download my hall ticket from the portal",
            "fix the app crashing on the student mobile app", "recover my account after it got locked",
            "connect my laptop to the lab projector", "view my attendance on the ERP system",
            "fix a blank screen error on the exam portal", "update my mobile number in the system",
            "install the required software for my lab", "fix slow internet speed in the library",
        ],
        "closers": [
            "I keep getting an error message.", "It has not worked for two days now.",
            "Please help resolve this as soon as possible.", "I tried restarting but it didn't help.",
            "This is urgent since I have a deadline.", "", "", "",
        ],
    },
    "administration": {
        "openers": [
            "I would like to request", "I need information about", "Please assist with",
            "I'm writing to ask about", "I want to apply for", "Requesting help with",
            "I need clarification on",
        ],
        "subjects": [
            "a bonafide certificate for a bank loan", "my tuition fee refund process",
            "the fee payment deadline extension", "a duplicate ID card issuance",
            "updating my address in official records", "a no-objection certificate for an internship",
            "my scholarship disbursement status", "the admission fee receipt copy",
            "transfer certificate for migration", "the procedure for a name correction on my documents",
            "hostel fee payment receipt", "an official letter for visa application purposes",
            "the leave of absence application process", "my provisional degree certificate",
            "convocation registration details", "the fee structure for the next academic year",
            "a character certificate for a job application", "late fee waiver request",
            "changing my branch/department officially", "insurance claim documentation for students",
        ],
        "closers": [
            "Please let me know the required documents.", "Kindly process this at the earliest.",
            "I need this on priority for an application.", "Please guide me through the process.",
            "", "", "", "",
        ],
    },
}

# Deliberately hard / ambiguous / irrelevant examples, used later to stress
# test the confidence-based manual-review rule. Each is still assigned a
# best-fit label since the dataset must be fully labelled, but these are the
# cases most likely to get a low-confidence prediction.
HARD_CASES = [
    ("My hostel wifi is down and I can't submit my online assignment before the deadline.", "technical_support"),
    ("I was marked absent because the ERP attendance system crashed during the exam.", "technical_support"),
    ("I need a bonafide certificate but the portal to request one is not loading.", "technical_support"),
    ("The mess fee was deducted twice and I also can't see the receipt on the portal.", "administration"),
    ("My room fan is broken and the maintenance request form on the hostel app won't submit.", "hostel"),
    ("I want to know who to contact about my internal marks since my advisor is on leave.", "academics"),
    ("Is there a refund if I withdraw from a hostel room mid semester.", "administration"),
    ("hey", "administration"),
    ("asdkj test 12345", "administration"),
    ("What's the weather like today?", "administration"),
    ("Can you recommend a good movie to watch this weekend?", "administration"),
    ("I love the new cafeteria menu, great job!", "administration"),
    ("", "administration"),
    ("Please help", "administration"),
    ("I have a general question.", "administration"),
]

CATEGORIES = list(TEMPLATES.keys())
N_PER_CATEGORY = 55  # 4 * 55 = 220 generated + hard cases ≈ 235 total


def build_sentence(category: str) -> str:
    t = TEMPLATES[category]
    opener = random.choice(t["openers"])
    subject = random.choice(t["subjects"])
    closer = random.choice(t["closers"])
    sentence = f"{opener} {subject}."
    if closer:
        sentence += f" {closer}"
    return sentence.strip()


def generate():
    rows = []
    seen = set()
    for category in CATEGORIES:
        count = 0
        attempts = 0
        while count < N_PER_CATEGORY and attempts < N_PER_CATEGORY * 20:
            attempts += 1
            text = build_sentence(category)
            key = (category, text)
            if key in seen:
                continue
            seen.add(key)
            rows.append((text, category))
            count += 1

    # Add the hard / ambiguous / irrelevant cases (kept out of dedup check
    # since a couple of these are intentionally terse/empty-ish)
    for text, label in HARD_CASES:
        rows.append((text, label))

    random.shuffle(rows)
    return rows


def main():
    rows = generate()
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUT_PATH}")
    from collections import Counter
    print(Counter(r[1] for r in rows))


if __name__ == "__main__":
    main()
