"""
Communication agent: writes alerts in English, Telugu and Hindi and sends them on Telegram.
Run from the project folder:  python -m agents.comms            (safe: nothing sent without keys)
                              python -m agents.comms --approve  (human approved the Evacuate alerts)
"""
import os
import sys

import pandas as pd
import requests
from dotenv import load_dotenv

from agents.network import is_online
from agents.routing import BLOCK_ABOVE, build_road_graph, nearest_safe_shelter
from decision.snapshot import city_snapshot
from models.prediction import DATA

load_dotenv()          # reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the .env file

# Fixed, checked wording for each action. Only zone / shelter / route change.
TEMPLATES = {
    "Alert": {
        "en": "⚠️ Flood alert for {zone}. Heavy rain is expected in the next 6 hours. Stay alert and keep emergency items ready.",
        "te": "⚠️ {zone} కు వరద హెచ్చరిక. రాబోయే 6 గంటల్లో భారీ వర్షం పడే అవకాశం ఉంది. అప్రమత్తంగా ఉండండి, అత్యవసర వస్తువులను సిద్ధంగా ఉంచుకోండి.",
        "hi": "⚠️ {zone} के लिए बाढ़ की चेतावनी। अगले 6 घंटों में भारी बारिश की संभावना है। सतर्क रहें और ज़रूरी सामान तैयार रखें।",
    },
    "Pre-position": {
        "en": "🟠 Flood warning for {zone}. Rescue teams are being positioned nearby. Move valuables to higher ground and be ready to leave.",
        "te": "🟠 {zone} లో వరద ముప్పు. సహాయక బృందాలను సమీపంలో ఉంచుతున్నాము. విలువైన వస్తువులను ఎత్తైన చోటికి చేర్చండి, బయలుదేరడానికి సిద్ధంగా ఉండండి.",
        "hi": "🟠 {zone} में बाढ़ का खतरा। बचाव दल पास में तैनात किए जा रहे हैं। कीमती सामान ऊँचाई पर रखें और निकलने के लिए तैयार रहें।",
    },
    "Evacuate": {
        "en": "🔴 EVACUATE {zone} now. Go to the shelter in {shelter}. Route: {route}. Do not walk or drive through flood water.",
        "te": "🔴 {zone} ను వెంటనే ఖాళీ చేయండి. {shelter} లోని సహాయ శిబిరానికి వెళ్లండి. మార్గం: {route}. వరద నీటిలో నడవకండి, వాహనం నడపకండి.",
        "hi": "🔴 {zone} को तुरंत खाली करें। {shelter} में बने आश्रय स्थल पर जाएँ। रास्ता: {route}। बाढ़ के पानी में पैदल या गाड़ी से न जाएँ।",
    },
    "Cutoff": {
        "en": "🔴 {zone} is cut off by flood water. Do not travel. Move to the highest floor and wait for rescue boats.",
        "te": "🔴 {zone} వరద నీటితో అన్ని వైపులా తెగిపోయింది. బయటకు వెళ్లకండి. పై అంతస్తుకు వెళ్లి సహాయక పడవల కోసం వేచి ఉండండి.",
        "hi": "🔴 {zone} बाढ़ के पानी से कट गया है। बाहर न निकलें। सबसे ऊपरी मंज़िल पर जाएँ और बचाव नावों का इंतज़ार करें।",
    },
}


def build_messages(snap, shelters, zones):
    """One 3-language message for every zone that needs an alert."""
    blocked = set(snap[snap.flood_prob > BLOCK_ABOVE].zone_id)
    names = dict(zip(snap.zone_id, snap.name))
    g = build_road_graph(zones)
    out = []
    for z in snap.itertuples():
        if z.action == "Monitor":
            continue                                   # nothing to tell people
        key, shelter, route = z.action, "", ""
        if z.action == "Evacuate":
            best = nearest_safe_shelter(g, z.zone_id, shelters, blocked)
            if best:
                _, path, _ = best
                shelter, route = names[path[-1]], " > ".join(names[n] for n in path)
            else:
                key = "Cutoff"
        text = "\n\n".join(TEMPLATES[key][lang].format(zone=z.name, shelter=shelter, route=route)
                           for lang in ("en", "te", "hi"))
        out.append({"zone": z.name, "action": z.action, "text": text,
                    "needs_approval": z.action == "Evacuate"})
    return out



def send_telegram(text):
    """Sends one message. Without keys it only pretends (dry run)."""
    token, chat_id = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return "dry run (no Telegram keys in .env)"
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": text}, timeout=10)
    except requests.RequestException:
        return "FAILED (no internet)"
    return "sent" if r.ok else f"FAILED ({r.status_code})"


def send_whatsapp(text):
    """Sends on WhatsApp through Twilio. Without keys it only pretends (dry run)."""
    sid, token = os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN")
    sender, numbers = os.getenv("TWILIO_WHATSAPP_FROM"), os.getenv("WHATSAPP_TO")
    if not (sid and token and sender and numbers):
        return "dry run (no WhatsApp keys in .env)"
    results = []
    for number in numbers.split(","):                  # several numbers separated by commas
        try:
            r = requests.post(f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
                              auth=(sid, token),
                              data={"From": f"whatsapp:{sender.strip()}",
                                    "To": f"whatsapp:{number.strip()}", "Body": text},
                              timeout=10)
        except requests.RequestException:
            results.append("FAILED (no internet)")
            continue
        results.append("sent" if r.ok else f"FAILED ({r.status_code})")
    return ", ".join(results)


def send_alert(text):
    """Sends the message on every channel and reports what happened on each."""
    if not is_online():
        return "FAILED (offline - alert not sent, use phone or radio)"
    return f"Telegram: {send_telegram(text)} | WhatsApp: {send_whatsapp(text)}"


if __name__ == "__main__":
    approved = "--approve" in sys.argv
    hour, snap = city_snapshot()
    zones = pd.read_csv(DATA / "zones.csv")
    shelters = pd.read_csv(DATA / "shelters.csv")

    messages = build_messages(snap, shelters, zones)
    print(f"Hour {hour}: {len(messages)} zones need an alert "
          f"(human approval given: {approved})\n")
    for m in messages:
        if m["needs_approval"] and not approved:
            status = "WAITING for human approval - not sent"
        else:
            status = send_alert(m["text"])
        print(f"=== {m['zone']} | {m['action']} | {status}")
    print("\n--- Example message ---")
    print(messages[0]["text"])