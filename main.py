import os
import cv2
import numpy as np
import easyocr
import util
import random
import re
import csv
import time
from collections import Counter
import tkinter as tk
from tkinter import scrolledtext
from PIL import Image, ImageTk

# capture printed messages so we can show them in a Tkinter window later
_original_print = print
_gui_log_buffer = []
def print(*args, **kwargs):
    try:
        _original_print(*args, **kwargs)
    except Exception:
        pass
    try:
        msg = ' '.join(str(a) for a in args)
        _gui_log_buffer.append(msg)
    except Exception:
        pass

# PATHS 
path_general = 'C:/Users/User_Name/Desktop/yolov3-frm-opencv-object-detection-master'
model_cfg_path = os.path.join(path_general, 'model', 'cfg', 'configuration.cfg')
model_weights_path = os.path.join(path_general, 'model', 'weights', 'model.weights')

img_dir = 'C:/Users/User_Name/Desktop/ALPR'
csv_path = 'registracije.csv'

# CSV INIT 
if not os.path.exists(csv_path):
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['registracija'])

def load_db():
    with open(csv_path, 'r', encoding='utf-8') as f:
        return set(row[0] for row in csv.reader(f) if row and row[0] != 'registracija')

def save_db(db):
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['registracija'])
        for r in sorted(db):
            writer.writerow([r])

# TIMER FILE 
# Persistent file that stores first/last seen times and last interval
times_path = 'plate_times.csv'

def load_times():
    times = {}
    if not os.path.exists(times_path):
        return times
    with open(times_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            times[row['registracija']] = {
                'first_seen': row.get('first_seen', ''),
                'last_seen': row.get('last_seen', ''),
                'last_interval_sec': row.get('last_interval_sec', '')
            }
    return times

def save_times(times):
    with open(times_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['registracija', 'first_seen', 'last_seen', 'last_interval_sec']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for reg, data in sorted(times.items()):
            writer.writerow({
                'registracija': reg,
                'first_seen': data.get('first_seen', ''),
                'last_seen': data.get('last_seen', ''),
                'last_interval_sec': data.get('last_interval_sec', '')
            })

def format_duration(seconds):
    try:
        seconds = int(seconds)
    except:
        return "00:00:00"
    hrs, rem = divmod(seconds, 3600)
    mins, secs = divmod(rem, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}"

# IMAGE 
random_file = random.choice(os.listdir(img_dir))
img_path = os.path.join(img_dir, random_file)

# MODEL 
net = cv2.dnn.readNetFromDarknet(model_cfg_path, model_weights_path)

img = cv2.imread(img_path)
H, W, _ = img.shape

blob = cv2.dnn.blobFromImage(img, 1 / 255, (416, 416), (0, 0, 0), True)
net.setInput(blob)
detections = util.get_outputs(net)

# DETECTIONS 
CONF_THRESH = 0.4

bboxes = []
scores = []

for detection in detections:
    score = np.amax(detection[5:])
    if score < CONF_THRESH:
        continue

    xc, yc, w, h = detection[:4]
    bbox = [int(xc * W), int(yc * H), int(w * W), int(h * H)]

    bboxes.append(bbox)
    scores.append(score)

bboxes, _, _ = util.NMS(bboxes, [0]*len(bboxes), scores)

# OCR 
reader = easyocr.Reader(['en'], gpu=False)

OCR_DIGIT_FIX = {
    'O': '0',
    'D': '0',
    'Q': '0',
    'I': '1',
    'L': '1',
    'Z': '2',
    'S': '5',
    'G': '6',
    'B': '8'
}

def normalize_bih_plate(text):
    text = re.sub(r'[^A-Z0-9]', '', text.upper())

    if len(text) < 7:
        return None

    for i in range(len(text) - 6):
        sub = list(text[i:i+7])

        # korekcije OCR → numbers
        for idx in [1,2,4,5,6]:
            if sub[idx] in OCR_DIGIT_FIX:
                sub[idx] = OCR_DIGIT_FIX[sub[idx]]

        # korekcije OCR → letters
        if sub[0].isdigit():
            sub[0] = 'M'
        if sub[3].isdigit():
            sub[3] = 'A'

        # VALIDACIJA (2 formata)
        if not sub[0].isalpha():
            continue
        if not sub[3].isalpha():
            continue
        if not all(sub[i].isdigit() for i in [1,2,4,5,6]):
            continue

        return f"{sub[0]}{sub[1]}{sub[2]}-{sub[3]}-{sub[4]}{sub[5]}{sub[6]}"

    return None

# PROCESS 
db = load_db()
plate_votes = Counter()

for bbox in bboxes:
    xc, yc, w, h = bbox

    pad_w = int(0.05 * w)
    pad_h = int(0.15 * h)

    plate = img[
        int(yc - h / 2 + pad_h):int(yc + h / 2 - pad_h),
        int(xc - w / 2 + pad_w):int(xc + w / 2 - pad_w)
    ].copy()

    cv2.rectangle(
        img,
        (int(xc - w / 2), int(yc - h / 2)),
        (int(xc + w / 2), int(yc + h / 2)),
        (0, 255, 0),
        2
    )

    gray = cv2.cvtColor(plate, cv2.COLOR_BGR2GRAY)
    blur = cv2.bilateralFilter(gray, 11, 17, 17)

    _, th1 = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th2 = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, 11, 2
    )
    edges = cv2.Canny(blur, 50, 150)

    for img_ver in [gray, th1, th2, edges]:
        output = reader.readtext(
            img_ver,
            allowlist='AEJKMOT0123456789',
            detail=1
        )
        for _, text, score in output:
            norm = normalize_bih_plate(text)
            if norm:
                plate_votes[norm] += score


# FINAL RESULT 
found_plate = None

if plate_votes:
    found_plate, best_score = plate_votes.most_common(1)[0]

# VRIJEME IZMEĐU ULASKA I IZLASKA 
times = load_times()
now = time.time()

if found_plate:
    t = times.get(found_plate)
    if not t or not t.get('first_seen'):
        times[found_plate] = {'first_seen': str(now), 'last_seen': '', 'last_interval_sec': ''}
        save_times(times)
        print("Automobil je ušao u garažu.")
    else:
        try:
            first = float(t.get('first_seen', 0))
            elapsed = now - first
            times[found_plate]['last_interval_sec'] = str(elapsed)
            times[found_plate]['last_seen'] = str(now)
            # reset first_seen to now to start measuring next interval
            times[found_plate]['first_seen'] = str(now)
            save_times(times)
            print(f"Vrijeme provedeno u garaži: {format_duration(elapsed)} ({elapsed:.2f}s)")
        except Exception:
            times[found_plate]['first_seen'] = str(now)
            save_times(times)
            print("Auto je ušao u garažu.")

# DISPLAY 
# Image display is now embedded into the Tkinter modal below (no matplotlib popup)

# TERMINAL UI 
print("\n==============================")

# Tkinter UI helpers 
def _show_logs_and_message(title, lines, message, yes_no=False, yes_text='Da', no_text='Ne', img=None):
    # runs a modal Tk window, returns 'y'/'n'/None
    root = tk.Tk()
    root.title(title)

    # overall layout
    main_frame = tk.Frame(root)
    main_frame.pack(padx=8, pady=8, fill=tk.BOTH, expand=True)

    left = tk.Frame(main_frame)
    left.pack(side=tk.LEFT, padx=(0,8))
    right = tk.Frame(main_frame)
    right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # image area (left)
    if img is not None:
        try:
            pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            max_w, max_h = 640, 480
            w, h = pil.size
            scale = min(max_w / w if w else 1, max_h / h if h else 1, 1)
            if scale < 1:
                pil = pil.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            photo = ImageTk.PhotoImage(pil)
            img_label = tk.Label(left, image=photo, bd=2, relief=tk.SUNKEN)
            img_label.image = photo
            img_label.pack()
        except Exception:
            lbl_err = tk.Label(left, text='[Slika nije dostupna]')
            lbl_err.pack()
    else:
        lbl_noimg = tk.Label(left, text='[Nema slike]')
        lbl_noimg.pack()

    # logs area (right)
    lbl_logs = tk.Label(right, text='Dnevnik (log):', font=('Helvetica', 11, 'bold'))
    lbl_logs.pack(anchor='w')
    txt = scrolledtext.ScrolledText(right, width=60, height=20, wrap=tk.WORD)
    txt.pack(fill=tk.BOTH, expand=True)
    for line in lines:
        txt.insert(tk.END, line + "\n")
    if message:
        txt.insert(tk.END, "\n" + message + "\n")
    txt.configure(state='disabled')

    result = {'choice': None}

    # buttons / prompt area
    btn_frame = tk.Frame(root)
    btn_frame.pack(pady=6)

    # action button: add/remove registration directly from GUI and update timers
    def on_action():
        try:
            now = time.time()
            if found_plate in db:
                # remove registration and stop timer
                t = times.get(found_plate, {})
                first = t.get('first_seen')
                if first:
                    try:
                        elapsed = now - float(first)
                    except Exception:
                        elapsed = None
                    times.setdefault(found_plate, {})['last_seen'] = str(now)
                    times.setdefault(found_plate, {})['last_interval_sec'] = str(elapsed) if elapsed is not None else ''
                    times.setdefault(found_plate, {})['first_seen'] = ''
                    save_times(times)
                db.remove(found_plate)
                save_db(db)
                if elapsed is not None:
                    msg = f"Registracija {found_plate} uklonjena iz baze. Vrijeme prisustva: {format_duration(elapsed)} ({elapsed:.2f}s)"
                else:
                    msg = f"Registracija {found_plate} uklonjena iz baze. Vrijeme nije dostupno."
                print(msg)
                # update GUI log
                txt.configure(state='normal')
                txt.insert(tk.END, msg + "\n")
                txt.configure(state='disabled')
                txt.see(tk.END)
                # disable action button after removing
                action_btn.config(state=tk.DISABLED)
            else:
                # add registration and start timer
                db.add(found_plate)
                save_db(db)
                times.setdefault(found_plate, {})['first_seen'] = str(now)
                times.setdefault(found_plate, {})['last_seen'] = ''
                times.setdefault(found_plate, {})['last_interval_sec'] = ''
                save_times(times)
                msg = f"Registracija {found_plate} dodana u bazu. Timer pokrenut."
                print(msg)
                txt.configure(state='normal')
                txt.insert(tk.END, msg + "\n")
                txt.configure(state='disabled')
                txt.see(tk.END)
                # disable action button after adding
                action_btn.config(state=tk.DISABLED)
        except Exception as e:
            err = f"Greška pri ažuriranju baze: {e}"
            print(err)
            txt.configure(state='normal')
            txt.insert(tk.END, err + "\n")
            txt.configure(state='disabled')
            txt.see(tk.END)

    # add/remove action button (label depends on current db state)
    if found_plate in db:
        action_label = 'UKLONI iz baze'
    else:
        action_label = 'DODAJ u bazu'
    action_btn = tk.Button(btn_frame, text=action_label, command=on_action, width=14,
                           bg='#1e90ff', fg='white', font=('Helvetica', 10, 'bold'))
    action_btn.pack(side=tk.LEFT, padx=6)

    if yes_no:
        prompt_lbl = tk.Label(btn_frame, text=message, font=('Helvetica', 12))
        prompt_lbl.pack(side=tk.LEFT, padx=8)

        def on_yes():
            result['choice'] = 'y'
            root.destroy()

        def on_no():
            result['choice'] = 'n'
            root.destroy()

        yes_btn = tk.Button(btn_frame, text=yes_text, command=on_yes, width=12,
                            bg='#2e8b57', fg='white', font=('Helvetica', 11, 'bold'))
        yes_btn.pack(side=tk.LEFT, padx=8)
        no_btn = tk.Button(btn_frame, text=no_text, command=on_no, width=12,
                           bg='#b22222', fg='white', font=('Helvetica', 11, 'bold'))
        no_btn.pack(side=tk.LEFT, padx=8)
    else:
        def on_close():
            root.destroy()
        close_btn = tk.Button(btn_frame, text='Zatvori', command=on_close, width=12,
                              font=('Helvetica', 10))
        close_btn.pack()

    root.mainloop()
    return result['choice']


if not found_plate:
    print("Registracija nije prepoznata.")
    # show logs in GUI as well
    try:
        _show_logs_and_message('ALPR - Info', _gui_log_buffer, 'Registracija nije prepoznata.', yes_no=False, img=img)
    except Exception:
        pass
    exit()

# print("Prepoznata registracija:", found_plate)

if found_plate in db:
    action = "UKLONITI iz baze"
else:
    action = "DODATI u bazu"

# show GUI prompt and get user choice; fallback to terminal input if GUI fails
choice = None
try:
    msg = f"Prepoznata registracija: {found_plate}\nŽeliš li {action}?"
    choice = _show_logs_and_message('ALPR - Potvrda', _gui_log_buffer, msg, yes_no=True, img=img)
except Exception:
    choice = None

if choice is None:
    # fallback to terminal prompt
    choice = input(f"Želiš li {action}? (y/n): ").strip().lower()

if choice == 'y':
    if found_plate in db:
        db.remove(found_plate)
        print("Registracija uklonjena iz baze.")
    else:
        db.add(found_plate)
        print("Registracjia dodana u bazu.")
    save_db(db)
else:
    print("Nema promjena u bazi.")
