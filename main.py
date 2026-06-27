import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
import os, csv, hashlib, threading, datetime, time, math
import numpy as np

# ── Safe imports ──────────────────────────────────────────────────────────────
def _missing(lib, cmd):
    import sys
    root = tk.Tk(); root.withdraw()
    messagebox.showerror("Missing Library", f"{lib} not found.\n\nRun:\n  {cmd}")
    sys.exit(1)

try:    import cv2
except: _missing("OpenCV", "pip install opencv-python opencv-contrib-python")

try:    from PIL import Image
except: _missing("Pillow", "pip install pillow")

try:    import pandas as pd
except: _missing("Pandas", "pip install pandas")

if not hasattr(cv2, 'face'):
    _missing("opencv-contrib-python", "pip install opencv-contrib-python")

# ══════════════════════════════ THEME ════════════════════════════════════════
# Base darks
BG        = "#070b14"
BG2       = "#0b1120"
BG3       = "#0f1829"
CARD      = "#111e36"
BORDER    = "#1c2e50"

# Text
TEXT      = "#f0f4ff"
SUBTEXT   = "#7fa8d4"
MUTED     = "#3d5a80"

# Accents — one per section
A_BLUE    = "#3b9eff"   # Dashboard
A_PURPLE  = "#a855f7"   # Register
A_GREEN   = "#10d98a"   # Attendance
A_AMBER   = "#f59e0b"   # Records
A_RED     = "#f43f5e"   # Manage

# Tints (dark background behind each accent)
T_BLUE    = "#040e1f"
T_PURPLE  = "#0d0617"
T_GREEN   = "#020f09"
T_AMBER   = "#130c00"
T_RED     = "#130006"

GREEN     = "#10d98a"
RED       = "#f43f5e"
AMBER     = "#f59e0b"

# Fonts
F_TITLE  = ("Segoe UI", 22, "bold")
F_H1     = ("Segoe UI", 16, "bold")
F_H2     = ("Segoe UI", 13, "bold")
F_BODY   = ("Segoe UI", 11)
F_SMALL  = ("Segoe UI", 9)
F_CLOCK  = ("Consolas", 14, "bold")
F_BIG    = ("Segoe UI", 32, "bold")

# ══════════════════════════════ PATHS ════════════════════════════════════════
DIR_STUDENT  = "StudentDetails"
DIR_TRAIN    = "TrainingImage"
DIR_LABEL    = "TrainingImageLabel"
DIR_ATTEND   = "Attendance"
FILE_CSV     = os.path.join(DIR_STUDENT, "StudentDetails.csv")
FILE_MODEL   = os.path.join(DIR_LABEL,   "model.yml")
FILE_PSW     = os.path.join(DIR_LABEL,   "psd.txt")
CASCADE_FILE = "haarcascade_frontalface_default.xml"

# ══════════════════════════════ HELPERS ══════════════════════════════════════
def mkdir(p):   os.makedirs(p, exist_ok=True)
def hp(p):      return hashlib.sha256(p.encode()).hexdigest()
def load_pw():  return open(FILE_PSW).read().strip() if os.path.isfile(FILE_PSW) else None
def save_pw(p): mkdir(DIR_LABEL); open(FILE_PSW,"w").write(hp(p))
def today():    return datetime.datetime.now().strftime("%d-%m-%Y")
def nowt():     return datetime.datetime.now().strftime("%H:%M:%S")

def get_students():
    if not os.path.isfile(FILE_CSV): return []
    with open(FILE_CSV, newline='') as f:
        return [r for r in csv.reader(f) if r and r[0]!="SERIAL" and len(r)>=3]

def count_students(): return len(get_students())

def cascade_ok():
    if not os.path.isfile(CASCADE_FILE):
        messagebox.showerror("File Missing",
            f"'{CASCADE_FILE}' not found!\n\n"
            "Download from:\nhttps://github.com/opencv/opencv/blob/master/"
            "data/haarcascades/haarcascade_frontalface_default.xml\n\n"
            "Save it in the same folder as main.py")
        return False
    return True

def open_camera():
    backends = [cv2.CAP_DSHOW] if os.name=="nt" else [cv2.CAP_ANY]
    for be in backends:
        for idx in range(4):
            c = cv2.VideoCapture(idx, be)
            if c.isOpened():
                ok, f = c.read()
                if ok and f is not None:
                    c.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    return c
                c.release()
    return None

def preprocess(roi, size=100):
    """Fast face normalisation — size 100 trains 4x faster than 150."""
    f = cv2.resize(roi, (size,size), interpolation=cv2.INTER_LINEAR)
    f = cv2.equalizeHist(f)
    return f

def augment(face):
    """3 augments — flip + 2 brightness. Fast but effective."""
    return [
        face,
        cv2.flip(face,1),
        cv2.convertScaleAbs(face, alpha=1.0, beta=30),
    ]

def hover(w, nb, hb, nf=TEXT, hf=TEXT):
    w.bind("<Enter>", lambda e: w.configure(bg=hb, fg=hf))
    w.bind("<Leave>", lambda e: w.configure(bg=nb, fg=nf))

def darken(c, a=20):
    try:
        r=max(0,int(c[1:3],16)-a); g=max(0,int(c[3:5],16)-a); b=max(0,int(c[5:7],16)-a)
        return f"#{r:02x}{g:02x}{b:02x}"
    except: return c

def lighten(c, a=30):
    try:
        r=min(255,int(c[1:3],16)+a); g=min(255,int(c[3:5],16)+a); b=min(255,int(c[5:7],16)+a)
        return f"#{r:02x}{g:02x}{b:02x}"
    except: return c

# ══════════════════════════════ ANIMATED CANVAS WIDGETS ══════════════════════
class PulseButton(tk.Canvas):
    """Canvas-based button with animated glow ring on hover."""
    def __init__(self, parent, text, command, color, bg=BG2,
                 width=200, height=44, **kw):
        super().__init__(parent, width=width, height=height,
                         bg=bg, highlightthickness=0, cursor="hand2")
        self.command = command
        self.color   = color
        self.bg      = bg
        self.w       = width
        self.h       = height
        self.txt     = text
        self._glow   = 0
        self._dir    = 1
        self._hovered= False
        self._draw()
        self.bind("<Enter>",    self._on_enter)
        self.bind("<Leave>",    self._on_leave)
        self.bind("<Button-1>", self._on_click)

    def _draw(self, glow=0):
        self.delete("all")
        w,h = self.w, self.h
        r   = h//2
        pad = max(2, int(glow*6))
        # Glow halo
        if glow > 0:
            for i in range(6, 0, -1):
                alpha_hex = format(int(glow * i * 18), '02x')
                try:
                    col = self.color[:7]
                    self.create_rounded_rect(pad-i, i, w-pad+i, h-i,
                                             radius=r, fill="", outline=col,
                                             width=1)
                except: pass
        # Main button body
        self.create_rounded_rect(pad, 4, w-pad, h-4,
                                 radius=r-4,
                                 fill=self.color if glow>0.3 else darken(self.color,20),
                                 outline=self.color, width=1)
        # Text
        self.create_text(w//2, h//2, text=self.txt,
                         fill=TEXT, font=("Segoe UI",11,"bold"))

    def create_rounded_rect(self, x1,y1,x2,y2, radius=10, **kw):
        pts = [x1+radius,y1, x2-radius,y1,
               x2,y1, x2,y1+radius,
               x2,y2-radius, x2,y2,
               x2-radius,y2, x1+radius,y2,
               x1,y2, x1,y2-radius,
               x1,y1+radius, x1,y1]
        return self.create_polygon(pts, smooth=True, **kw)

    def _on_enter(self, _):
        self._hovered = True
        self._animate()

    def _on_leave(self, _):
        self._hovered = False
        self._glow    = 0
        self._draw(0)

    def _animate(self):
        if not self._hovered: return
        self._glow = min(1.0, self._glow + 0.15)
        self._draw(self._glow)
        if self._glow < 1.0:
            self.after(20, self._animate)

    def _on_click(self, _):
        if self.command: self.command()

    def configure_state(self, state):
        """Enable/disable the button."""
        if state == "disabled":
            self._hovered = False
            self._draw(0)
            self.unbind("<Button-1>")
        else:
            self.bind("<Button-1>", self._on_click)


class GlowLabel(tk.Canvas):
    """Animated glowing stat card value."""
    def __init__(self, parent, textvariable, color, bg, size=32, **kw):
        super().__init__(parent, bg=bg, highlightthickness=0,
                         height=size+10, **kw)
        self.var   = textvariable
        self.color = color
        self.bg    = bg
        self.size  = size
        self._phase = 0
        self.var.trace_add("write", lambda *a: self._redraw())
        self.bind("<Configure>", lambda e: self._redraw())
        self._pulse()

    def _redraw(self):
        self.delete("all")
        w = self.winfo_width() or 120
        h = self.winfo_height() or self.size+10
        glow = 0.5 + 0.5*math.sin(self._phase)
        # Subtle glow behind text
        self.create_text(w//2+2, h//2+2, text=self.var.get(),
                         fill=darken(self.color, 60),
                         font=("Segoe UI", self.size, "bold"))
        self.create_text(w//2, h//2, text=self.var.get(),
                         fill=self.color,
                         font=("Segoe UI", self.size, "bold"))

    def _pulse(self):
        self._phase += 0.08
        self._redraw()
        self.after(50, self._pulse)


# ══════════════════════════════ MAIN APP ═════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("SmartFace Attendance System")
        self.geometry("1360x800")
        self.minsize(1100, 680)
        self.configure(bg=BG)
        self.resizable(True, True)
        self.attended_today = set()
        self._train_progress = 0

        self._apply_styles()
        self._build_sidebar()
        self._build_right()
        self._tick()
        self._refresh_stats()
        self._animate_sidebar()

    # ── Styles ───────────────────────────────────────────────────────────────
    def _apply_styles(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        configs = [
            ("D", T_BLUE,   A_BLUE),
            ("R", T_PURPLE, A_PURPLE),
            ("A", T_GREEN,  A_GREEN),
            ("C", T_AMBER,  A_AMBER),
            ("M", T_RED,    A_RED),
        ]
        for key, bg, acc in configs:
            nm = f"TV{key}.Treeview"
            s.configure(nm, background=bg, foreground=TEXT,
                        fieldbackground=bg, rowheight=34,
                        font=F_BODY, borderwidth=0)
            s.configure(f"{nm}.Heading",
                        background=BG3, foreground=acc,
                        font=("Segoe UI",10,"bold"), relief="flat")
            s.map(nm, background=[("selected",BG3)],
                      foreground=[("selected",acc)])

    # ── Clock ────────────────────────────────────────────────────────────────
    def _tick(self):
        if hasattr(self,"clock_lbl"):
            self.clock_lbl.configure(text=time.strftime("%H:%M:%S"))
        self.after(1000, self._tick)

    # ── Sidebar glow animation ────────────────────────────────────────────────
    def _animate_sidebar(self):
        if hasattr(self,"_sb_phase"):
            self._sb_phase += 0.05
        else:
            self._sb_phase = 0
        if hasattr(self,"logo_canvas"):
            self._draw_logo()
        self.after(50, self._animate_sidebar)

    def _draw_logo(self):
        c = self.logo_canvas
        c.delete("all")
        w,h = 220, 90
        phase = self._sb_phase
        # Animated ring
        cx,cy,r = w//2, 38, 22
        for i in range(12):
            angle = 2*math.pi*i/12 + phase
            x = cx + r*math.cos(angle)
            y = cy + r*math.sin(angle)
            size = 3+2*abs(math.sin(angle+phase))
            alpha = int(128+127*math.sin(angle+phase))
            col = f"#{min(255,43+alpha//3):02x}{min(255,158+alpha//5):02x}ff"
            c.create_oval(x-size,y-size,x+size,y+size, fill=col, outline="")
        # Center icon
        c.create_text(cx, cy, text="◈", fill=A_BLUE,
                      font=("Segoe UI",20,"bold"))
        c.create_text(cx, 70, text="SmartFace Attendance System",
                      fill=TEXT, font=("Segoe UI",11,"bold"))

    # ══════════════════════ SIDEBAR ══════════════════════════════════════════
    def _build_sidebar(self):
        sb = tk.Frame(self, bg=BG2, width=230)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)

        # Animated logo
        self.logo_canvas = tk.Canvas(sb, width=230, height=90,
                                     bg=BG2, highlightthickness=0)
        self.logo_canvas.pack(pady=(10,0))

        # Divider
        tk.Canvas(sb, height=1, bg=BORDER,
                  highlightthickness=0).pack(fill="x", padx=16, pady=6)

        # Nav items
        self.nav_btns = {}
        nav = [
            ("dashboard",  "  ⊞  Dashboard",        A_BLUE,   T_BLUE),
            ("register",   "  ✦  Register Student",  A_PURPLE, T_PURPLE),
            ("attendance", "  ◉  Take Attendance",   A_GREEN,  T_GREEN),
            ("records",    "  ≡  Records",            A_AMBER,  T_AMBER),
            ("manage",     "  ✎  Manage Students",    A_RED,    T_RED),
        ]
        for key, label, acc, tint in nav:
            btn = tk.Button(sb, text=label, anchor="w",
                            fg=SUBTEXT, bg=BG2, font=F_BODY,
                            relief="flat", cursor="hand2",
                            padx=16, pady=12,
                            command=lambda k=key: self._nav(k))
            btn.pack(fill="x", pady=1)
            hover(btn, BG2, CARD, SUBTEXT, TEXT)
            self.nav_btns[key] = (btn, acc, tint)

        tk.Canvas(sb, height=1, bg=BORDER,
                  highlightthickness=0).pack(fill="x", padx=16, pady=8)

        # Bottom buttons
        chg = tk.Button(sb, text="  ⚙  Change Password", anchor="w",
                        fg=MUTED, bg=BG2, font=F_SMALL, relief="flat",
                        cursor="hand2", padx=16, pady=8,
                        command=self._change_pass)
        chg.pack(fill="x")
        hover(chg, BG2, CARD, MUTED, TEXT)

        qt = tk.Button(sb, text="  ✕  Quit", anchor="w",
                       fg=RED, bg=BG2, font=F_SMALL, relief="flat",
                       cursor="hand2", padx=16, pady=8,
                       command=self.destroy)
        qt.pack(fill="x", side="bottom", pady=10)
        hover(qt, BG2, CARD, RED, RED)

    def _nav(self, key):
        for k,(b,acc,tint) in self.nav_btns.items():
            b.configure(fg=SUBTEXT, bg=BG2)
        b, acc, tint = self.nav_btns[key]
        b.configure(fg=acc, bg=darken(BG2, -8))

        for k,f in self.pages.items(): f.pack_forget()
        self.pages[key].pack(fill="both", expand=True)

        names = {"dashboard":"Dashboard","register":"Register Student",
                 "attendance":"Take Attendance","records":"Records",
                 "manage":"Manage Students"}
        self.page_title.configure(text=names[key], fg=acc)

        if key=="dashboard":  self._refresh_stats()
        if key=="manage":     self._load_manage()
        if key=="register":   self._load_reg_list()

    # ══════════════════════ RIGHT SIDE ═══════════════════════════════════════
    def _build_right(self):
        right = tk.Frame(self, bg=BG)
        right.pack(side="right", fill="both", expand=True)

        # Top bar
        bar = tk.Frame(right, bg=BG2, height=56)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        # Left stripe accent
        tk.Frame(bar, bg=A_BLUE, width=3).pack(side="left", fill="y")

        self.page_title = tk.Label(bar, text="Dashboard",
                                   fg=A_BLUE, bg=BG2, font=F_H1)
        self.page_title.pack(side="left", padx=20)

        self.clock_lbl = tk.Label(bar, text="", fg=GREEN, bg=BG2, font=F_CLOCK)
        self.clock_lbl.pack(side="right", padx=16)

        tk.Label(bar,
                 text=datetime.datetime.now().strftime("%A, %d %B %Y"),
                 fg=MUTED, bg=BG2, font=F_SMALL).pack(side="right", padx=6)

        # Pages
        content = tk.Frame(right, bg=BG)
        content.pack(fill="both", expand=True)
        self.pages = {
            "dashboard":  self._pg_dashboard(content),
            "register":   self._pg_register(content),
            "attendance": self._pg_attendance(content),
            "records":    self._pg_records(content),
            "manage":     self._pg_manage(content),
        }
        self._nav("dashboard")

    # ── Shared widgets ────────────────────────────────────────────────────────
    def _card(self, parent, bg=CARD, accent=BORDER, pady=0, padx=0):
        f = tk.Frame(parent, bg=bg,
                     highlightbackground=accent, highlightthickness=1)
        if pady or padx:
            f.pack(fill="x", padx=padx, pady=pady)
        return f

    def _mk_btn(self, parent, text, cmd, color, side="left", px=0):
        b = PulseButton(parent, text, cmd, color, bg=parent["bg"],
                        width=190, height=42)
        b.pack(side=side, padx=(0,px) if side=="left" else px)
        return b

    def _tv(self, parent, style, cols, bg):
        """Create a Treeview with scrollbar."""
        f = tk.Frame(parent, bg=bg)
        f.pack(fill="both", expand=True, padx=12, pady=8)
        tv = ttk.Treeview(f, style=style, columns=[c[0] for c in cols],
                          show="headings")
        for cid, w, t in cols:
            tv.column(cid, width=w, anchor="center")
            tv.heading(cid, text=t)
        tv.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(f, orient="vertical", command=tv.yview)
        sb.pack(side="right", fill="y")
        tv.configure(yscrollcommand=sb.set)
        return tv

    def _section_header(self, parent, title, acc, bg, subtitle=""):
        tk.Frame(parent, bg=acc, height=3).pack(fill="x")
        h = tk.Frame(parent, bg=bg, pady=14, padx=18)
        h.pack(fill="x")
        tk.Label(h, text=title, fg=acc, bg=bg, font=F_H1).pack(anchor="w")
        if subtitle:
            tk.Label(h, text=subtitle, fg=MUTED, bg=bg,
                     font=F_SMALL, wraplength=700, justify="left"
                     ).pack(anchor="w", pady=(2,0))
        return h

    # ══════════════════════ DASHBOARD ════════════════════════════════════════
    def _pg_dashboard(self, parent):
        pg = tk.Frame(parent, bg=BG)

        # ── Stat cards ──────────────────────────────────────────────────────
        row = tk.Frame(pg, bg=BG)
        row.pack(fill="x", padx=20, pady=(18,10))

        self.sv = {}
        cards = [
            ("total",  "Registered",    "0",  A_BLUE,   T_BLUE),
            ("present","Present Today", "0",  A_GREEN,  T_GREEN),
            ("absent", "Absent Today",  "0",  A_RED,    T_RED),
            ("rate",   "Rate",          "0%", A_AMBER,  T_AMBER),
        ]
        for key, label, val, acc, tint in cards:
            var = tk.StringVar(value=val)
            self.sv[key] = var
            c = tk.Frame(row, bg=tint,
                         highlightbackground=acc, highlightthickness=1)
            c.pack(side="left", fill="both", expand=True, padx=5)
            tk.Frame(c, bg=acc, height=2).pack(fill="x")
            inner = tk.Frame(c, bg=tint, padx=18, pady=14)
            inner.pack(fill="both", expand=True)
            tk.Label(inner, text=label, fg=MUTED, bg=tint,
                     font=F_SMALL).pack(anchor="w")
            GlowLabel(inner, var, acc, tint, size=30
                      ).pack(anchor="w", fill="x")

        # ── Today log ───────────────────────────────────────────────────────
        bot = tk.Frame(pg, bg=BG)
        bot.pack(fill="both", expand=True, padx=20, pady=(0,16))

        lf = tk.Frame(bot, bg=T_BLUE,
                      highlightbackground=A_BLUE, highlightthickness=1)
        lf.pack(fill="both", expand=True)
        tk.Frame(lf, bg=A_BLUE, height=2).pack(fill="x")
        tk.Label(lf, text="Today's Attendance Log",
                 fg=A_BLUE, bg=T_BLUE, font=F_H2
                 ).pack(anchor="w", padx=16, pady=(10,6))

        self.dash_tv = self._tv(lf, "TVD.Treeview",
            [("id",80,"ID"),("name",200,"Name"),
             ("time",120,"Time"),("status",110,"Status")], T_BLUE)
        self.dash_tv.tag_configure("ok", foreground=GREEN)
        return pg

    def _refresh_stats(self):
        total   = count_students()
        present = len(self.attended_today)
        absent  = max(0, total-present)
        rate    = f"{int(present/total*100)}%" if total else "0%"
        self.sv["total"].set(str(total))
        self.sv["present"].set(str(present))
        self.sv["absent"].set(str(absent))
        self.sv["rate"].set(rate)

    # ══════════════════════ REGISTER ═════════════════════════════════════════
    def _pg_register(self, parent):
        pg = tk.Frame(parent, bg=BG)

        # Header
        hc = tk.Frame(pg, bg=T_PURPLE,
                      highlightbackground=A_PURPLE, highlightthickness=1)
        hc.pack(fill="x", padx=20, pady=(18,0))
        h = self._section_header(hc, "Register New Student", A_PURPLE, T_PURPLE,
                                  "Enter student details then click Capture Face Images.")
        h.pack_forget()  # re-pack inside hc
        self._section_header(hc, "Register New Student", A_PURPLE, T_PURPLE,
                             "Enter student details then click Capture Face Images.")

        # Form card
        fc = tk.Frame(pg, bg=T_PURPLE,
                      highlightbackground=A_PURPLE, highlightthickness=1)
        fc.pack(fill="x", padx=20, pady=(2,0))
        form = tk.Frame(fc, bg=T_PURPLE, padx=24, pady=16)
        form.pack(fill="x")

        self.reg_id_var   = tk.StringVar()
        self.reg_name_var = tk.StringVar()
        for label, var in [("Student ID", self.reg_id_var),
                            ("Full Name",  self.reg_name_var)]:
            row = tk.Frame(form, bg=T_PURPLE)
            row.pack(fill="x", pady=5)
            tk.Label(row, text=label, fg=SUBTEXT, bg=T_PURPLE,
                     font=F_BODY, width=12, anchor="w").pack(side="left")
            tk.Entry(row, textvariable=var, width=30,
                     fg=TEXT, bg=BG3, insertbackground=A_PURPLE,
                     font=F_BODY, relief="flat", bd=6
                     ).pack(side="left", padx=(8,0))

        # Progress bar (plain — avoids Tcl style bugs)
        prog_row = tk.Frame(form, bg=T_PURPLE)
        prog_row.pack(fill="x", pady=(10,0))
        tk.Label(prog_row, text="Capture Progress", fg=MUTED, bg=T_PURPLE,
                 font=F_SMALL).pack(side="left")
        self.reg_prog_lbl = tk.Label(prog_row, text="0 / 50",
                                     fg=A_PURPLE, bg=T_PURPLE, font=F_SMALL)
        self.reg_prog_lbl.pack(side="right")

        self.reg_prog_var = tk.DoubleVar(value=0)
        self.reg_prog_bar = ttk.Progressbar(form, variable=self.reg_prog_var,
                                            maximum=50, length=600)
        self.reg_prog_bar.pack(fill="x", pady=(4,0))

        self.reg_status = tk.Label(form,
            text="Enter ID and Name, then click Capture Face Images.",
            fg=MUTED, bg=T_PURPLE, font=F_SMALL,
            wraplength=580, justify="left")
        self.reg_status.pack(anchor="w", pady=(8,0))

        # Buttons
        br = tk.Frame(form, bg=T_PURPLE)
        br.pack(anchor="w", pady=(14,0))
        self._mk_btn(br, "Capture Face Images", self._take_images, A_PURPLE, px=12)
        self._mk_btn(br, "Save & Train Model",  self._ask_train,   A_BLUE,   px=12)
        tk.Button(br, text="Clear", command=self._clear_reg,
                  fg=SUBTEXT, bg=BG3, font=F_SMALL, relief="flat",
                  cursor="hand2", padx=12, pady=6).pack(side="left")

        # Student list
        lc = tk.Frame(pg, bg=T_PURPLE,
                      highlightbackground=A_PURPLE, highlightthickness=1)
        lc.pack(fill="both", expand=True, padx=20, pady=(8,16))
        tk.Frame(lc, bg=A_PURPLE, height=2).pack(fill="x")
        tk.Label(lc, text="Registered Students", fg=A_PURPLE, bg=T_PURPLE,
                 font=F_H2).pack(anchor="w", padx=16, pady=(10,4))

        self.reg_tv = self._tv(lc, "TVR.Treeview",
            [("serial",60,"#"),("id",110,"ID"),("name",300,"Name")], T_PURPLE)
        return pg

    def _clear_reg(self):
        self.reg_id_var.set(""); self.reg_name_var.set("")
        self.reg_prog_var.set(0); self.reg_prog_lbl.configure(text="0 / 50")
        self.reg_status.configure(text="Enter ID and Name, then click Capture.", fg=MUTED)

    def _load_reg_list(self):
        for r in self.reg_tv.get_children(): self.reg_tv.delete(r)
        for s in get_students():
            self.reg_tv.insert("","end", values=(s[0],s[1],s[2]))

    def _take_images(self):
        if not cascade_ok(): return
        sid  = self.reg_id_var.get().strip()
        name = self.reg_name_var.get().strip()
        if not sid:
            self.reg_status.configure(text="Enter a Student ID.", fg=RED); return
        if not name or not all(c.isalpha() or c==' ' for c in name):
            self.reg_status.configure(text="Name must contain letters only.", fg=RED); return

        self.reg_status.configure(text=f"Camera opening for {name}...", fg=AMBER)
        self.reg_prog_var.set(0)
        TARGET = 50   # 50 captures × 3 augments = 150 images — fast & accurate

        def run():
            mkdir(DIR_STUDENT); mkdir(DIR_TRAIN)
            serial = len(get_students()) + 1
            write_hdr = not os.path.isfile(FILE_CSV)
            with open(FILE_CSV,"a",newline="") as f:
                w = csv.writer(f)
                if write_hdr: w.writerow(["SERIAL","ID","NAME"])
                w.writerow([serial, sid, name])

            cam = open_camera()
            if cam is None:
                self.reg_status.configure(
                    text="Camera not found! Connect webcam and try again.", fg=RED)
                return

            det = cv2.CascadeClassifier(CASCADE_FILE)
            raw = 0
            while raw < TARGET:
                ok, frame = cam.read()
                if not ok: break
                gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                geq   = cv2.equalizeHist(gray)
                faces = det.detectMultiScale(geq, 1.1, 5, minSize=(60,60))
                if not len(faces):
                    faces = det.detectMultiScale(geq, 1.05, 4, minSize=(40,40))

                for (x,y,w,h) in faces[:1]:
                    raw += 1
                    roi  = gray[y:y+h, x:x+w]
                    proc = preprocess(roi)          # 100×100
                    for i, aug in enumerate(augment(proc)):
                        cv2.imwrite(
                            os.path.join(DIR_TRAIN, f"{serial}_{sid}_{raw}_{i}.jpg"),
                            aug)
                    cv2.rectangle(frame,(x,y),(x+w,y+h),(168,85,247),2)
                    cv2.putText(frame,f"Captured {raw}/{TARGET}",
                                (10,32),cv2.FONT_HERSHEY_SIMPLEX,0.85,(168,85,247),2)
                    self.reg_prog_var.set(raw)
                    self.reg_prog_lbl.configure(text=f"{raw} / {TARGET}")

                cv2.imshow("Capturing Face — Press Q to stop", frame)
                if cv2.waitKey(60) & 0xFF == ord('q'): break

            cam.release(); cv2.destroyAllWindows()
            imgs = raw * 3
            self.reg_status.configure(
                text=f"Done! {raw} captures → {imgs} images for '{name}'. "
                     f"Click Save & Train Model.", fg=GREEN)
            self.reg_prog_var.set(TARGET)
            self._load_reg_list(); self._refresh_stats()

        threading.Thread(target=run, daemon=True).start()

    def _ask_train(self):
        mkdir(DIR_LABEL)
        stored = load_pw()
        if stored is None:
            pw = simpledialog.askstring("Set Password",
                "First time setup.\nCreate an admin password:", show="*", parent=self)
            if pw: save_pw(pw); messagebox.showinfo("Done","Password set!",parent=self)
            return
        pw = simpledialog.askstring("Password","Admin password:",show="*",parent=self)
        if pw is None: return
        if hp(pw)==stored: self._train()
        else: messagebox.showerror("Wrong","Incorrect password.",parent=self)

    def _train(self):
        self.reg_status.configure(text="Training model...", fg=AMBER)

        def run():
            # ── Collect all jpg paths ───────────────────────────────────────
            if not os.path.isdir(DIR_TRAIN):
                self.reg_status.configure(text="No training images found.", fg=RED)
                return
            paths = [os.path.join(DIR_TRAIN,f)
                     for f in os.listdir(DIR_TRAIN) if f.endswith(".jpg")]
            if not paths:
                self.reg_status.configure(text="No images. Capture first.", fg=RED)
                return

            faces, ids = [], []
            for p in paths:
                try:
                    # Fast load: PIL → numpy, already 100×100 grayscale
                    arr = np.array(Image.open(p).convert("L"), "uint8")
                    if arr.shape != (100,100):
                        arr = cv2.resize(arr,(100,100))
                    arr = cv2.equalizeHist(arr)
                    faces.append(arr)
                    ids.append(int(os.path.basename(p).split("_")[0]))
                except: continue

            if not faces:
                self.reg_status.configure(text="Could not read images.", fg=RED)
                return

            # ── Train LBPH with fast settings (smaller grid = faster) ───────
            rec = cv2.face.LBPHFaceRecognizer_create(
                radius=1, neighbors=8, grid_x=6, grid_y=6)
            rec.train(faces, np.array(ids))
            mkdir(DIR_LABEL)
            rec.save(FILE_MODEL)

            n = len(set(ids))
            self.reg_status.configure(
                text=f"Model trained! {n} student(s), {len(faces)} images. Ready to use.",
                fg=GREEN)

        threading.Thread(target=run, daemon=True).start()

    # ══════════════════════ ATTENDANCE ═══════════════════════════════════════
    def _pg_attendance(self, parent):
        pg = tk.Frame(parent, bg=BG)

        # Control
        hc = tk.Frame(pg, bg=T_GREEN,
                      highlightbackground=A_GREEN, highlightthickness=1)
        hc.pack(fill="x", padx=20, pady=(18,0))
        self._section_header(hc, "Take Attendance", A_GREEN, T_GREEN,
                             "Click the button below, face the camera. "
                             "Camera closes automatically after recognition.")

        btn_row = tk.Frame(hc, bg=T_GREEN, padx=18, pady=8)
        btn_row.pack(fill="x")
        btn_row.pack_configure(pady=(0,14))

        self.att_pulse_btn = PulseButton(btn_row,
            "  ▶  Take Attendance", self._take_attendance, A_GREEN,
            bg=T_GREEN, width=220, height=46)
        self.att_pulse_btn.pack(anchor="w")

        self.att_status = tk.Label(hc,
            text="Ready. Click Take Attendance to begin.",
            fg=MUTED, bg=T_GREEN, font=F_SMALL)
        self.att_status.pack(anchor="w", padx=18, pady=(0,14))

        # Result card
        rc = tk.Frame(pg, bg=T_GREEN,
                      highlightbackground=A_GREEN, highlightthickness=1)
        rc.pack(fill="x", padx=20, pady=(6,0))
        tk.Frame(rc, bg=A_GREEN, height=2).pack(fill="x")
        ri = tk.Frame(rc, bg=T_GREEN, padx=18, pady=14)
        ri.pack(fill="x")
        tk.Label(ri, text="Last Result", fg=A_GREEN, bg=T_GREEN,
                 font=F_H2).pack(anchor="w")
        self.att_name = tk.Label(ri, text="---", fg=TEXT, bg=T_GREEN,
                                 font=("Segoe UI",24,"bold"))
        self.att_name.pack(anchor="w", pady=(4,0))
        self.att_detail = tk.Label(ri, text="No attendance taken yet.",
                                   fg=MUTED, bg=T_GREEN, font=F_SMALL)
        self.att_detail.pack(anchor="w")

        # Log
        lc = tk.Frame(pg, bg=T_GREEN,
                      highlightbackground=A_GREEN, highlightthickness=1)
        lc.pack(fill="both", expand=True, padx=20, pady=(6,16))
        tk.Frame(lc, bg=A_GREEN, height=2).pack(fill="x")
        hdr = tk.Frame(lc, bg=T_GREEN, pady=10, padx=16)
        hdr.pack(fill="x")
        tk.Label(hdr, text="Attendance Log (Today)",
                 fg=A_GREEN, bg=T_GREEN, font=F_H2).pack(side="left")
        self.att_count = tk.Label(hdr, text="0 marked",
                                  fg=GREEN, bg=T_GREEN, font=F_BODY)
        self.att_count.pack(side="right")

        self.att_tv = self._tv(lc, "TVA.Treeview",
            [("id",80,"ID"),("name",200,"Name"),
             ("date",120,"Date"),("time",110,"Time"),("status",100,"Status")], T_GREEN)
        self.att_tv.tag_configure("ok", foreground=GREEN)
        return pg

    def _take_attendance(self):
        if not cascade_ok(): return
        if not os.path.isfile(FILE_MODEL):
            messagebox.showwarning("No Model",
                "Train the model first.\n"
                "Go to Register Student → Save & Train Model.", parent=self)
            return
        if not os.path.isfile(FILE_CSV):
            messagebox.showwarning("No Students",
                "No students registered yet.", parent=self)
            return
        self.att_pulse_btn.configure_state("disabled")
        self.att_status.configure(text="Opening camera...", fg=AMBER)
        threading.Thread(target=self._run_att, daemon=True).start()

    def _run_att(self):
        try:
            rec = cv2.face.LBPHFaceRecognizer_create()
            rec.read(FILE_MODEL)
        except Exception as e:
            self.after(0, lambda: [
                messagebox.showerror("Model Error",
                    f"Could not load model:\n{e}\n\n"
                    "Delete the TrainingImageLabel folder and retrain.", parent=self),
                self.att_pulse_btn.configure_state("normal"),
                self.att_status.configure(text="Model load failed.", fg=RED)])
            return

        cascade  = cv2.CascadeClassifier(CASCADE_FILE)
        students = get_students()
        cam      = open_camera()

        if cam is None:
            self.after(0, lambda: [
                messagebox.showerror("Camera Error",
                    "Could not open camera.\n\n"
                    "1. Check webcam is connected\n"
                    "2. Close other apps using it\n"
                    "3. Allow camera permission", parent=self),
                self.att_pulse_btn.configure_state("normal"),
                self.att_status.configure(text="Camera not found.", fg=RED)])
            return

        self.after(0, lambda: self.att_status.configure(
            text="Camera open — look at the camera...", fg=GREEN))

        THRESHOLD = 75
        font      = cv2.FONT_HERSHEY_SIMPLEX
        found     = False
        m_name = m_id = None
        no_face = 0

        try:
            while not found:
                ok, frame = cam.read()
                if not ok or frame is None: break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                geq  = cv2.equalizeHist(gray)
                faces = cascade.detectMultiScale(geq, 1.1, 5, minSize=(60,60))
                if not len(faces):
                    faces = cascade.detectMultiScale(geq, 1.05, 4, minSize=(40,40))
                    no_face += 1
                else:
                    no_face = 0

                hint = "Move closer / improve lighting" if no_face>40 else "Press Q to cancel"
                cv2.putText(frame, hint, (10,28), font, 0.6, (140,140,140), 1)

                for (x,y,w,h) in faces:
                    roi  = preprocess(gray[y:y+h, x:x+w])   # 100×100
                    try:    serial_pred, conf = rec.predict(roi)
                    except: continue

                    if conf < THRESHOLD:
                        matched = next((s for s in students
                                        if int(s[0])==serial_pred), None)
                        if matched is None:
                            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,60,90),2)
                            cv2.putText(frame,"Unknown",(x,y-10),font,0.7,(255,60,90),2)
                            continue

                        m_name = matched[2]; m_id = matched[1]
                        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,220,140),3)
                        cv2.putText(frame,f"MATCHED: {m_name}",
                                    (x,y-12),font,0.85,(0,220,140),2)
                        cv2.putText(frame,"Attendance Marked!",
                                    (10,frame.shape[0]-14),font,0.8,(0,220,140),2)
                        cv2.imshow("Face Attendance", frame)
                        cv2.waitKey(1200)
                        found = True

                        # Save
                        mkdir(DIR_ATTEND)
                        af = os.path.join(DIR_ATTEND, f"Attendance_{today()}.csv")
                        wh = not os.path.isfile(af)
                        with open(af,"a",newline="") as f2:
                            w2 = csv.writer(f2)
                            if wh: w2.writerow(["ID","NAME","DATE","TIME"])
                            w2.writerow([m_id, m_name, today(), nowt()])
                        self.attended_today.add(m_id)
                        self.after(0, self._log_att, m_id, m_name, today(), nowt())
                        break
                    else:
                        cv2.rectangle(frame,(x,y),(x+w,y+h),(255,200,0),2)
                        cv2.putText(frame,f"Scanning [{int(conf)}]",
                                    (x,y-10),font,0.65,(255,200,0),2)

                if not found:
                    cv2.imshow("Face Attendance", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'): break

        except Exception as e:
            self.after(0, lambda err=e: messagebox.showerror(
                "Error", f"Recognition error:\n{err}", parent=self))
        finally:
            cam.release(); cv2.destroyAllWindows()

        if found:
            self.after(0, lambda n=m_name, i=m_id: [
                self.att_name.configure(text=n, fg=GREEN),
                self.att_detail.configure(
                    text=f"ID: {i}   |   Date: {today()}   |   Time: {nowt()}   |   Marked ✓",
                    fg=SUBTEXT),
                self.att_status.configure(
                    text=f"✓ Marked for {n}. Click again for next student.", fg=GREEN),
                self.att_pulse_btn.configure_state("normal"),
                self._refresh_stats()])
        else:
            self.after(0, lambda: [
                self.att_name.configure(text="Not Recognised", fg=RED),
                self.att_detail.configure(
                    text="Face not matched. Try again or re-register student.", fg=MUTED),
                self.att_status.configure(text="No match. Click to retry.", fg=AMBER),
                self.att_pulse_btn.configure_state("normal")])

    def _log_att(self, sid, name, date, t):
        self.att_tv.insert("",0,values=(sid,name,date,t,"Present"),tags=("ok",))
        self.dash_tv.insert("",0,values=(sid,name,t,"Present"),tags=("ok",))
        n = len(self.att_tv.get_children())
        self.att_count.configure(text=f"{n} marked")
        self._refresh_stats()

    # ══════════════════════ RECORDS ══════════════════════════════════════════
    def _pg_records(self, parent):
        pg = tk.Frame(parent, bg=BG)

        hc = tk.Frame(pg, bg=T_AMBER,
                      highlightbackground=A_AMBER, highlightthickness=1)
        hc.pack(fill="x", padx=20, pady=(18,0))
        h = self._section_header(hc, "Attendance Records", A_AMBER, T_AMBER)
        self._mk_btn(h, "Load Today's Records", self._load_records, A_AMBER)

        tc = tk.Frame(pg, bg=T_AMBER,
                      highlightbackground=A_AMBER, highlightthickness=1)
        tc.pack(fill="both", expand=True, padx=20, pady=(6,16))
        tk.Frame(tc, bg=A_AMBER, height=2).pack(fill="x")

        self.rec_tv = self._tv(tc, "TVC.Treeview",
            [("id",90,"ID"),("name",220,"Name"),
             ("date",150,"Date"),("time",130,"Time")], T_AMBER)
        return pg

    def _load_records(self):
        for r in self.rec_tv.get_children(): self.rec_tv.delete(r)
        af = os.path.join(DIR_ATTEND, f"Attendance_{today()}.csv")
        if not os.path.isfile(af):
            messagebox.showinfo("No Records","No attendance file for today.",parent=self)
            return
        with open(af, newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            if len(row)>=4:
                self.rec_tv.insert("","end",values=tuple(row[:4]))

    # ══════════════════════ MANAGE ═══════════════════════════════════════════
    def _pg_manage(self, parent):
        pg = tk.Frame(parent, bg=BG)

        hc = tk.Frame(pg, bg=T_RED,
                      highlightbackground=A_RED, highlightthickness=1)
        hc.pack(fill="x", padx=20, pady=(18,0))
        h = self._section_header(hc, "Manage Students", A_RED, T_RED,
                                  "Select a student and delete to remove their record and training images.")

        br = tk.Frame(h, bg=T_RED)
        br.pack(anchor="w", pady=(8,4))
        self._mk_btn(br, "Refresh",         self._load_manage,      A_RED,    px=10)
        self._mk_btn(br, "Delete Selected", self._delete_student,   RED,      px=10)
        self._mk_btn(br, "Retrain Model",   self._ask_train,        A_BLUE,   px=0)

        self.mng_status = tk.Label(h, text="Select a row to delete.",
                                   fg=MUTED, bg=T_RED, font=F_SMALL)
        self.mng_status.pack(anchor="w", pady=(8,0))

        # Search
        sf = tk.Frame(h, bg=T_RED)
        sf.pack(anchor="w", pady=(8,4))
        tk.Label(sf, text="Search:", fg=MUTED, bg=T_RED,
                 font=F_SMALL).pack(side="left", padx=(0,6))
        self.mng_q = tk.Entry(sf, width=28, fg=TEXT, bg=BG3,
                              insertbackground=A_RED, font=F_BODY,
                              relief="flat", bd=5)
        self.mng_q.pack(side="left")
        self.mng_q.bind("<KeyRelease>", lambda e: self._filter_manage())

        # Table
        tc = tk.Frame(pg, bg=T_RED,
                      highlightbackground=A_RED, highlightthickness=1)
        tc.pack(fill="both", expand=True, padx=20, pady=(6,8))
        tk.Frame(tc, bg=A_RED, height=2).pack(fill="x")

        self.mng_tv = self._tv(tc, "TVM.Treeview",
            [("serial",70,"#"),("id",130,"ID"),
             ("name",280,"Name"),("imgs",150,"Images")], T_RED)
        self.mng_tv.configure(selectmode="browse")
        self.mng_tv.tag_configure("alt", background="#200008")
        self.mng_tv.bind("<<TreeviewSelect>>", self._on_mng_sel)

        # Detail strip
        dp = tk.Frame(pg, bg=T_RED,
                      highlightbackground=A_RED, highlightthickness=1)
        dp.pack(fill="x", padx=20, pady=(0,14))
        tk.Frame(dp, bg=A_RED, height=1).pack(fill="x")
        self.mng_detail = tk.Label(dp,
            text="No student selected. Click a row above.",
            fg=MUTED, bg=T_RED, font=F_BODY, pady=10)
        self.mng_detail.pack(anchor="w", padx=16)
        return pg

    def _load_manage(self):
        for r in self.mng_tv.get_children(): self.mng_tv.delete(r)
        for i, s in enumerate(get_students()):
            imgs = 0
            if os.path.isdir(DIR_TRAIN):
                imgs = len([f for f in os.listdir(DIR_TRAIN)
                            if f.startswith(f"{s[0]}_")])
            tag = "" if i%2==0 else "alt"
            self.mng_tv.insert("","end",
                values=(s[0],s[1],s[2],f"{imgs} images"), tags=(tag,))
        self.mng_status.configure(
            text=f"{count_students()} student(s) registered.", fg=MUTED)

    def _filter_manage(self):
        q = self.mng_q.get().strip().lower()
        for r in self.mng_tv.get_children(): self.mng_tv.delete(r)
        for i, s in enumerate(get_students()):
            if q and q not in s[2].lower() and q not in s[1].lower(): continue
            imgs = 0
            if os.path.isdir(DIR_TRAIN):
                imgs = len([f for f in os.listdir(DIR_TRAIN)
                            if f.startswith(f"{s[0]}_")])
            self.mng_tv.insert("","end",
                values=(s[0],s[1],s[2],f"{imgs} images"))

    def _on_mng_sel(self, _):
        sel = self.mng_tv.selection()
        if not sel: return
        v = self.mng_tv.item(sel[0],"values")
        if len(v)>=4:
            self.mng_detail.configure(
                text=f"Selected  →  #{v[0]}   ID: {v[1]}   Name: {v[2]}   {v[3]}",
                fg=A_RED)

    def _delete_student(self):
        sel = self.mng_tv.selection()
        if not sel:
            messagebox.showwarning("Nothing Selected",
                "Click a student row first.", parent=self); return
        v = self.mng_tv.item(sel[0],"values")
        serial, sid, name = str(v[0]), str(v[1]), str(v[2])
        if not messagebox.askyesno("Confirm Delete",
            f"Delete '{name}' (ID {sid})?\n\n"
            f"Removes CSV record and all training images.\n"
            f"Cannot be undone.", parent=self): return

        if os.path.isfile(FILE_CSV):
            with open(FILE_CSV, newline='') as f:
                rows = list(csv.reader(f))
            with open(FILE_CSV,"w",newline='') as f:
                csv.writer(f).writerows(
                    [r for r in rows if not (r and r[0]==serial)])

        deleted = 0
        if os.path.isdir(DIR_TRAIN):
            for fn in os.listdir(DIR_TRAIN):
                if fn.startswith(f"{serial}_"):
                    try: os.remove(os.path.join(DIR_TRAIN,fn)); deleted+=1
                    except: pass

        self._load_manage(); self._load_reg_list(); self._refresh_stats()
        self.mng_detail.configure(
            text=f"Deleted '{name}' — {deleted} images removed. Click Retrain Model.",
            fg=RED)
        self.mng_status.configure(text=f"'{name}' deleted.", fg=GREEN)

    # ══════════════════════ CHANGE PASSWORD ══════════════════════════════════
    def _change_pass(self):
        win = tk.Toplevel(self)
        win.title("Change Password")
        win.geometry("420x230")
        win.configure(bg=BG2)
        win.resizable(False,False)
        win.grab_set()

        tk.Frame(win, bg=A_BLUE, height=3).pack(fill="x")
        tk.Label(win, text="Change Admin Password",
                 fg=A_BLUE, bg=BG2, font=F_H2).pack(pady=(16,4))
        tk.Frame(win, bg=BORDER, height=1).pack(fill="x", padx=18)

        form = tk.Frame(win, bg=BG2, pady=10, padx=22)
        form.pack(fill="x")
        entries = {}
        for label, key in [("Old Password","old"),
                            ("New Password","new"),
                            ("Confirm New","confirm")]:
            row = tk.Frame(form, bg=BG2)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, fg=MUTED, bg=BG2, font=F_SMALL,
                     width=14, anchor="w").pack(side="left")
            e = tk.Entry(row, show="*", fg=TEXT, bg=BG3,
                         insertbackground=A_BLUE, font=F_BODY,
                         relief="flat", bd=5)
            e.pack(side="left", fill="x", expand=True)
            entries[key] = e

        def save():
            stored = load_pw()
            if stored and hp(entries["old"].get()) != stored:
                messagebox.showerror("Wrong","Old password incorrect.",parent=win); return
            if entries["new"].get() != entries["confirm"].get():
                messagebox.showerror("Mismatch","Passwords do not match.",parent=win); return
            save_pw(entries["new"].get())
            messagebox.showinfo("Done","Password changed!",parent=win)
            win.destroy()

        br = tk.Frame(win, bg=BG2)
        br.pack(pady=8)
        PulseButton(br,"Save",   save,       GREEN, bg=BG2, width=110,height=38).pack(side="left",padx=8)
        PulseButton(br,"Cancel", win.destroy, RED,  bg=BG2, width=110,height=38).pack(side="left",padx=8)


# ══════════════════════════════ ENTRY POINT ══════════════════════════════════
if __name__ == "__main__":
    App().mainloop()