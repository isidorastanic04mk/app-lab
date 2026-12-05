# -*- coding: utf-8 -*-
"""
Laboratorijske vježbe - senzori i mjerenja
Aplikacija za unos mjerenja i crtanje grafika (LVDT, tahogenerator, mjerne trake).
Pokretanje:  streamlit run app.py
"""

import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Laboratorijske vježbe", page_icon="📟", layout="wide")

# ----------------------------------------------------------------------------
# Izgled
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    h1, h2, h3 { letter-spacing: 0.5px; }
    h1 { border-bottom: 2px solid #22d3ee; padding-bottom: 0.3rem; }
    h3 { border-left: 4px solid #fbbf24; padding-left: 0.6rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #22d3ee55; }
    div[data-testid="stForm"] { border: 1px solid #22d3ee55; border-radius: 4px; }
    .stButton > button, .stDownloadButton > button { border-radius: 3px; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOT_BG = "#0b1620"
GRID = "#1f3a4a"
TEXT = "#d6e4ec"
COLORS = ["#22d3ee", "#fbbf24", "#a3e635", "#f472b6"]

# ----------------------------------------------------------------------------
# Definicija vježbi (podaci iz profesoričinih skripti služe kao primjeri)
# ----------------------------------------------------------------------------
POM = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000]


def _otpor(eid, title, note):
    return dict(
        id=eid, title=title, x=("Položaj otpornika", "1 = Rmin, 2 = Rsr, 3 = Rmax"),
        series=[("ref", "Na Ref1", "V"), ("mot", "Na motoru", "V")],
        degree=1, sens=(1, "V"), no_fit=True, note=note,
    )


def _vf(eid, title):
    return dict(
        id=eid, title=title, x=("Ulazni napon Vin", "V"),
        series=[("f", "Frekvencija (V→F)", "Hz"), ("Vout", "Izlazni napon (F→V)", "V")],
        degree=1, sens=(1, "V/V"), error_pair=("x", "Vout"),
        graphs=[
            dict(name="Vout = f(f)", x="f", y=["Vout"], sens=(1, "V/Hz")),
            dict(name="f = f(Vin)", x="x", y=["f"], sens=(1, "Hz/V")),
            dict(name="Vout = f(Vin)", x="x", y=["Vout"], sens=(1, "V/V")),
        ],
    )


EXPERIMENTS = {
    "LVDT": [
        dict(
            id="lvdt_sek",
            title="Naponi sekundara (Vout1, Vout2)",
            x=("Pomjeraj", "µm"),
            series=[("Vout1", "Vout1", "mV"), ("Vout2", "Vout2", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout1=[4240, 4320, 4400, 4480, 4600, 4680, 4760, 4840, 4920, 5040],
                Vout2=[5080, 5040, 4920, 4840, 4760, 4680, 4600, 4520, 4440, 4320],
            ),
        ),
        dict(
            id="lvdt_izl",
            title="Izlazni napon (Vout)",
            x=("Pomjeraj", "µm"),
            series=[("Vout", "Vout", "mV")],
            degree=3,
            sens=(1000, "mV/mm"),
            ranges=[(0, 5000), (5000, 9000)],
            example=dict(x=POM, Vout=[888, 752, 576, 416, 232, 104, 208, 344, 520, 704]),
        ),
        dict(
            id="lvdt_fd",
            title="LVDT sa faznim detektorom (Vout0, Vout180)",
            x=("Pomjeraj", "µm"),
            series=[("Vout0", "Vout0", "mV"), ("Vout180", "Vout180", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout0=[-280, -240, -180, -120, -50, -20, 50, 90, 150, 200],
                Vout180=[260, 220, 170, 110, 50, 0, -60, -120, -170, -220],
            ),
        ),
    ],
    "Enkoder i tahogenerator": [
        dict(
            id="tg_f",
            title="Frekvencija izlaznog signala u zavisnosti od brzine",
            x=("Brzina rotacije", "ob/min"),
            series=[("f", "Frekvencija", "Hz")],
            degree=2,
            sens=(1, "Hz/(ob/min)"),
            n_from_slope=True,
            example=dict(
                x=[0, 200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000],
                f=[0, 26, 53, 80, 106, 133, 160, 187, 213, 240, 267],
            ),
        ),
        dict(
            id="tg_u",
            title="Brzina rotacije u zavisnosti od ulaznog napona",
            x=("Ulazni napon", "mV"),
            series=[("f", "Frekvencija", "Hz")],
            degree=2,
            sens=(1000, "ob/min/V"),
            ranges=[(-5000, -2500), (2500, 5000)],
            param=("n — impulsa po obrtaju (brzina = 60·f / n)", 8),
            plot_label="Brzina",
            plot_unit="ob/min",
            transform=lambda y, p: 60.0 * y / p,
            note="Unosi se izmjerena frekvencija, a brzina se računa kao 60·f / n. U uputstvu (dio e) piše n = 16, "
                 "a u skriptama i tabeli 5 je n = 8: provjeri sa profesoricom i podesi n. Motor ima mrtvu zonu, "
                 "pa se fit radi odvojeno za negativne i pozitivne napone.",
            example=dict(
                x=list(range(-5000, 5001, 500)),
                f=[113, 76, 50, 30, 12] + [0] * 11 + [14, 30.4, 65.07, 82, 103.07],
            ),
        ),
        dict(
            id="tg_tg",
            title="Brzina rotacije u zavisnosti od napona tahogeneratora",
            x=("Napon tahogeneratora", "mV"),
            series=[("f", "Frekvencija", "Hz")],
            degree=2,
            sens=(1000, "ob/min/V"),
            ranges=[(-1820, 0), (0, 1660)],
            param=("n — impulsa po obrtaju (brzina = 60·f / n)", 8),
            plot_label="Brzina",
            plot_unit="ob/min",
            transform=lambda y, p: 60.0 * y / p,
            note="Unosi se izmjerena frekvencija, a brzina se računa kao 60·f / n (u skripti je n = 8, a u uputstvu za dio e piše 16: provjeri).",
            example=dict(
                x=[-1820, -1000, -330, -180, -40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 150, 550, 800, 1660],
                f=[113, 76, 50, 30, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 45, 65, 82, 103],
            ),
        ),
    ],
    "Mjerne trake": [
        dict(
            id="st_div",
            title="Razdjelnik napona sa jednom mjernom trakom",
            x=("Pomjeraj", "µm"),
            series=[("Vout1l", "Vout1l", "mV"), ("Vout1r", "Vout1r", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout1l=[0, 50, 90, 150, 210, 240, 300, 350, 410, 470],
                Vout1r=[0, 20, 90, 160, 220, 260, 310, 370, 430, 470],
            ),
        ),
        dict(
            id="st_m1",
            title="Most sa jednom mjernom trakom",
            x=("Pomjeraj", "µm"),
            series=[("Vout1l", "Vout1l", "mV"), ("Vout1r", "Vout1r", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout1l=[0, 40, 110, 150, 210, 250, 290, 350, 410, 470],
                Vout1r=[0, 30, 100, 160, 230, 260, 310, 370, 430, 470],
            ),
        ),
        dict(
            id="st_m2",
            title="Most sa dvije mjerne trake",
            x=("Pomjeraj", "µm"),
            series=[("Vout1l", "Vout1l", "mV"), ("Vout1r", "Vout1r", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout1l=[0, 80, 200, 310, 440, 520, 620, 740, 860, 990],
                Vout1r=[0, 80, 210, 340, 480, 540, 650, 780, 900, 990],
            ),
        ),
        dict(
            id="st_m4",
            title="Most sa četiri mjerne trake",
            x=("Pomjeraj", "µm"),
            series=[("Vout1l", "Vout1l", "mV"), ("Vout1r", "Vout1r", "mV")],
            degree=2,
            sens=(1000, "mV/mm"),
            example=dict(
                x=POM,
                Vout1l=[0, 160, 380, 590, 850, 990, 1190, 1420, 1670, 1920],
                Vout1r=[0, 140, 410, 650, 920, 1060, 1250, 1500, 1740, 1920],
            ),
        ),
    ],
    "Prenos podataka": [
        _otpor("pp_a", "(a) Konvencionalni prenos (Tabela 1)",
               "Napon na Ref1 i na motoru za tri položaja promjenljivog otpora. Gubitak = Na Ref1 − Na motoru."),
        _otpor("pp_b", "(b) Strujna petlja (Tabela 2)", "Isto mjerenje, ali preko naponsko-strujnog i strujno-naponskog konvertora."),
        dict(
            id="pp_struja", title="(b) Strujno-naponski konvertori (Tabela 3)",
            x=("Ulazni napon Vin", "V"),
            series=[("I", "Struja (V→I)", "mA"), ("Vout", "Izlazni napon (I→V)", "V")],
            degree=1, sens=(1, "V/V"), error_pair=("x", "Vout"),
            graphs=[
                dict(name="Vout = f(I)", x="I", y=["Vout"], sens=(1, "V/mA")),
                dict(name="I = f(Vin)", x="x", y=["I"], sens=(1, "mA/V")),
                dict(name="Vout = f(Vin)", x="x", y=["Vout"], sens=(1, "V/V")),
            ],
        ),
        _otpor("pp_c", "(c) Digitalni prenos (Tabela 4)", "Naponsko-frekventni i frekventno-naponski konvertor, tri položaja otpora."),
        _vf("pp_vf", "(c) Naponsko-frekventni konvertori (Tabela 5)"),
        _vf("pp_vlakno", "(d) Optičko vlakno (Tabela 6)"),
    ],
}

# ----------------------------------------------------------------------------
# Stanje (uneseni podaci čuvaju se dok je aplikacija otvorena)
# ----------------------------------------------------------------------------
# data = potvrđeni podaci, cur = trenutno stanje tabele (sa ručnim izmjenama),
# ver = brojač koji "resetuje" tabelu kad se podaci promijene spolja (dodavanje, CSV...)
for _k, _v in (("data", {e["id"]: [] for exps in EXPERIMENTS.values() for e in exps}), ("cur", {}), ("ver", {})):
    if _k not in st.session_state:
        st.session_state[_k] = _v


def get_rows(eid):
    cur = st.session_state.cur.get(eid)
    return cur if cur is not None else st.session_state.data[eid]


def set_rows(eid, rows):
    st.session_state.data[eid] = rows
    st.session_state.cur.pop(eid, None)
    st.session_state.ver[eid] = st.session_state.ver.get(eid, 0) + 1


def load_example(exp):
    ex = exp["example"]
    keys = [s[0] for s in exp["series"]]
    set_rows(exp["id"], [{"x": ex["x"][i], **{k: ex[k][i] for k in keys}} for i in range(len(ex["x"]))])


def delete_last(eid):
    rows = list(get_rows(eid))
    if rows:
        set_rows(eid, rows[:-1])


def clear_all(eid):
    set_rows(eid, [])


def display_names(exp):
    x_label, x_unit = exp["x"]
    return {"x": f"{x_label} [{x_unit}]", **{k: f"{l} [{u}]" for k, l, u in exp["series"]}}


def parse_csv(file, exp):
    """Učitava CSV (separator , ili ; ili tab, decimalni zarez ili tačka). Vraća listu redova."""
    raw = pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    names = display_names(exp)
    keys = list(names)  # ["x", serija1, serija2...]
    # 1) pokušaj po nazivima kolona (ili po prikazanim nazivima), 2) inače po redoslijedu
    lower = {c.strip().lower(): c for c in raw.columns}
    mapped = {}
    for k in keys:
        for cand in (k, names[k]):
            if cand.strip().lower() in lower:
                mapped[k] = lower[cand.strip().lower()]
                break
    if len(mapped) != len(keys):
        if raw.shape[1] < len(keys):
            raise ValueError(f"CSV ima {raw.shape[1]} kolona, a potrebno je {len(keys)}: {', '.join(names.values())}.")
        mapped = {k: raw.columns[i] for i, k in enumerate(keys)}
    out = pd.DataFrame({k: raw[mapped[k]] for k in keys})
    for k in keys:
        out[k] = pd.to_numeric(out[k].str.strip().str.replace(",", ".", regex=False), errors="coerce")
    bad = out.isna().any(axis=1).sum()
    out = out.dropna()
    if out.empty:
        raise ValueError("U CSV-u nema važećih numeričkih redova.")
    return out.to_dict("records"), int(bad)


# ----------------------------------------------------------------------------
# Analiza i crtanje
# ----------------------------------------------------------------------------
def fit_poly(x, y, deg):
    if len(x) <= deg or len(np.unique(x)) <= deg:
        return None
    return np.polyfit(x, y, deg)


def r_squared(y, yhat):
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    if ss_tot == 0:
        return float("nan")
    return 1 - np.sum((y - yhat) ** 2) / ss_tot


def col_info(exp):
    return {"x": exp["x"], **{k: (l, u) for k, l, u in exp["series"]}}


def default_graph(exp):
    return dict(x="x", y=[s[0] for s in exp["series"]], sens=exp["sens"])


def analyze(exp, df, degree, ranges, param, graph):
    """Za svaku veličinu (i opseg) radi polinomski fit i računa osjetljivost."""
    factor, _ = graph["sens"]
    info = col_info(exp)
    x_all = df[graph["x"]].to_numpy(float)
    rows, curves, points, warnings = [], [], [], []
    for i, key in enumerate(graph["y"]):
        label, unit = info[key]
        y_all = df[key].to_numpy(float)
        if "transform" in exp:
            y_all = exp["transform"](y_all, param)
            label, unit = exp["plot_label"], exp["plot_unit"]
        color = COLORS[i % len(COLORS)]
        points.append((x_all, y_all, label, color))
        if exp.get("no_fit"):
            o = np.argsort(x_all)
            curves.append((x_all[o], y_all[o], color))
            continue
        rngs = ranges if ranges else [(x_all.min(), x_all.max())]
        for lo, hi in rngs:
            m = (x_all >= lo) & (x_all <= hi)
            xm, ym = x_all[m], y_all[m]
            p = fit_poly(xm, ym, degree)
            tekst_opseg = f"{lo:g} … {hi:g}" if ranges else "cijeli opseg"
            if p is None:
                warnings.append(f"{label} ({tekst_opseg}): premalo različitih tačaka za polinom stepena {degree}.")
                continue
            xs = np.linspace(xm.min(), xm.max(), 300)
            curves.append((xs, np.poly1d(p)(xs), color))
            p_lin = np.polyfit(xm, ym, 1)
            rows.append(
                {
                    "Veličina": label,
                    "Opseg": tekst_opseg,
                    "Broj tačaka": int(m.sum()),
                    "Osjetljivost (član uz x)": round(float(p[-2] * factor), 4),
                    "Srednja osjetljivost (linearni fit)": round(float(p_lin[0] * factor), 4),
                    "R²": round(float(r_squared(ym, np.poly1d(p)(xm))), 5),
                }
            )
    y_unit = exp["plot_unit"] if "transform" in exp else info[graph["y"][0]][1]
    return rows, curves, points, warnings, dict(xinfo=info[graph["x"]], y_unit=y_unit)


def make_figure(exp, graph, points, curves, meta):
    x_label, x_unit = meta["xinfo"]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(PLOT_BG)
    for xs, ys, color in curves:
        ax.plot(xs, ys, color=color, linewidth=1.8, zorder=2)
    for x, y, label, color in points:
        ax.plot(x, y, "+", color=color, markersize=9, markeredgewidth=1.8, label=label, zorder=3)
    ax.set_xlabel(f"{x_label} [{x_unit}]", color=TEXT)
    ax.set_ylabel(f"{' i '.join(p[2] for p in points)} [{meta['y_unit']}]", color=TEXT)
    ax.set_title(exp["title"] + (f" — {graph['name']}" if exp.get("graphs") else ""), color=TEXT, fontsize=10)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.minorticks_on()
    ax.grid(True, which="minor", color=GRID, linewidth=0.3, alpha=0.6)
    ax.tick_params(colors=TEXT, which="both")
    for s in ax.spines.values():
        s.set_color("#22d3ee")
    leg = ax.legend(facecolor="#122430", edgecolor="#22d3ee", labelcolor=TEXT)
    leg.set_zorder(5)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Interfejs
# ----------------------------------------------------------------------------
st.sidebar.title("📟 Laboratorija")
vjezba = st.sidebar.radio("Vježba", list(EXPERIMENTS.keys()))
st.sidebar.caption("Unesi izmjerene vrijednosti, aplikacija crta grafik, fituje polinom i računa osjetljivost.")

st.title(f"Vježba: {vjezba}")
exps = EXPERIMENTS[vjezba]
naslovi = [e["title"] for e in exps]
exp = exps[naslovi.index(st.selectbox("Mjerenje", naslovi))]
eid = exp["id"]
if exp.get("note"):
    st.info(exp["note"])

col_in, col_out = st.columns([1, 1.4], gap="large")
names = display_names(exp)
inv = {v: k for k, v in names.items()}

# ---- Unos -------------------------------------------------------------------
with col_in:
    st.subheader("Unos mjerenja")
    x_label, x_unit = exp["x"]
    with st.form(f"forma_{eid}"):
        x_val = st.number_input(f"{x_label} [{x_unit}]", value=0.0, step=1.0, key=f"x_{eid}")
        vals = {
            key: st.number_input(f"{label} [{unit}]", value=0.0, step=1.0, key=f"{key}_{eid}")
            for key, label, unit in exp["series"]
        }
        if st.form_submit_button("➕ Dodaj mjerenje"):
            set_rows(eid, list(get_rows(eid)) + [{"x": x_val, **vals}])

    b1, b2, b3 = st.columns(3)
    b1.button("Učitaj primjer", on_click=load_example, args=(exp,), use_container_width=True, disabled="example" not in exp)
    b2.button("Obriši posljednje", on_click=delete_last, args=(eid,), use_container_width=True)
    b3.button("Obriši sve", on_click=clear_all, args=(eid,), use_container_width=True)

    with st.expander("📂 Učitaj mjerenja iz CSV fajla"):
        st.caption(
            "Prva kolona je " + names["x"] + ", zatim: " + ", ".join(names[k] for k, _, _ in exp["series"])
            + ". Zaglavlje je poželjno. Separator može biti zarez, tačka-zarez ili tab."
        )
        up = st.file_uploader("CSV fajl", type=["csv", "txt"], key=f"up_{eid}")
        dodaj = st.checkbox("Dodaj na postojeća mjerenja (umjesto zamjene)", key=f"app_{eid}")
        if st.button("Učitaj CSV u tabelu", key=f"upbtn_{eid}", disabled=up is None):
            try:
                new_rows, skipped = parse_csv(up, exp)
                set_rows(eid, (list(get_rows(eid)) if dodaj else []) + new_rows)
                st.success(f"Učitano redova: {len(new_rows)}" + (f" (preskočeno nevažećih: {skipped})" if skipped else ""))
            except Exception as err:
                st.error(f"Ne mogu da učitam CSV: {err}")

    st.markdown("**Tabela mjerenja** (klikni na ćeliju da je izmijeniš, red dodaješ na dnu tabele, a briše se izborom reda i tasterom Delete)")
    base = pd.DataFrame(st.session_state.data[eid], columns=list(names)).astype(float).rename(columns=names)
    edited = st.data_editor(
        base,
        num_rows="dynamic",
        hide_index=True,
        key=f"ed_{eid}_{st.session_state.ver.get(eid, 0)}",
        column_config={c: st.column_config.NumberColumn(c) for c in base.columns},
    )
    rows_cur = edited.rename(columns=inv).dropna(how="all").to_dict("records")
    st.session_state.cur[eid] = rows_cur
    # za analizu se koriste samo potpuno popunjeni redovi
    rows = [r for r in rows_cur if not any(pd.isna(v) for v in r.values())]
    if len(rows) < len(rows_cur):
        st.caption("Redovi sa nepopunjenim ćelijama se ne uzimaju u obzir dok ih ne dopuniš.")

# ---- Grafik -----------------------------------------------------------------
with col_out:
    st.subheader("Grafik i osjetljivost")
    if not rows:
        st.info("Unesi bar nekoliko mjerenja da bi se nacrtao grafik.")
    else:
        df = pd.DataFrame(rows).sort_values("x").reset_index(drop=True)
        graph = default_graph(exp)
        if exp.get("graphs"):
            gnames = [g["name"] for g in exp["graphs"]]
            graph = exp["graphs"][gnames.index(st.selectbox("Grafik", gnames, key=f"g_{eid}"))]
        no_fit = exp.get("no_fit", False)
        c1, c2 = st.columns(2)
        degree = 1 if no_fit else c1.slider("Stepen polinoma", 1, 5, exp["degree"], key=f"deg_{eid}")
        param = None
        if "param" in exp:
            param = c2.number_input(exp["param"][0], value=float(exp["param"][1]), min_value=1.0, key=f"par_{eid}")

        ranges = None
        if "ranges" in exp:
            split = st.checkbox("Fituj odvojeno po opsezima", value=True, key=f"split_{eid}")
            if split:
                ranges = []
                for j, (lo, hi) in enumerate(exp["ranges"]):
                    r1, r2 = st.columns(2)
                    lo_v = r1.number_input(f"Opseg {j + 1}: od", value=float(lo), key=f"lo{j}_{eid}")
                    hi_v = r2.number_input(f"Opseg {j + 1}: do", value=float(hi), key=f"hi{j}_{eid}")
                    ranges.append((lo_v, hi_v))

        res, curves, points, warns, meta = analyze(exp, df, degree, ranges, param, graph)
        for w in warns:
            st.warning(w)

        fig = make_figure(exp, graph, points, curves, meta)
        st.pyplot(fig)

        res_df = pd.DataFrame(res)
        if res:
            st.markdown(f"**Osjetljivost** u jedinici **{graph['sens'][1]}**")
            st.dataframe(res_df, hide_index=True)
            st.caption(
                "„Osjetljivost (član uz x)“ je koeficijent linearnog člana polinoma (kao p[1] u skriptama), "
                "a „srednja osjetljivost“ je nagib prave fitovane kroz iste tačke."
            )
            if exp.get("n_from_slope"):
                n_est = 60 * res[0]["Srednja osjetljivost (linearni fit)"]
                st.metric("Procijenjeni broj impulsa po obrtaju n = 60 · nagib", f"{n_est:.2f}")
        if no_fit and len(exp["series"]) == 2:
            k1, k2 = exp["series"][0][0], exp["series"][1][0]
            gub = df.rename(columns=names).copy()
            gub["Gubitak (Na Ref1 − Na motoru) [V]"] = (df[k1] - df[k2]).round(4)
            st.markdown("**Gubitak napona između izvora i prijemnika**")
            st.dataframe(gub, hide_index=True)
        if exp.get("error_pair"):
            a_k, b_k = exp["error_pair"]
            err = (df[b_k] - df[a_k]).abs()
            span = df[a_k].max() - df[a_k].min()
            i_max = err.idxmax()
            st.metric(
                "Maksimalna greška izlaznog napona |Vout − Vin|",
                f"{err.max():.3g} V",
                f"pri Vin = {df.loc[i_max, a_k]:g} V" + (f", {100 * err.max() / span:.2g} % opsega" if span else ""),
                delta_color="off",
            )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇ Grafik (PNG)", buf.getvalue(), f"{eid}.png", "image/png", use_container_width=True)
        d2.download_button(
            "⬇ Podaci (CSV)", df.rename(columns=names).to_csv(index=False).encode("utf-8-sig"),
            f"{eid}_podaci.csv", "text/csv", use_container_width=True,
        )
        if res:
            d3.download_button(
                "⬇ Rezultati (CSV)", res_df.to_csv(index=False).encode("utf-8-sig"), f"{eid}_rezultati.csv",
                "text/csv", use_container_width=True,
            )
        plt.close(fig)
