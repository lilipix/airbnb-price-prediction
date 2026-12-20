from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model_utils import (
    METRIQUES_MODELES,
    charger_css,
    charger_donnees,
    charger_meta_modeles,
    charger_schema_actif,
    construire_entree,
    coordonnees_auto,
    obtenir_liste_modeles,
    predire_prix,
)
from schema import (
    LABELS_CHAMPS,
    TRADUCTION_COMMODITES,
    TRADUCTION_MODELES,
    TRADUCTION_MOIS_SNAPSHOT,
    TRADUCTION_ROOM_TYPE,
    TRADUCTION_VILLE,
    traduire_property_type,
)

st.set_page_config(
    page_title="Estimation de prix Airbnb",
    layout="wide",
    initial_sidebar_state="expanded",
)

charger_css()
charger_css(Path(__file__).resolve().parent / "ui.css")

schema = charger_schema_actif()
meta_modeles = charger_meta_modeles()
modeles_disponibles = obtenir_liste_modeles(meta_modeles)
df = charger_donnees()
ranges = schema["numeric_ranges"]

# ---------------------------------------------------------------------------
# Barre latérale
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Modèle")
    modele_choisi_nom = st.selectbox(
        "Choix du modèle",
        options=modeles_disponibles,
        index=0,
        format_func=lambda m: TRADUCTION_MODELES.get(m, m),
    )
    st.caption(METRIQUES_MODELES.get(modele_choisi_nom, ""))

    st.divider()
    st.markdown("### Périmètre")
    zones_aff = [TRADUCTION_VILLE.get(v, v) for v in schema["categories"]["ville"]]
    st.caption(f"Zones couvertes : {', '.join(zones_aff)}")
    if df is not None and "price" in df.columns:
        med_glob = df["price"].median()
        if pd.notna(med_glob):
            st.caption(f"Médiane globale : **{med_glob:,.0f} € / nuit**".replace(",", " "))

# ---------------------------------------------------------------------------
# En-tête
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='main-header'>"
    "<span class='hero-pill'>Paris · Lyon · Bordeaux · Pays basque</span>"
    "<h1>Combien vaut <span class='hero-accent'>une nuit</span> dans votre logement&#8239;?</h1>"
    "<p>Décrivez-le, puis comparez-le aux annonces réelles de son quartier.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Disposition : Formulaire empilé à gauche | Résultat sticky à droite
# ---------------------------------------------------------------------------
col_form, col_result = st.columns([1.45, 1], gap="large")

with col_form:
    # Bloc 1 : Localisation & type
    with st.container(border=True):
        st.markdown("<div class='section-title'>1. Localisation & type de bien</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            villes_dispos = schema["categories"]["ville"]
            default_v_idx = villes_dispos.index("paris") if "paris" in villes_dispos else 0
            ville = st.selectbox(
                LABELS_CHAMPS["ville"],
                options=villes_dispos,
                index=default_v_idx,
                format_func=lambda v: TRADUCTION_VILLE.get(v, v),
            )
            room_type = st.selectbox(
                LABELS_CHAMPS["room_type"],
                options=schema["categories"]["room_type"],
                index=0,
                format_func=lambda r: TRADUCTION_ROOM_TYPE.get(r, r),
            )
        with c2:
            quartiers_dispos = schema["neighbourhoods_by_city"].get(ville, [])
            default_q_idx = quartiers_dispos.index("Luxembourg") if "Luxembourg" in quartiers_dispos else 0
            quartier = st.selectbox(
                LABELS_CHAMPS["neighbourhood_cleansed"],
                options=quartiers_dispos,
                index=default_q_idx,
            )
            prop_list = schema["categories"]["property_type"]
            default_p_idx = prop_list.index("Entire rental unit") if "Entire rental unit" in prop_list else 0
            property_type = st.selectbox(
                LABELS_CHAMPS["property_type"],
                options=prop_list,
                index=default_p_idx,
                format_func=traduire_property_type,
            )

        mois_snapshot = st.selectbox(
            LABELS_CHAMPS["mois_snapshot"],
            options=schema["categories"].get("mois_snapshot", ["3", "6", "9"]),
            index=1,
            format_func=lambda m: TRADUCTION_MOIS_SNAPSHOT.get(m, m),
            help="Mois d'observation de référence (sans impact sur la date de votre séjour).",
        )
        latitude, longitude = coordonnees_auto(df, ville, quartier, ranges)

    # Bloc 2 : Capacité & séjour
    with st.container(border=True):
        st.markdown("<div class='section-title'>2. Capacité & séjour</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            accommodates = st.slider(
                LABELS_CHAMPS["accommodates"],
                min_value=int(ranges["accommodates"]["min"]),
                max_value=int(ranges["accommodates"]["max"]),
                value=int(ranges["accommodates"]["median"]),
            )
            bedrooms = st.slider(
                LABELS_CHAMPS["bedrooms"],
                min_value=int(ranges["bedrooms"]["min"]),
                max_value=min(10, int(ranges["bedrooms"]["max"])),
                value=int(ranges["bedrooms"]["median"]),
            )
            beds = st.slider(
                LABELS_CHAMPS["beds"],
                min_value=int(ranges["beds"]["min"]),
                max_value=min(16, int(ranges["beds"]["max"])),
                value=int(ranges["beds"]["median"]),
            )
        with c2:
            bathrooms = st.slider(
                LABELS_CHAMPS["bathrooms"],
                min_value=float(ranges["bathrooms"]["min"]),
                max_value=min(6.0, float(ranges["bathrooms"]["max"])),
                value=float(ranges["bathrooms"]["median"]),
                step=0.5,
            )
            minimum_nights = st.number_input(
                LABELS_CHAMPS["minimum_nights"],
                min_value=float(ranges["minimum_nights"]["min"]),
                max_value=float(ranges["minimum_nights"]["max"]),
                value=float(ranges["minimum_nights"]["median"]),
                step=1.0,
            )
            sdb_partagee = st.toggle(LABELS_CHAMPS["sdb_partagee"], value=False)

    # Bloc 3 : Avis & hôte
    with st.container(border=True):
        st.markdown("<div class='section-title'>3. Avis & profil de l'hôte</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            number_of_reviews = st.number_input(
                LABELS_CHAMPS["number_of_reviews"],
                min_value=int(ranges["number_of_reviews"]["min"]),
                max_value=int(ranges["number_of_reviews"]["max"]),
                value=int(ranges["number_of_reviews"]["median"]),
                step=1,
            )
            sans_avis = st.toggle(LABELS_CHAMPS["sans_avis"], value=(number_of_reviews == 0))
        with c2:
            review_scores_rating = st.slider(
                LABELS_CHAMPS["review_scores_rating"],
                min_value=float(ranges["review_scores_rating"]["min"]),
                max_value=float(ranges["review_scores_rating"]["max"]),
                value=float(ranges["review_scores_rating"]["median"]),
                step=0.05,
            )
            host_is_superhost = st.toggle(LABELS_CHAMPS["host_is_superhost"], value=False)

    # Bloc 4 : Équipements en grille
    with st.container(border=True):
        st.markdown("<div class='section-title'>4. Équipements inclus</div>", unsafe_allow_html=True)
        amenities_codes = list(schema.get("amenities", {}).keys())
        commodites_selectionnees = []
        cols_eq = st.columns(3)
        for idx, code in enumerate(amenities_codes):
            label_eq = TRADUCTION_COMMODITES.get(code, code)
            with cols_eq[idx % 3]:
                if st.checkbox(label_eq, value=False, key=f"eq_{code}"):
                    commodites_selectionnees.append(code)

    st.write("")
    estimer = st.button("Estimer le prix", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Préparation de l'entrée & calcul uniquement au clic (ou premier chargement)
# ---------------------------------------------------------------------------
ligne_entree = construire_entree(
    {
        "ville": ville,
        "neighbourhood_cleansed": quartier,
        "property_type": property_type,
        "room_type": room_type,
        "latitude": latitude,
        "longitude": longitude,
        "accommodates": accommodates,
        "bathrooms": bathrooms,
        "bedrooms": bedrooms,
        "beds": beds,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "review_scores_rating": review_scores_rating,
        "host_is_superhost": host_is_superhost,
        "sdb_partagee": sdb_partagee,
        "sans_avis": sans_avis,
        "mois_snapshot": mois_snapshot,
        "commodites": commodites_selectionnees,
    },
    schema=schema,
)

if estimer or "estimation_etat" not in st.session_state:
    try:
        prix_estime = predire_prix(ligne_entree, modele_choisi_nom)
    except Exception as exc:
        st.error(f"Erreur lors de la prédiction : {exc}")
        st.stop()

    st.session_state["estimation_etat"] = {
        "prix": prix_estime,
        "modele": modele_choisi_nom,
        "ville": ville,
        "quartier": quartier,
        "room_type": room_type,
        "accommodates": accommodates,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "commodites": list(commodites_selectionnees),
        "entree": ligne_entree.copy(),
    }

etat = st.session_state["estimation_etat"]
prix_estime = etat["prix"]
modele_aff = TRADUCTION_MODELES.get(etat["modele"], etat["modele"])
ville_aff = TRADUCTION_VILLE.get(etat["ville"], etat["ville"])
quartier_aff = etat["quartier"]

with col_result:
    prix_fmt = f"{prix_estime:,.0f} €".replace(",", " ")

    median_html = ""
    if df is not None and {"ville", "neighbourhood_cleansed", "price"}.issubset(df.columns):
        sub_q = df[
            (df["ville"] == etat["ville"]) & (df["neighbourhood_cleansed"] == quartier_aff)
        ]
        if not sub_q.empty and sub_q["price"].notna().any():
            med_q = float(sub_q["price"].median())
            q25 = float(sub_q["price"].quantile(0.25))
            q75 = float(sub_q["price"].quantile(0.75))
            med_fmt = f"{med_q:,.0f} € / nuit".replace(",", " ")
            ratio = max(10.0, min(100.0, (prix_estime / max(med_q * 2.0, 1.0)) * 100.0))

            median_html = (
                f"<div class='med-footer'>"
                f"<div class='med-row'>"
                f"<div><div class='med-label'>Prix médian observé dans le quartier</div>"
                f"<div class='med-price'>{med_fmt}</div></div>"
                f"</div>"
                f"<div class='med-bar-track'><div class='med-bar-fill' style='width:{ratio:.0f}%;'></div></div>"
                f"<div class='med-range'>50 % des prix observés se situent entre <strong>{q25:,.0f} €</strong> et <strong>{q75:,.0f} €</strong></div>"
                f"</div>"
            ).replace(",", " ")

    summary_chips = (
        f"<div class='chips-row'>"
        f"<span class='chip'>{etat['accommodates']} voy.</span>"
        f"<span class='chip'>{etat['bedrooms']} ch.</span>"
        f"<span class='chip'>{etat['bathrooms']:g} sdb</span>"
        f"<span class='chip'>{TRADUCTION_ROOM_TYPE.get(etat['room_type'], etat['room_type'])}</span>"
        f"</div>"
    )

    carte_html = (
        f"<div class='est-card'>"
        f"<div class='est-visual'><span class='est-city'>{ville_aff}</span>"
        f"<span class='est-fav'>Estimation</span></div>"
        f"<div class='est-hero'>"
        f"<div class='est-top'>"
        f"<span class='est-badge'>{modele_aff}</span>"
        f"<span class='est-loc'>{quartier_aff} • {ville_aff}</span>"
        f"</div>"
        f"<div class='est-price' style='--p:{prix_estime:.0f}' aria-label='{prix_fmt}'></div>"
        f"<div class='est-unit'>Estimation par nuit (EUR)</div>"
        f"{summary_chips}"
        f"</div>"
        f"{median_html}"
        f"</div>"
    )
    st.markdown(carte_html, unsafe_allow_html=True)

    prix_secteur = None
    if df is not None and {"ville", "neighbourhood_cleansed", "price"}.issubset(df.columns):
        prix_secteur = df.loc[
            (df["ville"] == etat["ville"]) & (df["neighbourhood_cleansed"] == quartier_aff), "price"
        ].dropna()

    if prix_secteur is not None and len(prix_secteur) >= 20:
        st.markdown(
            "<div class='verdict'><strong>Distribution des prix observés dans le quartier</strong></div>",
            unsafe_allow_html=True,
        )
        borne = float(prix_secteur.quantile(0.97))
        prix_affiches = prix_secteur[prix_secteur <= borne]
        x_min = min(prix_affiches.min(), prix_estime)
        x_max = max(prix_affiches.max(), prix_estime)
        marge = max(1.0, (x_max - x_min) * 0.05)
        fig = go.Figure(go.Histogram(x=prix_affiches, nbinsx=30, marker_color="#FFB8C4"))
        fig.add_vline(
            x=prix_estime, line_width=3, line_color="#FF385C",
            annotation_text="Prix estimé", annotation_font_color="#FF385C",
            annotation_position="top left" if prix_estime > (x_min + x_max) / 2 else "top right",
        )
        fig.update_layout(
            height=240,
            margin=dict(l=0, r=0, t=30, b=40),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            font=dict(color="#222222"),
            xaxis_title="Prix par nuit (€)",
            xaxis_range=[x_min - marge, x_max + marge],
            yaxis_title="Nombre d'observations",
            yaxis_automargin=True,
        )
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
        st.caption(
            "Comparaison indicative avec les prix observés dans le quartier, "
            "tous types de logements confondus."
        )

    coords = etat["entree"][["latitude", "longitude"]].iloc[:1]
    carte = go.Figure(
        go.Scattermap(
            lat=coords["latitude"],
            lon=coords["longitude"],
            mode="markers",
            marker=dict(size=18, color="#FF385C"),
            hoverinfo="skip",
        )
    )
    carte.update_layout(
        map=dict(
            style="carto-positron",
            center=dict(lat=float(coords["latitude"].iloc[0]), lon=float(coords["longitude"].iloc[0])),
            zoom=12,
        ),
        height=220,
        margin=dict(l=0, r=0, t=0, b=0),
    )
    st.plotly_chart(carte, use_container_width=True, config={"displayModeBar": False})

    if (
        etat["ville"] != ville
        or etat["quartier"] != quartier
        or etat["modele"] != modele_choisi_nom
        or etat["accommodates"] != accommodates
        or etat["bedrooms"] != bedrooms
        or etat["bathrooms"] != bathrooms
        or etat["room_type"] != room_type
        or etat["commodites"] != commodites_selectionnees
    ):
        st.caption("Des modifications sont en attente : cliquez sur **Estimer le prix** pour actualiser.")

# ---------------------------------------------------------------------------
# Détails en pleine largeur (hors colonne sticky)
# ---------------------------------------------------------------------------
with st.expander("Détail des équipements et variables envoyées"):
    commodites_aff = etat["commodites"]
    if commodites_aff:
        noms_eq = [TRADUCTION_COMMODITES.get(c, c) for c in commodites_aff]
        st.write("**Équipements actifs** :", ", ".join(noms_eq))
    else:
        st.write("**Équipements actifs** : aucun")
    st.dataframe(etat["entree"], use_container_width=True, hide_index=True)
