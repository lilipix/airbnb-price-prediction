import numpy as np
import pandas as pd
import streamlit as st

from model_utils import (
    METRIQUES_MODELES,
    charger_css,
    charger_donnees,
    charger_meta_modeles,
    charger_schema_actif,
    construire_entree,
    obtenir_liste_modeles,
    predire_prix,
)
from schema import CENTRES_VILLES

st.set_page_config(
    page_title="Airbnb Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

charger_css()

schema = charger_schema_actif()
meta_modeles = charger_meta_modeles()
modeles_disponibles = obtenir_liste_modeles(meta_modeles)
df = charger_donnees()

ranges = schema["numeric_ranges"]
amenities_dict = schema.get("amenities", {})
amenity_labels = {
    code: f"{code} — {desc}" for code, desc in amenities_dict.items()
}
label_to_amenity = {v: k for k, v in amenity_labels.items()}

# ---------------------------------------------------------------------------
# Barre latérale : choix du modèle & repères
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## Modèle de prédiction")
    modele_choisi_nom = st.selectbox(
        "Sélectionnez un modèle :",
        options=modeles_disponibles,
        index=0,
        help="L'ensemble est le modèle par défaut (MAE test : 83,07 €).",
    )
    st.caption(METRIQUES_MODELES.get(modele_choisi_nom, f"Modèle : {modele_choisi_nom}"))

    st.divider()
    st.markdown("### Périmètre du modèle")
    st.caption(f"**{len(schema['features'])}** features exactes")
    st.caption(f"**{len(schema['categories']['ville'])}** zones : {', '.join(schema['categories']['ville'])}")
    if df is not None and "price" in df.columns:
        med_glob = df["price"].median()
        if pd.notna(med_glob):
            st.caption(f"Médiane observée : **{med_glob:,.0f} € / nuit**".replace(",", " "))

    st.divider()
    st.caption("Modèle actif : **" + modele_choisi_nom + "**")

# ---------------------------------------------------------------------------
# En-tête principal
# ---------------------------------------------------------------------------
st.markdown(
    "<div class='main-header'>"
    "<h1>🏠 Estimation du prix Airbnb</h1>"
    "<p>Renseignez les 24 caractéristiques du logement pour estimer le prix en EUR par nuit.</p>"
    "</div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Formulaire en 4 onglets
# ---------------------------------------------------------------------------
col_form, col_result = st.columns([1.35, 1], gap="large")

with col_form:
    st.subheader("Caractéristiques du logement")
    tab_loc, tab_cap, tab_avis, tab_commod = st.tabs(
        ["📍 Localisation & type", "🛏️ Capacité & séjour", "⭐ Avis & hôte", "🛎️ Commodités"]
    )

    with tab_loc:
        c1, c2 = st.columns(2)
        with c1:
            ville = st.selectbox("ville", schema["categories"]["ville"], index=2)
            room_type = st.selectbox("room_type", schema["categories"]["room_type"], index=0)
            mois_snapshot = st.selectbox(
                "mois_snapshot",
                schema["categories"].get("mois_snapshot", ["3", "6", "9"]),
                index=1,
                help=schema.get("descriptions", {}).get("mois_snapshot", ""),
            )
        with c2:
            quartiers_dispos = schema["neighbourhoods_by_city"].get(ville, [])
            default_q_idx = quartiers_dispos.index("Luxembourg") if "Luxembourg" in quartiers_dispos else 0
            quartier = st.selectbox("neighbourhood_cleansed", quartiers_dispos, index=default_q_idx)

            prop_list = schema["categories"]["property_type"]
            default_p_idx = prop_list.index("Entire rental unit") if "Entire rental unit" in prop_list else 0
            property_type = st.selectbox("property_type", prop_list, index=default_p_idx)

        lat_init, lon_init = CENTRES_VILLES.get(ville, (ranges["latitude"]["median"], ranges["longitude"]["median"]))
        if df is not None and {"ville", "neighbourhood_cleansed", "latitude", "longitude"}.issubset(df.columns):
            sub_q = df[(df["ville"] == ville) & (df["neighbourhood_cleansed"] == quartier)]
            if not sub_q.empty and sub_q["latitude"].notna().any() and sub_q["longitude"].notna().any():
                lat_init = float(sub_q["latitude"].median())
                lon_init = float(sub_q["longitude"].median())

        lat_init = float(np.clip(lat_init, ranges["latitude"]["min"], ranges["latitude"]["max"]))
        lon_init = float(np.clip(lon_init, ranges["longitude"]["min"], ranges["longitude"]["max"]))

        g1, g2 = st.columns(2)
        with g1:
            latitude = st.number_input(
                "latitude",
                min_value=float(ranges["latitude"]["min"]),
                max_value=float(ranges["latitude"]["max"]),
                value=lat_init,
                format="%.6f",
            )
        with g2:
            longitude = st.number_input(
                "longitude",
                min_value=float(ranges["longitude"]["min"]),
                max_value=float(ranges["longitude"]["max"]),
                value=lon_init,
                format="%.6f",
            )

    with tab_cap:
        c1, c2 = st.columns(2)
        with c1:
            accommodates = st.slider(
                "accommodates (voyageurs)",
                min_value=int(ranges["accommodates"]["min"]),
                max_value=int(ranges["accommodates"]["max"]),
                value=int(ranges["accommodates"]["median"]),
            )
            bedrooms = st.number_input(
                "bedrooms (chambres)",
                min_value=float(ranges["bedrooms"]["min"]),
                max_value=float(ranges["bedrooms"]["max"]),
                value=float(ranges["bedrooms"]["median"]),
                step=1.0,
            )
            beds = st.number_input(
                "beds (lits)",
                min_value=float(ranges["beds"]["min"]),
                max_value=float(ranges["beds"]["max"]),
                value=float(ranges["beds"]["median"]),
                step=1.0,
            )
        with c2:
            bathrooms = st.number_input(
                "bathrooms (salles de bain)",
                min_value=float(ranges["bathrooms"]["min"]),
                max_value=float(ranges["bathrooms"]["max"]),
                value=float(ranges["bathrooms"]["median"]),
                step=0.5,
            )
            minimum_nights = st.number_input(
                "minimum_nights (nuits min.)",
                min_value=float(ranges["minimum_nights"]["min"]),
                max_value=float(ranges["minimum_nights"]["max"]),
                value=float(ranges["minimum_nights"]["median"]),
                step=1.0,
            )
            sdb_partagee = st.toggle("sdb_partagee (salle de bain partagée)", value=False)

    with tab_avis:
        c1, c2 = st.columns(2)
        with c1:
            number_of_reviews = st.number_input(
                "number_of_reviews",
                min_value=int(ranges["number_of_reviews"]["min"]),
                max_value=int(ranges["number_of_reviews"]["max"]),
                value=int(ranges["number_of_reviews"]["median"]),
                step=1,
            )
            sans_avis = st.toggle("sans_avis", value=(number_of_reviews == 0))
        with c2:
            review_scores_rating = st.slider(
                "review_scores_rating",
                min_value=float(ranges["review_scores_rating"]["min"]),
                max_value=float(ranges["review_scores_rating"]["max"]),
                value=float(ranges["review_scores_rating"]["median"]),
                step=0.05,
            )
            host_is_superhost = st.toggle("host_is_superhost", value=False)

    with tab_commod:
        commodites_labels_choisis = st.multiselect(
            "Commodités disponibles dans le logement",
            options=list(amenity_labels.values()),
            default=[],
            placeholder="Choisissez une ou plusieurs commodités...",
        )
        commodites_selectionnees = [
            label_to_amenity[lbl] for lbl in commodites_labels_choisis if lbl in label_to_amenity
        ]

    st.write("")
    estimer = st.button("Estimer le prix", type="primary")

# ---------------------------------------------------------------------------
# Prédiction & affichage du résultat
# ---------------------------------------------------------------------------
with col_result:
    st.subheader("Résultat de l'estimation")

    if estimer:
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

        try:
            prix_estime = predire_prix(ligne_entree, modele_choisi_nom)
        except Exception as exc:
            st.error(f"Erreur lors de la prédiction : {exc}")
            st.stop()

        prix_fmt = f"{prix_estime:,.0f} €".replace(",", " ")

        median_html = ""
        if df is not None and {"ville", "neighbourhood_cleansed", "price"}.issubset(df.columns):
            sub_q = df[(df["ville"] == ville) & (df["neighbourhood_cleansed"] == quartier)]
            if not sub_q.empty and sub_q["price"].notna().any():
                med_q = float(sub_q["price"].median())
                ecart = prix_estime - med_q
                med_fmt = f"{med_q:,.0f} € / nuit".replace(",", " ")
                ecart_fmt = f"{ecart:+.0f} € vs médiane".replace(",", " ")
                delta_cls = "med-delta-pos" if ecart >= 0 else "med-delta-neg"
                median_html = (
                    f"<div class='med-row'>"
                    f"<div><div class='med-label'>Médiane à {quartier}</div>"
                    f"<div class='med-price'>{med_fmt}</div></div>"
                    f"<span class='{delta_cls}'>{ecart_fmt}</span>"
                    f"</div>"
                )

        carte_html = (
            f"<div class='est-card'>"
            f"<div class='est-top'>"
            f"<span class='est-badge'>{modele_choisi_nom}</span>"
            f"<span class='est-loc'>{quartier} • {ville}</span>"
            f"</div>"
            f"<div class='est-price'>{prix_fmt}</div>"
            f"<div class='est-unit'>Estimation par nuit (EUR)</div>"
            f"{median_html}"
            f"</div>"
        )
        st.markdown(carte_html, unsafe_allow_html=True)

        with st.expander("Commodités sélectionnées & 24 features envoyées"):
            if commodites_selectionnees:
                st.write("**Commodités actives** :", ", ".join(commodites_selectionnees))
            else:
                st.write("**Commodités actives** : aucune sélectionnée")
            st.dataframe(ligne_entree, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Renseignez les champs dans les onglets à gauche, puis cliquez sur **Estimer le prix**."
        )