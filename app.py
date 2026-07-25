#Part B Streamlit app: neighborhood business-mix similarity explorer.

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from data_utils import AREA_PATH, prepare_and_cache_files

#SECTION: page config and neon spaceage theme
st.set_page_config(
    page_title="Neon Area Cluster Explorer",
    layout="wide",
)

NEON_STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Rajdhani:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Rajdhani', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 18%, rgba(255, 0, 170, 0.22), transparent 42%),
        radial-gradient(circle at 88% 12%, rgba(0, 255, 255, 0.18), transparent 40%),
        radial-gradient(circle at 70% 78%, rgba(57, 255, 20, 0.14), transparent 45%),
        radial-gradient(circle at 30% 85%, rgba(255, 230, 0, 0.10), transparent 40%),
        linear-gradient(145deg, #05010f 0%, #12002b 42%, #001a33 100%);
    color: #e8f7ff;
}

h1, h2, h3, .neon-title {
    font-family: 'Orbitron', sans-serif !important;
    letter-spacing: 0.06em;
    background: linear-gradient(90deg, #ff00aa, #ffea00, #39ff14, #00f0ff, #b000ff, #ff00aa);
    background-size: 300% 300%;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: rainbowShift 8s ease infinite;
    text-shadow: 0 0 18px rgba(0, 240, 255, 0.35);
}

@keyframes rainbowShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0a0020 0%, #001428 100%);
    border-right: 1px solid #00f0ff55;
}

div[data-testid="stSidebar"] * {
    color: #d7fbff !important;
}

.stSlider > div[data-baseweb="slider"] > div > div {
    background: linear-gradient(90deg, #ff00aa, #ffea00, #39ff14, #00f0ff, #b000ff) !important;
}

.stMetric {
    background: rgba(10, 0, 40, 0.55);
    border: 1px solid #39ff1466;
    border-radius: 12px;
    padding: 0.6rem 0.8rem;
    box-shadow: 0 0 18px rgba(255, 0, 170, 0.25);
}

.neon-panel {
    border: 1px solid #00f0ff66;
    border-radius: 14px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 1rem;
    background: rgba(0, 20, 40, 0.45);
    box-shadow: 0 0 24px rgba(176, 0, 255, 0.22);
}

.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(0, 0, 0, 0.35);
    border: 1px solid #ff00aa55;
    border-radius: 999px;
    color: #ffe6ff;
}

.stTabs [aria-selected="true"] {
    border-color: #39ff14;
    box-shadow: 0 0 12px rgba(57, 255, 20, 0.45);
}
</style>
"""

st.markdown(NEON_STYLE, unsafe_allow_html=True)


@st.cache_data(show_spinner=True)
def load_area_feature_frame():
    #load cached area features or rebuild from geojson
    if not Path(AREA_PATH).exists():
        prepare_and_cache_files()
    area_feature_frame = pd.read_parquet(AREA_PATH)
    return area_feature_frame


def get_composition_columns(area_feature_frame):
    #identify business-type percentage columns
    excluded_columns = {"area_name", "latitude", "longitude", "business_count"}
    composition_columns = [
        column_name
        for column_name in area_feature_frame.columns
        if column_name not in excluded_columns
    ]
    return composition_columns


def run_area_kmeans(composition_matrix, cluster_count):
    #fit interactive kmeans on area composition
    kmeans_model = KMeans(n_clusters=cluster_count, random_state=42, n_init=10)
    cluster_labels = kmeans_model.fit_predict(composition_matrix)
    return cluster_labels


def project_areas_with_pca(composition_matrix):
    #project composition vectors into two pca dimensions
    pca_model = PCA(n_components=2, random_state=42)
    pca_coordinates = pca_model.fit_transform(composition_matrix)
    return pca_coordinates, pca_model.explained_variance_ratio_


def build_rainbow_color_map(cluster_labels):
    #SECTION: assign neon rainbow colours to cluster ids
    rainbow_palette = [
        "#ff00aa",
        "#ffea00",
        "#39ff14",
        "#00f0ff",
        "#b000ff",
        "#ff6b00",
        "#00ff9d",
        "#ff4d6d",
        "#7b2dff",
        "#46e0ff",
        "#f9f871",
        "#ff1493",
    ]
    unique_clusters = sorted(set(cluster_labels))
    color_map = {}
    for cluster_index, cluster_id in enumerate(unique_clusters):
        color_map[str(cluster_id)] = rainbow_palette[cluster_index % len(rainbow_palette)]
    return color_map


#BEGIN[DeepSeek]["Help me style a Streamlit app with a dark spaceage neon rainbow CSS theme for Plotly charts"]
def apply_neon_plotly_layout(figure_object):
    #dark neon layout shared by plotly charts
    figure_object.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(5,1,15,0.55)",
        font=dict(color="#e8f7ff", family="Rajdhani"),
        legend=dict(
            bgcolor="rgba(0,0,0,0.25)",
            bordercolor="rgba(0,240,255,0.35)",
            borderwidth=1,
        ),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return figure_object
#END[DeepSeek]


#app header
st.markdown('<h1 class="neon-title">Vancouver Area Similarity Explorer</h1>', unsafe_allow_html=True)
st.markdown(
    '<div class="neon-panel">Part B interactive explorer: cluster neighborhoods by business-type mix, '
    "inspect PCA space, and map centroids with live K control.</div>",
    unsafe_allow_html=True,
)

area_feature_frame = load_area_feature_frame()
composition_columns = get_composition_columns(area_feature_frame)
composition_matrix = area_feature_frame[composition_columns].to_numpy()

#sidebar controls
st.sidebar.markdown("### Mission Controls")
cluster_count = st.sidebar.slider(
    "Number of clusters K",
    min_value=2,
    max_value=min(10, max(2, len(area_feature_frame) - 1)),
    value=4,
    step=1,
)
st.sidebar.caption(
    f"{len(area_feature_frame)} local areas | {len(composition_columns)} business type features"
)
st.sidebar.markdown(
    "Granularity: **localarea** neighborhoods. "
    "Thin areas under the minimum business count were removed during prep."
)

#live clustering and pca
cluster_labels = run_area_kmeans(composition_matrix, cluster_count)
pca_coordinates, explained_variance_ratio = project_areas_with_pca(composition_matrix)

display_frame = area_feature_frame.copy()
display_frame["cluster_label"] = cluster_labels.astype(str)
display_frame["pca_component_one"] = pca_coordinates[:, 0]
display_frame["pca_component_two"] = pca_coordinates[:, 1]
color_map = build_rainbow_color_map(cluster_labels)

metric_column_one, metric_column_two, metric_column_three = st.columns(3)
metric_column_one.metric("Areas", len(display_frame))
metric_column_two.metric("Clusters (K)", cluster_count)
metric_column_three.metric(
    "PCA variance (2D)",
    f"{explained_variance_ratio.sum():.1%}",
)

pca_tab, map_tab, members_tab = st.tabs(
    ["PCA Scatter", "Geographic Map", "Cluster Membership"]
)

with pca_tab:
    #interactive pca scatter of areas
    st.subheader("PCA scatter of area business mix")
    pca_figure = px.scatter(
        display_frame,
        x="pca_component_one",
        y="pca_component_two",
        color="cluster_label",
        color_discrete_map=color_map,
        hover_name="area_name",
        size="business_count",
        size_max=42,
        title="Neighborhoods in PCA space",
    )
    pca_figure = apply_neon_plotly_layout(pca_figure)
    pca_figure.update_traces(marker=dict(line=dict(width=1, color="rgba(255,255,255,0.35)")))
    st.plotly_chart(pca_figure, width="stretch")

with map_tab:
    #geographic centroids colored by cluster
    st.subheader("Area centroids on the map")
    map_figure = px.scatter_map(
        display_frame,
        lat="latitude",
        lon="longitude",
        color="cluster_label",
        color_discrete_map=color_map,
        size="business_count",
        size_max=38,
        hover_name="area_name",
        zoom=11,
        height=620,
        title="Clustered local areas",
        map_style="carto-darkmatter",
    )
    map_figure = apply_neon_plotly_layout(map_figure)
    st.plotly_chart(map_figure, width="stretch")

with members_tab:
    #lizt neighborhoods in each cluster
    st.subheader("Which areas fall into each cluster?")
    for cluster_id in sorted(display_frame["cluster_label"].unique(), key=int):
        member_frame = display_frame[display_frame["cluster_label"] == cluster_id].sort_values(
            "business_count",
            ascending=False,
        )
        member_names = ", ".join(member_frame["area_name"].tolist())
        type_means = member_frame[composition_columns].mean().sort_values(ascending=False)
        top_type_names = ", ".join(
            f"{type_name} ({type_share:.1f}%)"
            for type_name, type_share in type_means.head(3).items()
        )
        st.markdown(
            f'<div class="neon-panel"><strong style="color:{color_map[cluster_id]}">'
            f"Cluster {cluster_id}</strong> "
            f"({len(member_frame)} areas)<br>{member_names}"
            f"<br><em>Top mix: {top_type_names}</em></div>",
            unsafe_allow_html=True,
        )

    st.markdown("### B4 interpretation notes")
    downtown_row = display_frame[display_frame["area_name"] == "Downtown"]
    if len(downtown_row) == 1:
        downtown_cluster = downtown_row["cluster_label"].iloc[0]
        downtown_note = (
            f"Downtown currently sits alone or with few peers in cluster {downtown_cluster}, "
            "which fits its unique dense mix of offices, food, and services."
        )
    else:
        downtown_note = (
            "Watch how Downtown moves as K changes; its composition is often an outlier."
        )
    st.markdown(
        f"""
Areas that share a similar business type mix land in the same cluster.
{downtown_note}
Commercial and middensity neighborhoods often group when rental, contractor, and retail shares are alike, while a few areas with unusual mixes can form tighter specialty clusters.
Surprising pairs are useful if two distant neighborhoods share a cluster, compare their top mix lines above.
Use the live K slider to see when groupings stay stable versus when they fragment.
        """
    )

    #B5 reflection
    st.markdown("### B5 reflection (one surprising pairing)")
    strathcona_rows = display_frame[display_frame["area_name"] == "Strathcona"]
    sunset_rows = display_frame[display_frame["area_name"] == "Sunset"]
    if len(strathcona_rows) == 1 and len(sunset_rows) == 1:
        strathcona_cluster = strathcona_rows["cluster_label"].iloc[0]
        sunset_cluster = sunset_rows["cluster_label"].iloc[0]
        if strathcona_cluster == sunset_cluster:
            shared_mix = (
                display_frame[display_frame["cluster_label"] == strathcona_cluster][composition_columns]
                .mean()
                .sort_values(ascending=False)
                .head(4)
            )
            shared_mix_text = ", ".join(
                f"{type_name} ({type_share:.1f}%)"
                for type_name, type_share in shared_mix.items()
            )
            st.markdown(
                f"""
**Question:** Pick one area you did not expect to see grouped with another. What do they have in common?

**Pair:** Strathcona and Sunset (both in cluster {strathcona_cluster} at the current K).

I did not expect these two to land together. Strathcona sits near the False Creek flats with a more industrial and warehouse feel, while Sunset is a south Vancouver residential and arterial corridor. They are not geographic neighbors, so the match is about business mix as opposed to geographic.

**What they share:** relative to rental heavy west side areas, both tilt toward a broader Other / mixed trade profile, with stronger wholesale and retail signals and a smaller long-term rental share. At this K, their cluster's top mix is: {shared_mix_text}.

So the grouping is meaningful as an industrial to arterial commercial signature that cuts across geography, the neighborhoods can feel different on the ground.
                """
            )
        else:
            st.markdown(
                f"""
**Question:** Pick one area you did not expect to see grouped with another. What do they have in common?

At the current K, Strathcona is in cluster {strathcona_cluster} and Sunset is in cluster {sunset_cluster}.
Try nearby K values: at K=4 they often share a mixed Other / wholesale-leaning cluster despite sitting far apart on the map.
That pairing is the surprising case for this reflection.
                """
            )
    else:
        st.markdown(
            """
**Question:** Pick one area you did not expect to see grouped with another. What do they have in common?

Strathcona and Sunset are the intended surprising pair when both clear the area threshold.
Check membership above after adjusting K.
            """
        )

with st.expander("Composition feature preview"):
    preview_columns = ["area_name", "business_count", "cluster_label"] + composition_columns[:8]
    st.dataframe(display_frame[preview_columns], width="stretch")
