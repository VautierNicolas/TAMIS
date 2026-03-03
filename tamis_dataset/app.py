import streamlit as st
import os
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_recall_curve, auc
from datetime import datetime, timedelta

# Path to the directory containing the Tamis Test databases
data_path = "data"

# Application title
st.title("Time series and anomaly scores visualization")
detector_prefixe = "SCORE__detector__"

# --- Helper Functions ---
def get_detector_columns(df):
    """Extracts detector columns from a dataframe."""
    return [col[len(detector_prefixe):] for col in df.columns if col.startswith(detector_prefixe)]

@st.cache_data
def load_and_prepare_data(selected_dbs):
    """Loads and merges labels, detectors, and index files from selected databases."""
    master_dfs = []
    all_detector_sets = []
    compatible_dbs = []

    for db_name in selected_dbs:
        db_path = os.path.join(data_path, db_name)
        try:
            df_labels = pd.read_csv(os.path.join(db_path, "labels.csv"))
            df_detectors = pd.read_parquet(os.path.join(db_path, "detectors.parquet"))
            df_index = pd.read_csv(os.path.join(db_path, "index.csv"))

            if len(df_labels) != len(df_detectors):
                st.warning(f"In '{db_name}', labels and detectors files have different lengths. Skipping.")
                continue
            
            df_full_db = pd.concat([df_labels.reset_index(drop=True), df_detectors.reset_index(drop=True)], axis=1)
            df_full_db['db_name'] = db_name
            
            df_merged = pd.merge(df_full_db, df_index, on="NOM_SERIE")

            master_dfs.append(df_merged)
            all_detector_sets.append(set(get_detector_columns(df_detectors)))
            compatible_dbs.append(db_name)

        except Exception as e:
            st.warning(f"Database '{db_name}' is not fully compatible and will be skipped. Error: {e}")

    if not master_dfs:
        return None, [], []

    df_master = pd.concat(master_dfs, ignore_index=True)
    return df_master, compatible_dbs, all_detector_sets

@st.cache_data
def get_chronicles(db_name):
    """Loads and caches the chronicles dataframe for a given database."""
    db_path = os.path.join(data_path, db_name)
    df_chronicles = pd.read_parquet(os.path.join(db_path, "chronicles.parquet"))
    df_chronicles.columns = df_chronicles.columns.astype(str)
    return df_chronicles

# --- Main App ---
if not (data_path and os.path.isdir(data_path)):
    st.error("Data path not found or is not a directory.")
    st.stop()

databases = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]
selected_dbs = st.multiselect("Select one or more databases", databases)

if not selected_dbs:
    st.info("Please select at least one database to start.")
    st.stop()

df_master, compatible_dbs, all_detector_sets = load_and_prepare_data(selected_dbs)

if df_master is None:
    st.error("No compatible databases could be loaded from the selection.")
    st.stop()

st.info(f"Loaded compatible databases: {', '.join(compatible_dbs)}")

common_detectors = sorted(list(set.intersection(*all_detector_sets))) if all_detector_sets else []

if not common_detectors:
    st.warning("No common detectors found across the selected databases.")
    st.stop()

# --- App Tabs ---
tab1, tab2 = st.tabs(["Top Detections", "PR Curves"])

with tab1:
    st.header("Top Detections Explorer")
    detector_to_show = st.selectbox("Choose a detector to see top scores", common_detectors)

    if detector_to_show:
        score_col = detector_prefixe + detector_to_show
        top_detections = df_master.sort_values(by=score_col, ascending=False).reset_index(drop=True)

        if 'last_detector' not in st.session_state or st.session_state.last_detector != detector_to_show:
            st.session_state.rank = 1
            st.session_state.last_detector = detector_to_show

        # --- Navigation ---
        nav_cols = st.columns(2)
        with nav_cols[0]:
            rank = st.number_input(
                "Select Rank", 
                min_value=1, 
                max_value=len(top_detections), 
                value=st.session_state.get('rank', 1),
                step=1
            )
            st.session_state.rank = rank
        with nav_cols[1]:
            st.write("") # Spacer
            if st.button("Next False Positive"):
                # Find the index of the next 'faux' label starting from the current rank
                next_fp_search = top_detections.iloc[st.session_state.rank:]
                next_fp_series = next_fp_search[next_fp_search['ANOMALIE'] == 'faux']
                
                if not next_fp_series.empty:
                    # Get the actual index from the original sorted dataframe
                    next_rank = next_fp_series.index[0] + 1
                    st.session_state.rank = next_rank
                    st.rerun()
                else:
                    st.toast("No more false positives found in the ranking.")

        current_detection = top_detections.iloc[st.session_state.rank - 1]
        
        series_name = current_detection['NOM_SERIE']
        series_id = str(current_detection['INDEX'])
        db_name = current_detection['db_name']
        score = current_detection[score_col]
        is_anomaly = current_detection['ANOMALIE'] == 'vrai'
        anomaly_date_str = current_detection['DATE_ANOMALIE']
        anomaly_date = datetime.strptime(anomaly_date_str, '%Y-%m-%d')
        
        emoji = "✅" if not is_anomaly else "🚨"
        st.subheader(f"Rank #{st.session_state.rank}: {series_name} {emoji}")
        
        cols = st.columns([3, 1])
        with cols[0]:
            st.metric(label=f"Score ({detector_to_show})", value=f"{score:.4f}")
            st.write(f"Labeled Date: {anomaly_date_str} (from DB: {db_name})")
        with cols[1]:
            if st.button("Toggle Label"):
                labels_path = os.path.join(data_path, db_name, "labels.csv")
                df_labels_to_edit = pd.read_csv(labels_path)
                
                mask = (df_labels_to_edit['NOM_SERIE'] == series_name) & (df_labels_to_edit['DATE_ANOMALIE'] == anomaly_date_str)
                current_label = df_labels_to_edit.loc[mask, 'ANOMALIE'].iloc[0]
                new_label = "faux" if current_label == "vrai" else "vrai"
                df_labels_to_edit.loc[mask, 'ANOMALIE'] = new_label
                
                df_labels_to_edit.to_csv(labels_path, index=False)
                st.cache_data.clear()
                st.rerun()

        try:
            df_chronicles = get_chronicles(db_name)
            if series_id not in df_chronicles.columns:
                st.error(f"Series ID {series_id} ('{series_name}') not found in chronicles for database {db_name}.")
            else:
                series_data = df_chronicles[series_id]
                series_data.index = pd.to_datetime(series_data.index)
                
                series_cleaned = series_data.dropna()
                
                fig = go.Figure()

                is_nan = series_data.isna()
                if is_nan.any():
                    gap_starts = series_data.index[is_nan & ~is_nan.shift(1).fillna(False)]
                    
                    if len(gap_starts) > 200:
                        st.warning("Too many NaN gaps to display. NaN background disabled for this series to improve performance.")
                    else:
                        gap_ends = series_data.index[~is_nan & is_nan.shift(1).fillna(False)]
                        if is_nan.iloc[0]:
                            gap_starts = pd.Index([series_data.index[0]]).union(gap_starts)
                        if is_nan.iloc[-1]:
                            gap_ends = gap_ends.union(pd.Index([series_data.index[-1]]))

                        for start, end in zip(gap_starts, gap_ends):
                            fig.add_vrect(
                                x0=start, x1=end,
                                fillcolor="grey", opacity=0.2,
                                layer="below", line_width=0,
                            )

                fig.add_trace(go.Scatter(x=series_cleaned.index, y=series_cleaned.values, mode='lines', name='Value', line=dict(color='blue')))

                day_to_highlight = anomaly_date.date()
                highlight_data = series_cleaned[series_cleaned.index.date == day_to_highlight]
                
                highlight_color = 'red' if is_anomaly else 'green'
                highlight_name = 'Anomaly Day' if is_anomaly else 'Normal Day'
                
                fig.add_trace(go.Scatter(
                    x=highlight_data.index, 
                    y=highlight_data.values, 
                    mode='lines+markers', 
                    name=highlight_name,
                    line=dict(color=highlight_color),
                    marker=dict(color=highlight_color, size=6, symbol='cross-thin')
                ))

                zoom_end = anomaly_date + timedelta(days=1)
                zoom_start = anomaly_date - timedelta(days=1095)
                
                fig.update_layout(
                    title=f"Time Series: {series_name}",
                    xaxis_title="Date",
                    yaxis_title="Value",
                    xaxis_range=[zoom_start, zoom_end],
                    showlegend=True
                )
                st.plotly_chart(fig)
        except Exception as e:
            st.error(f"Could not plot time series for {series_name}. Error: {e}")

with tab2:
    st.header("Precision-Recall Curve Analysis")
    selected_detectors_pr = st.multiselect("Select detectors for PR curve", common_detectors)

    if selected_detectors_pr:
        fig = go.Figure()
        auc_scores = {}

        for detector in selected_detectors_pr:
            score_col = detector_prefixe + detector
            y_scores = df_master[score_col]
            y_true = (df_master["ANOMALIE"] == "vrai")
            precision, recall, _ = precision_recall_curve(y_true, y_scores)
            pr_auc = auc(recall, precision)
            auc_scores[detector] = pr_auc
            fig.add_trace(go.Scatter(x=recall, y=precision, mode='lines', name=f"{detector} (AUC={pr_auc:.2f})"))

        fig.update_layout(
            title="Precision-Recall Curves",
            xaxis_title="Recall",
            yaxis_title="Precision",
            legend_title="Detectors",
            legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="left", x=0)
        )
        st.plotly_chart(fig)

        cols = st.columns(len(selected_detectors_pr))
        for i, detector in enumerate(selected_detectors_pr):
            with cols[i]:
                st.metric(label=f"AUC PR - {detector}", value=f"{auc_scores.get(detector, 0):.3f}")
