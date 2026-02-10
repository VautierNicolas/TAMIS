import streamlit as st
import plotly.graph_objects as go
import pandas as pd
from utils.data_utilities import get_all_datasets, get_series_in_dataset, load_series
from utils.detector_utilities import get_all_detectors, load_anomaly_scores
from utils.metrics_utilities import get_available_metrics, get_metric_for_all_detectors
from plotly.subplots import make_subplots

st.set_page_config(layout="wide")
st.title('Time Series Analysis Dashboard')

# --- Main Tabs ---
tab1, tab2 = st.tabs(["Time Series Visualizer", "Metric Comparator"])

# --- Tab 1: Time Series Visualizer ---
with tab1:
    st.header("Single Time Series Inspection")
    
    @st.cache_data
    def cached_load_series(dataset, series_name):
        return load_series(dataset, series_name)

    @st.cache_data
    def cached_load_anomaly_scores(dataset, series_name, detector):
        return load_anomaly_scores(dataset, series_name, detector)

    col1, col2, col3 = st.columns(3)

    with col1:
        datasets = get_all_datasets()
        selected_dataset = st.selectbox('Select a dataset', datasets, key='visualizer_dataset')

    with col2:
        if selected_dataset:
            series_list = get_series_in_dataset(selected_dataset)
            selected_series = st.selectbox('Select a time series', series_list, key='visualizer_series')

    with col3:
        if selected_dataset and selected_series:
            detectors = get_all_detectors()
            selected_detector = st.selectbox('Select a detector for score overlay', [None] + detectors, key='visualizer_detector')

    if 'selected_dataset' in locals() and 'selected_series' in locals() and selected_dataset and selected_series:
        values, labels = cached_load_series(selected_dataset, selected_series)
        
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(y=values, mode='lines', line=dict(color='blue'), name='Time Series'))
        abnormal_indices = [i for i, label in enumerate(labels) if label == 1]
        fig.add_trace(go.Scatter(x=abnormal_indices, y=values[abnormal_indices], mode='markers', marker=dict(color='red'), name='Abnormal'))

        if 'selected_detector' in locals() and selected_detector:
            scores = cached_load_anomaly_scores(selected_dataset, selected_series, selected_detector)
            fig.add_trace(go.Heatmap(z=[scores], colorscale='Reds', showscale=False), secondary_y=False)
            fig.add_trace(go.Scatter(y=scores, name='Anomaly Score', yaxis='y2', line=dict(color='red')), secondary_y=True)

        fig.update_layout(title_text=f'Time Series: {selected_series}', xaxis_title='Time', yaxis_title='Value')
        fig.update_yaxes(title_text="Anomaly Score", secondary_y=True)
        st.plotly_chart(fig, use_container_width=True)

# --- Tab 2: Metric Comparator ---
with tab2:
    st.header("Detector Performance Comparison")

    col1_metric, col2_metric = st.columns(2)
    with col1_metric:
        selected_metric = st.selectbox("Select a metric to compare", get_available_metrics())
    with col2_metric:
        nan_handling = st.radio("Handle rows with missing values (NaN):", ('Drop', 'Keep'), index=1)

    if selected_metric:
        try:
            metrics_df = get_metric_for_all_detectors(selected_metric)
            
            if not metrics_df.empty:
                original_rows = len(metrics_df)
                
                if nan_handling == 'Drop':
                    processed_df = metrics_df.dropna()
                    kept_rows = len(processed_df)
                    st.info(f"Kept {kept_rows} out of {original_rows} rows ({kept_rows/original_rows:.2%}) after dropping NaNs.")

                    with st.expander("See detailed NaN analysis"):
                        nan_summary = metrics_df.isna().sum()
                        nan_percent = (nan_summary / original_rows) * 100
                        nan_df = pd.DataFrame({'NaN Count': nan_summary, 'NaN Percentage': nan_percent.map('{:.2f}%'.format)})
                        st.table(nan_df)

                        st.subheader("Missing Series by Detector")
                        for detector in nan_df[nan_df['NaN Count'] > 0].index:
                            with st.expander(f"See missing series for {detector}"):
                                missing_series = metrics_df[metrics_df[detector].isna()].index.tolist()
                                st.write(missing_series)
                else:
                    processed_df = metrics_df
                
                if not processed_df.empty:
                    st.subheader(f"Box Plot for {selected_metric}")
                    medians = processed_df.median().sort_values(ascending=False)
                    sorted_df = processed_df[medians.index]
                    fig_box = go.Figure()
                    for col in sorted_df.columns:
                        fig_box.add_trace(go.Box(y=sorted_df[col], name=col))
                    fig_box.update_layout(title=f"Distribution of {selected_metric} by Detector (sorted by median)", xaxis_title="Detector", yaxis_title=selected_metric)
                    st.plotly_chart(fig_box, use_container_width=True)
                else:
                    st.warning("No data remains after processing NaN values. Cannot display plot.")
            else:
                st.warning(f"No data found for the metric: {selected_metric}. Please compute the metrics first.")
        except Exception as e:
            st.error(f"An error occurred while loading or processing metric data: {e}")
