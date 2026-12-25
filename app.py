from __future__ import annotations
import os
import io
import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cellcap.data.loader import load_workbook, WorkbookValidationError
from cellcap.analytics.busy_hour import derive_busy_hour
from cellcap.forecasting.engine import evaluate_cell, prepare_cell
from cellcap.forecasting.predictive import evaluate_predictive_horizon
from cellcap.forecasting.network_risk import build_network_predictive_risk
from cellcap.forecasting.site_cluster_risk import build_predictive_site_cluster_risk
from cellcap.forecasting.early_warning import classify_early_warnings
from cellcap.forecasting.recommendations import build_engineering_recommendations
from cellcap.forecasting.action_planner import build_optimization_action_plan
from cellcap.forecasting.intervention_comparison import compare_intervention_scenarios
from cellcap.forecasting.action_tracking import prepare_action_tracker, assess_action_impact
from cellcap.rca.rules import analyze_cell
from cellcap.copilot.assistant import build_copilot_answer, answer_as_markdown
from cellcap.analytics.correlation import analyze_kpi_relationships, build_peer_context
from cellcap.analytics.simulator import simulate_capacity
from cellcap.analytics.cluster import build_cluster_summary, build_cluster_scenario
from cellcap.analytics.hotspots import detect_congestion_hotspots
from cellcap.analytics.load_imbalance import detect_neighbor_load_imbalance
from cellcap.analytics.capacity_gap import estimate_capacity_gap
from cellcap.analytics.priority_ranking import rank_capacity_priorities
from cellcap.analytics.scenario_planner import build_capacity_scenarios
from cellcap.analytics.geospatial import build_geospatial_inventory, identify_spatial_congestion_clusters, destination
from cellcap.analytics.sector_styling import sector_color
from cellcap.analytics.spatial_correlation import analyze_neighbor_spatial_correlation
from cellcap.data.inventory import load_inventory, InventoryValidationError

st.set_page_config(page_title='CellCap AI | Predictive RAN Capacity Intelligence',page_icon='📡',layout='wide',initial_sidebar_state='expanded')

def render_plotly_chart(fig, **kwargs):
    """Render Plotly charts with a consistent, unclipped responsive legend."""
    # Keep traces and chart semantics unchanged; only normalize presentation.
    has_legend = any(getattr(trace, 'showlegend', None) is not False for trace in fig.data)
    current = fig.layout.margin.to_plotly_json() if fig.layout.margin else {}
    margin = dict(
        l=max(42, current.get('l') or 0),
        r=max(24, current.get('r') or 0),
        t=max(48, current.get('t') or 0),
        b=max(82 if has_legend else 38, current.get('b') or 0)
    )
    layout_update = dict(margin=margin, autosize=True)
    if has_legend:
        layout_update['legend'] = dict(
            orientation='h', x=0.5, xanchor='center',
            y=-0.24, yanchor='top',
            font=dict(size=10, color='#E7F0FC'),
            bgcolor='rgba(13,32,56,0)',
            borderwidth=0,
            itemwidth=100
        )
    fig.update_layout(**layout_update)
    # Delegate to Streamlit's renderer. Do not call this wrapper recursively.
    container_width = kwargs.pop('use_container_width', True)
    st.plotly_chart(fig, use_container_width=container_width, **kwargs)



def render_compact_metric(container, label: str, value: str, accent: str = '#F4F8FF'):
    """Render a fixed-height metric card with responsive single-line value text."""
    safe_label = str(label).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    safe_value = str(value).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    length = len(safe_value)
    font_size = 23 if length <= 10 else 20 if length <= 13 else 17 if length <= 17 else 14
    container.markdown(f'''
    <div style="height:112px;min-height:112px;max-height:112px;width:100%;
                box-sizing:border-box;padding:16px 18px;border:1px solid #294B70;
                border-radius:15px;background:linear-gradient(145deg,#102744,#0D2038);
                display:flex;flex-direction:column;justify-content:center;overflow:hidden;
                font-family:inherit;">
      <div style="font-size:13px;line-height:1.2;color:#AFC5DD;white-space:nowrap;
                  overflow:hidden;text-overflow:ellipsis;">{safe_label}</div>
      <div style="font-size:{font_size}px;line-height:1.2;font-weight:500;color:{accent};
                  white-space:nowrap;overflow:hidden;text-overflow:clip;margin-top:10px;
                  letter-spacing:-0.35px;">{safe_value}</div>
    </div>''', unsafe_allow_html=True)



st.markdown("""
<style>
/* Keep all metric cards equal in height; shrink long values instead of wrapping. */
[data-testid="stMetric"] {
    min-width: 0 !important; height: 112px !important; min-height: 112px !important;
    max-height: 112px !important; box-sizing: border-box !important;
    display: flex !important; flex-direction: column !important;
    justify-content: center !important; overflow: hidden !important;
}
[data-testid="stMetricLabel"] {
    font-size: 0.78rem !important; line-height: 1.2 !important;
    white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important;
}
[data-testid="stMetricValue"] {
    font-size: clamp(0.88rem, 1.05vw, 1.22rem) !important;
    line-height: 1.18 !important; white-space: nowrap !important;
    overflow: hidden !important; text-overflow: ellipsis !important;
    overflow-wrap: normal !important; word-break: keep-all !important;
}
[data-testid="stMetricValue"] > div {
    font-size: inherit !important; line-height: inherit !important;
    white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important;
}
[data-testid="stMetricDelta"] { font-size: 0.72rem !important; line-height: 1.15 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown('''<style>
:root{color-scheme:dark}
html,body,[data-testid="stAppViewContainer"],.stApp{background:#071426!important;color:#E7F0FC!important}
[data-testid="stHeader"]{background:rgba(7,20,38,.96)!important}
/* Use the available desktop canvas instead of Streamlit's narrow centered content column. */
[data-testid="stMainBlockContainer"],.stMainBlockContainer,.block-container{width:100%!important;max-width:1540px!important;margin-left:auto!important;margin-right:auto!important;padding:1.6rem clamp(1.25rem,2.8vw,3rem) 3.5rem!important;box-sizing:border-box!important}
section[data-testid="stSidebar"]{width:285px!important;min-width:285px!important;background:#0B1C32!important;border-right:1px solid #1C3554!important}
section[data-testid="stSidebar"] > div{width:285px!important}
[data-testid="stSidebar"] *{color:#DCE9F8!important}
[data-testid="stSidebar"] .stMarkdown p,[data-testid="stSidebar"] label{font-size:14px!important;line-height:1.45!important}
h1,h2,h3,h4,p,label,.stMarkdown{color:#E7F0FC}
h1{font-size:2rem!important} h2{font-size:1.55rem!important} h3{font-size:1.2rem!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#102744,#0D2038)!important;border:1px solid #294B70!important;border-radius:15px!important;padding:19px!important;min-height:112px!important}
[data-testid="stMetricLabel"]{font-size:13px!important;color:#AFC5DD!important}
[data-testid="stMetricValue"]{font-size:clamp(16px,1.45vw,24px)!important;color:#F4F8FF!important;white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important}
@media(max-width:1100px){[data-testid="stMetricValue"]{font-size:clamp(14px,1.2vw,19px)!important}}
[data-testid="stPlotlyChart"]{background:#0D2038!important;border:1px solid #294B70!important;border-radius:16px!important;padding:12px!important;box-shadow:0 8px 26px #00000018}
[data-testid="stDataFrame"]{border:1px solid #294B70!important;border-radius:12px!important;overflow:hidden!important}
[data-testid="stVerticalBlockBorderWrapper"]{background:#0C1E34;border:1px solid #1B3858;border-radius:15px}
.stButton button,.stDownloadButton button{background:#1769AA!important;color:#fff!important;border:1px solid #2B83C7!important;border-radius:10px!important;font-weight:650!important;min-height:42px!important;padding:0 16px!important}
.stTabs [data-baseweb="tab-list"]{gap:7px!important;border-bottom:1px solid #294B70!important;flex-wrap:wrap!important}
.stTabs [data-baseweb="tab"]{background:#102744!important;border:1px solid #244365!important;border-radius:9px 9px 0 0!important;color:#DCE9F8!important;padding:10px 14px!important}
.stTabs [aria-selected="true"]{background:#15527A!important;color:#fff!important}
.cellcap-hero{background:radial-gradient(circle at 88% 10%,#176987 0,#123F65 30%,#102744 68%,#0C1D34 100%);border:1px solid #32658C;border-radius:20px;padding:38px 42px;margin:0 0 24px;box-shadow:0 14px 34px #00000024}
.cellcap-kicker{font-size:12px;letter-spacing:.17em;color:#72E5F1;font-weight:800}.cellcap-title{font-size:clamp(34px,3.2vw,48px);font-weight:850;color:#F4F8FF;line-height:1.12;margin:13px 0}.cellcap-sub{color:#D0E2F3;font-size:16px;max-width:1050px;line-height:1.6}.muted{color:#A9BED4;font-size:13px}
[data-testid="stAlert"]{background:#102744!important;border:1px solid #2B4C70!important}
@media(max-width:900px){[data-testid="stMainBlockContainer"],.stMainBlockContainer,.block-container{padding:1rem 1rem 2rem!important}.cellcap-hero{padding:25px 22px}.stTabs [data-baseweb="tab-list"]{overflow-x:auto;flex-wrap:nowrap!important}}
</style>''',unsafe_allow_html=True)
st.markdown('''<div class="cellcap-hero"><div class="cellcap-kicker">TELECOM ENGINEERING × MACHINE LEARNING × CAPACITY INTELLIGENCE</div><div class="cellcap-title">CellCap AI</div><div class="cellcap-sub">4G/5G RAN Capacity & Congestion Intelligence — predict busy-hour pressure, investigate evidence-backed risk signals and explore capacity scenarios.</div></div>''',unsafe_allow_html=True)

with st.sidebar:
    st.markdown('## 📡 CellCap AI')
    st.caption('Predictive RAN capacity intelligence')
    uploaded=st.file_uploader('KPI workbook (.xlsx)',type=['xlsx'],help='Retains.6.1 Daily_KPIs and Hourly_KPIs input structure.')
    inventory_upload=st.file_uploader('Site & Cell Inventory (.xlsx)',type=['xlsx'],help='A validated demo inventory is loaded automatically from data/ when no replacement workbook is selected.')
    bh_definition=st.selectbox('Busy-hour definition',['Maximum DL traffic','Maximum DL PRB'])
    threshold=st.slider('DL PRB screening threshold (%)',60,95,80)
    st.divider()
    st.markdown('**Network filters**')
    horizon=7
    st.caption('Forecast horizon: 7 days')
    st.caption('Default KPI sample data and bundled site/cell inventory are synthetic.')

# Load bundled demo inventory by default. A user-uploaded workbook always takes precedence.
DEFAULT_INVENTORY_PATH = os.path.join(os.path.dirname(__file__), 'data', 'CellCap_AI_Demo_Site_Cell_Inventory.xlsx')
if inventory_upload is not None:
    inventory_bytes = inventory_upload.getvalue()
    inventory_source_label = inventory_upload.name
elif os.path.isfile(DEFAULT_INVENTORY_PATH):
    with open(DEFAULT_INVENTORY_PATH, 'rb') as _inventory_file:
        inventory_bytes = _inventory_file.read()
    inventory_source_label = 'Bundled demo inventory'
else:
    inventory_bytes = None
    inventory_source_label = None

# Cache expensive workbook parsing and the per-cell ML/RCA pipeline. Streamlit reruns
# on every widget interaction; without these caches even selecting a cell retrains every model.
@st.cache_data(show_spinner=False, max_entries=8)
def _cached_load_workbook(workbook_bytes: bytes):
    return load_workbook(io.BytesIO(workbook_bytes))

@st.cache_data(show_spinner=False, max_entries=8)
def _cached_network_analysis(workbook_bytes: bytes, definition: str, prb_threshold: int, forecast_horizon: int):
    daily_data, hourly_data, quality_data = _cached_load_workbook(workbook_bytes)
    busy_hour_data = derive_busy_hour(hourly_data, daily_data, definition)
    forecast_map = {}; evaluation_map = {}; peer_map = {}; excluded_rows = []; output_rows = []
    for cell_id, group0 in busy_hour_data.groupby('cell_id', sort=False):
        group, reason = prepare_cell(group0)
        if reason:
            excluded_rows.append({'cell_id': cell_id, 'reason': reason}); continue
        try:
            evaluation = evaluate_cell(group, horizon=forecast_horizon)
            forecast = evaluation['forecast']
            peer = build_peer_context(busy_hour_data, str(cell_id))
            rca = analyze_cell(group, forecast, prb_threshold, peer_context=peer)
            forecast_map[str(cell_id)] = (group, forecast, evaluation, rca)
            evaluation_map[str(cell_id)] = evaluation
            peer_map[str(cell_id)] = peer
            output_rows.append({'cell_id': cell_id, 'technology': group.technology.iloc[-1], 'risk': rca['risk'],
                'predicted_peak_bh_dl_prb_pct': float(forecast.predicted_bh_dl_prb_pct.max()),
                'forecast_congested_days': int((forecast.predicted_bh_dl_prb_pct >= prb_threshold).sum()),
                'latest_bh_dl_prb_pct': float(group.bh_dl_prb_pct.iloc[-1]),
                'latest_bh_ul_prb_pct': float(group.bh_ul_prb_pct.iloc[-1]) if group.bh_ul_prb_pct.notna().any() else np.nan,
                'latest_bh_users': float(group.bh_active_users.iloc[-1]), 'selected_model': evaluation['selected_model'],
                'validation_mae_pp': float(evaluation['validation_mae'][evaluation['selected_model']]),
                'holdout_mae_pp': evaluation['holdout_mae'], 'holdout_rmse_pp': evaluation['holdout_rmse'],
                'holdout_bias_pp': evaluation['holdout_bias_pp'], 'validation_folds': evaluation['validation_folds'],
                'rca_signal_count': len(rca.get('drivers', [])),
                'optimization_priority_score': rca.get('optimization_priority_score', 0),
                'optimization_priority': rca.get('optimization_priority', 'Monitor')})
        except Exception as exc:
            excluded_rows.append({'cell_id': cell_id, 'reason': f'Forecast error: {exc}'})
    return daily_data, hourly_data, quality_data, busy_hour_data, forecast_map, evaluation_map, peer_map, excluded_rows, output_rows

load_started = time.perf_counter()
if uploaded is not None:
    workbook_bytes = uploaded.getvalue()
else:
    with open(os.path.join(os.path.dirname(__file__), 'CellCap_BH_Sample.xlsx'), 'rb') as workbook_file:
        workbook_bytes = workbook_file.read()

try:
    with st.spinner('Loading workbook and preparing cached network intelligence…'):
        daily, hourly, quality, bh, forecasts, evaluations, peer_contexts, excluded, records = _cached_network_analysis(
            workbook_bytes, bh_definition, threshold, forecast_horizon=horizon)
except WorkbookValidationError as exc:
    st.error(str(exc)); st.stop()
except Exception as exc:
    st.error(f'Workbook processing failed: {exc}'); st.stop()
if bh.empty:
    st.warning('No usable hourly busy-hour records were found.'); st.stop()
if not records:
    st.warning('No cells qualified for forecasting. At least 42 consecutive daily busy-hour records per cell are required in this release.')
    st.dataframe(pd.DataFrame(excluded), use_container_width=True); st.stop()
results = pd.DataFrame(records).sort_values(['optimization_priority_score', 'predicted_peak_bh_dl_prb_pct'], ascending=False).reset_index(drop=True)
results['status'] = results.risk.map({'High': 'High risk', 'Watch': 'Watch', 'Low': 'Low risk'})
analysis_elapsed = time.perf_counter() - load_started

# Global filters apply consistently to every analysis tab.
fc1,fc2=st.columns([1,1])
techs=sorted(results.technology.dropna().unique().tolist())
with fc1: selected_tech=st.multiselect('Technology',techs,default=techs)
with fc2: focus_cell=st.selectbox('Focus cell (optional)', ['All cells'] + sorted(results.cell_id.astype(str).unique().tolist()), key='global_focus_cell')
filtered=results[results.technology.isin(selected_tech)].copy()
if focus_cell != 'All cells': filtered=filtered[filtered.cell_id.astype(str)==focus_cell]
if filtered.empty: st.info('No cells match the selected filters.'); st.stop()

high=int((filtered.risk=='High').sum()); watch=int((filtered.risk=='Watch').sum()); low=int((filtered.risk=='Low').sum())
mean_prb=float(filtered.latest_bh_dl_prb_pct.mean()); mean_mae=float(filtered.holdout_mae_pp.mean())
metrics=st.columns(5)
metrics[0].metric('Cells screened',len(filtered))
metrics[1].metric('High risk',high,delta=f'{high/len(filtered):.0%} of screened',delta_color='inverse')
metrics[2].metric('Watch list',watch)
metrics[3].metric('Latest mean BH DL PRB',f'{mean_prb:.1f}%')
metrics[4].metric('Mean holdout MAE',f'{mean_mae:.2f} pp')
st.caption(f"Data window: {quality['date_min']} to {quality['date_max']} · Busy-hour rule: {bh_definition} · Threshold: {threshold}% · Forecast horizon: 7 days · Cached analysis load: {analysis_elapsed:.2f}s")
with st.expander('Performance diagnostics'):
    st.write('The workbook parsing, forecasting, peer benchmarking and RCA pipeline is cached by workbook content, busy-hour definition and threshold. Cell selection and chart interactions reuse the cached results.')
    st.metric('Time to retrieve analysis (including cache lookup)', f'{analysis_elapsed:.3f} s')
    if st.button('Clear analysis cache and recompute', key='clear_analysis_cache'):
        _cached_network_analysis.clear(); _cached_load_workbook.clear(); st.rerun()

tabs=st.tabs(['Network Overview','Congestion Heatmap','Cell Intelligence','Predictive RAN Intelligence','RCA & Actions','Cluster Analysis','Engineering Copilot','Capacity Simulator','Data Quality & Reports'])
with tabs[0]:
    left,right=st.columns([1,1.5])
    with left:
        counts=filtered.risk.value_counts().reindex(['High','Watch','Low'],fill_value=0).rename_axis('Risk').reset_index(name='Cells')
        fig=px.pie(counts,names='Risk',values='Cells',hole=.68,color='Risk',color_discrete_map={'High':'#F05D67','Watch':'#F3B64B','Low':'#21B78A'})
        fig.update_layout(
            title='Network risk distribution', paper_bgcolor='#0D2038',
            plot_bgcolor='#0D2038', font_color='#E7F0FC', height=350,
            margin=dict(l=12, r=12, t=52, b=66),
            legend=dict(
                title='Risk', orientation='h', x=0.5, xanchor='center',
                y=-0.18, yanchor='top', font=dict(size=11),
                entrywidth=75, entrywidthmode='pixels'
            )
        )
        render_plotly_chart(fig,use_container_width=True)
    with right:
        fig=px.bar(filtered.sort_values('predicted_peak_bh_dl_prb_pct'),x='predicted_peak_bh_dl_prb_pct',y='cell_id',color='risk',orientation='h',color_discrete_map={'High':'#F05D67','Watch':'#F3B64B','Low':'#21B78A'},labels={'predicted_peak_bh_dl_prb_pct':'Forecast peak BH DL PRB (%)','cell_id':'Cell','risk':'Risk'})
        fig.add_vline(x=threshold,line_dash='dash',line_color='#F3B64B',annotation_text='Threshold')
        fig.update_layout(
            title='Seven-day forecast peak by cell', paper_bgcolor='#0D2038',
            plot_bgcolor='#0D2038', font_color='#E7F0FC', height=390,
            margin=dict(l=10, r=18, t=50, b=66),
            legend=dict(
                title='Risk', orientation='h', x=0.5, xanchor='center',
                y=-0.18, yanchor='top', font=dict(size=11),
                entrywidth=75, entrywidthmode='pixels'
            )
        )
        render_plotly_chart(fig,use_container_width=True)
    st.subheader('Priority cell register')
    cols=['cell_id','technology','risk','optimization_priority_score','optimization_priority','predicted_peak_bh_dl_prb_pct','forecast_congested_days','selected_model','validation_folds','holdout_mae_pp','holdout_bias_pp']
    st.dataframe(filtered[cols].rename(columns={'predicted_peak_bh_dl_prb_pct':'Forecast peak PRB %','optimization_priority_score':'Priority score (0–100)','optimization_priority':'Optimization priority','forecast_congested_days':'Days over threshold','validation_folds':'Validation folds','holdout_mae_pp':'Holdout MAE (pp)','holdout_bias_pp':'Holdout bias (pp)'}),use_container_width=True,hide_index=True)
    st.download_button('⬇ Export filtered cell register (CSV)',filtered.to_csv(index=False).encode('utf-8'),file_name='cellcap_v2_cell_register.csv',mime='text/csv')
    if excluded:
        with st.expander(f'Cells excluded from forecasting ({len(excluded)})'):
            st.dataframe(pd.DataFrame(excluded),use_container_width=True,hide_index=True)

with tabs[1]:
    st.subheader('Network-wide hourly DL PRB heatmap')
    heat_cells=filtered.cell_id.astype(str).tolist()
    default_cells=heat_cells[:min(25,len(heat_cells))]
    chosen_heat=st.multiselect('Cells to display (limit recommended to 40)',heat_cells,default=default_cells,key='heat_cells')
    days=st.slider('Recent days to display',7,49,21,key='heat_days')
    h=hourly[hourly.cell_id.astype(str).isin(chosen_heat)].copy()
    if not h.empty:
        h=h[h.date>=h.date.max()-pd.Timedelta(days=days-1)]
        h['cell_hour']=h.cell_id.astype(str)+' · '+h.hour.astype(int).astype(str).str.zfill(2)+':00'
        p=h.pivot_table(index='cell_hour',columns='date',values='dl_prb_pct',aggfunc='mean')
        # Each spacer has a unique invisible category label; repeated blank labels are merged by Plotly.
        spaced_values=[]
        spaced_labels=[]
        ordered_cells=sorted(h.cell_id.astype(str).unique().tolist())
        for group_number,cid in enumerate(ordered_cells):
            # Reserve one row for every clock hour (00:00–23:00), even when
            # a cell has missing source observations; missing measurements remain blank.
            labels=[f'{cid} · {hour:02d}:00' for hour in range(24)]
            for label in labels:
                spaced_labels.append(label)
                if label in p.index:
                    spaced_values.append(p.loc[label].to_numpy())
                else:
                    spaced_values.append(np.full(len(p.columns),np.nan))
            if group_number < len(ordered_cells)-1:
                spaced_labels.append(chr(8203) * (group_number + 1))
                spaced_values.append(np.full(len(p.columns),np.nan))
        if spaced_values:
            p=pd.DataFrame(spaced_values,index=spaced_labels,columns=p.columns)
        heatmap_ticktext = ['' if str(label).strip(chr(8203)) == '' else str(label) for label in p.index]
        fig=px.imshow(p,aspect='auto',color_continuous_scale=[[0,'#102B49'],[.5,'#E3A43B'],[1,'#D94755']],zmin=0,zmax=100,labels={'x':'Date','y':'Cell · hour','color':'DL PRB %'})
        # Explicit category ticks prevent Plotly from silently thinning hourly labels.
        # Allocate enough vertical space for every hourly observation and cell separator.
        fig.update_yaxes(
            tickmode='array', tickvals=list(p.index), ticktext=heatmap_ticktext,
            automargin=True, tickfont=dict(size=10), categoryorder='array',
            categoryarray=list(p.index)
        )
        fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',
                          height=max(620,min(5200,19*len(p)+180)),
                          margin=dict(l=145,r=35,t=45,b=85))
        render_plotly_chart(fig,use_container_width=True)
    else: st.info('Select at least one cell to render the heatmap.')
    st.caption('Heatmap shows observed hourly DL PRB. It is not a forecast.')

with tabs[2]:
    cell=st.selectbox('Select a cell for detailed investigation',filtered.cell_id.astype(str).tolist(),key='detail_cell')
    g,fc,ev,rca=forecasts[cell]
    st.markdown(f'### {cell} · {g.technology.iloc[-1]}')
    c1,c2,c3,c4=st.columns(4)
    c1.metric('Forecast peak DL PRB',f'{fc.predicted_bh_dl_prb_pct.max():.1f}%')
    c2.metric('Days above threshold',f'{rca["days_over_threshold"]}/7')
    c3.metric('Selected model',ev['selected_model'])
    c4.metric('Final holdout MAE',f'{ev["holdout_mae"]:.2f} pp',help=f'Holdout bias: {ev["holdout_bias_pp"]:+.2f} percentage points')
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=g.date,y=g.bh_dl_prb_pct,name='Observed BH DL PRB',line=dict(color='#54A9F5',width=2.5)))
    fig.add_trace(go.Scatter(x=fc.date,y=fc.upper_90,name='Empirical upper band',line=dict(width=0),showlegend=True))
    fig.add_trace(go.Scatter(x=fc.date,y=fc.lower_90,name='Empirical validation band',fill='tonexty',fillcolor='rgba(71,155,220,.16)',line=dict(width=0)))
    fig.add_trace(go.Scatter(x=fc.date,y=fc.predicted_bh_dl_prb_pct,name='Forecast BH DL PRB',line=dict(color='#F3A847',width=3,dash='dash'),mode='lines+markers'))
    fig.add_hline(y=threshold,line_dash='dot',line_color='#F05D67',annotation_text='Screening threshold')
    fig.update_layout(title=f'{cell} | Observed history and seven-day forecast',yaxis_title='DL PRB (%)',paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=430,legend=dict(orientation='h',y=-.22))
    render_plotly_chart(fig,use_container_width=True)
    a,b=st.columns(2)
    with a:
        fig=px.line(g,x='date',y='bh_dl_traffic_gb',title='Busy-hour DL traffic',labels={'date':'Date','bh_dl_traffic_gb':'Traffic (GB)'})
        fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=310);render_plotly_chart(fig,use_container_width=True)
    with b:
        fig=px.line(g,x='date',y='bh_dl_throughput_mbps',title='Busy-hour DL user throughput',labels={'date':'Date','bh_dl_throughput_mbps':'Throughput (Mbps)'})
        fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=310);render_plotly_chart(fig,use_container_width=True)
    st.markdown('**Model validation comparison**')
    mdf=pd.DataFrame([{'Model':k,'Rolling validation MAE (pp)':v} for k,v in ev['validation_mae'].items()]).dropna().sort_values('Rolling validation MAE (pp)')
    fig=px.bar(mdf,x='Rolling validation MAE (pp)',y='Model',orientation='h',text_auto='.2f',title='Lower is better')
    fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=300);render_plotly_chart(fig,use_container_width=True)
    st.caption(f"Final untouched holdout: MAE {ev['holdout_mae']:.2f} pp · RMSE {ev['holdout_rmse']:.2f} pp · Bias {ev['holdout_bias_pp']:+.2f} pp. Model selection used {ev['validation_folds']} chronological validation window(s); the final holdout was not used to select the model.")
    model_rows=[{'Model':name,'Validation MAE (pp)':m['mae'],'Validation RMSE (pp)':m['rmse'],'Mean bias (pp)':m['bias_pp'],'Folds':m['folds'],'Observations':m['observations']} for name,m in ev['model_metrics'].items()]
    st.dataframe(pd.DataFrame(model_rows).sort_values('Validation MAE (pp)'),use_container_width=True,hide_index=True)
    st.caption('Forecast envelope: 90th percentile of absolute rolling-validation errors. It is descriptive and is not a calibrated 90% prediction interval.')
    with st.expander('Detailed busy-hour history and forecast'):
        st.dataframe(g[['date','busy_hour','bh_dl_prb_pct','bh_ul_prb_pct','bh_active_users','bh_dl_traffic_gb','bh_dl_throughput_mbps']],use_container_width=True,hide_index=True)
        st.dataframe(fc,use_container_width=True,hide_index=True)
    st.download_button('⬇ Download selected cell history (CSV)',g.to_csv(index=False).encode(),file_name=f'{cell}_bh_history.csv',mime='text/csv')

with tabs[3]:
    st.subheader('Advanced Forecasting & Predictive RAN Intelligence')
    st.caption('Explore 7-, 14- and 28-day busy-hour DL PRB outlooks using chronological model selection. Longer horizons require more continuous history.')
    predictive_cell = st.selectbox('Select cell for predictive analysis', filtered.cell_id.astype(str).tolist(), key='predictive_cell')
    predictive_history = forecasts[predictive_cell][0].copy()
    predictive_horizon = st.selectbox('Forecast horizon', [7, 14, 28], index=1, format_func=lambda x: f'{x} days', key='predictive_horizon')
    st.info('The selected model is re-evaluated for the chosen horizon. Holdout metrics are horizon-specific.')
    predictive_history.attrs['screening_threshold'] = threshold
    with st.spinner(f'Evaluating {predictive_horizon}-day forecast for {predictive_cell}…'):
        predictive_result = evaluate_predictive_horizon(predictive_history, int(predictive_horizon))
    if not predictive_result.get('available'):
        st.warning(predictive_result.get('reason', 'Predictive analysis is unavailable.'))
        st.caption('Select a cell with a longer, continuous daily busy-hour history or choose a shorter horizon.')
    else:
        pe = predictive_result['evaluation']; pf = predictive_result['forecast']
        pm = st.columns(5)
        pm[0].metric('Forecast peak PRB', f"{predictive_result['peak_prb_pct']:.1f}%")
        pm[1].metric('Days at/above threshold', f"{predictive_result['days_at_or_above_threshold']}/{predictive_horizon}")
        trend_value = str(predictive_result['trend_label'])
        trend_delta = f"{predictive_result['recent_trend_pp_per_day']:+.2f} pp/day"
        pm[2].markdown(f'''
        <div style="height:112px;min-height:112px;max-height:112px;box-sizing:border-box;
                    width:100%;padding:16px 18px;border:1px solid #294768;border-radius:16px;
                    background:#10243d;display:flex;flex-direction:column;justify-content:center;
                    overflow:hidden;font-family:inherit;">
          <div style="font-size:13px;line-height:1.2;color:#c7d7e9;white-space:nowrap;">Recent PRB trend</div>
          <div style="font-size:clamp(15px,1.35vw,25px);line-height:1.2;font-weight:500;
                      color:#edf5ff;white-space:nowrap;overflow:hidden;text-overflow:clip;
                      letter-spacing:-0.45px;margin-top:7px;">{trend_value}</div>
          <div style="margin-top:7px;align-self:flex-start;border-radius:14px;padding:3px 8px;
                      background:rgba(34,197,94,.16);color:#64d99a;font-size:11px;line-height:1.2;
                      white-space:nowrap;">↑ {trend_delta}</div>
        </div>''', unsafe_allow_html=True)
        pm[3].metric('Holdout MAE', f"{pe['holdout_mae']:.2f} pp")
        render_compact_metric(pm[4], 'Selected model', pe['selected_model'])
        if predictive_result['first_risk_date'] is not None:
            st.warning(f"First forecast day at/above {threshold}%: {predictive_result['first_risk_date'].strftime('%Y-%m-%d')}")
        else:
            st.success(f"No forecast day reaches the {threshold}% screening threshold in this horizon.")
        figp = go.Figure()
        figp.add_trace(go.Scatter(x=predictive_history.date, y=predictive_history.bh_dl_prb_pct, name='Observed busy-hour PRB', line=dict(color='#55A9F5', width=2.5)))
        figp.add_trace(go.Scatter(x=pf.date, y=pf.upper_90, name='Empirical upper envelope', line=dict(width=0), showlegend=True))
        figp.add_trace(go.Scatter(x=pf.date, y=pf.lower_90, name='Empirical validation envelope', fill='tonexty', fillcolor='rgba(71,155,220,.16)', line=dict(width=0)))
        figp.add_trace(go.Scatter(x=pf.date, y=pf.predicted_bh_dl_prb_pct, name=f'{predictive_horizon}-day forecast', line=dict(color='#F3A847', width=3, dash='dash'), mode='lines+markers'))
        figp.add_hline(y=threshold, line_dash='dot', line_color='#F05D67', annotation_text='Screening threshold')
        axis_values = pd.concat([pd.to_numeric(predictive_history['bh_dl_prb_pct'], errors='coerce'), pd.to_numeric(pf['predicted_bh_dl_prb_pct'], errors='coerce'), pd.to_numeric(pf['lower_90'], errors='coerce'), pd.to_numeric(pf['upper_90'], errors='coerce'), pd.Series([float(threshold)])]).dropna()
        axis_min = max(0.0, float(axis_values.min()) - max(3.0, float(axis_values.max()-axis_values.min())*0.12))
        axis_max = min(100.0, float(axis_values.max()) + max(3.0, float(axis_values.max()-axis_values.min())*0.12))
        if axis_max-axis_min < 10:
            midpoint=(axis_max+axis_min)/2; axis_min,axis_max=max(0.0,midpoint-5),min(100.0,midpoint+5)
        figp.update_layout(title=f'{predictive_cell} · {predictive_horizon}-day predictive outlook', yaxis_title='Busy-hour DL PRB (%)', yaxis=dict(range=[axis_min,axis_max],autorange=False), paper_bgcolor='#0D2038', plot_bgcolor='#0D2038', font_color='#E7F0FC', height=440, legend=dict(orientation='h', y=-.22))
        render_plotly_chart(figp, use_container_width=True)
        st.markdown('**Horizon-specific model validation**')
        model_frame = pd.DataFrame([{'Model': name, 'Validation MAE (pp)': m['mae'], 'Validation RMSE (pp)': m['rmse'], 'Mean bias (pp)': m['bias_pp'], 'Folds': m['folds']} for name,m in pe['model_metrics'].items()])
        st.dataframe(model_frame.sort_values('Validation MAE (pp)'), use_container_width=True, hide_index=True)
        st.caption(predictive_result['uncertainty_note'])
        st.download_button('Download predictive forecast (CSV)', pf.to_csv(index=False).encode('utf-8'), file_name=f'{predictive_cell}_{predictive_horizon}day_predictive_forecast.csv', mime='text/csv')
        st.warning('Planning guardrail: this is a busy-hour DL PRB forecast based on historical daily busy-hour records. It is not a traffic forecast, subscriber forecast, calibrated probability of congestion, or guarantee of future network performance.')


    st.divider()
    st.subheader('Network-wide Predictive Congestion Risk')
    st.caption('Evaluate all currently filtered cells and aggregate forecast threshold crossings by future date.')
    network_horizon=st.selectbox('Network forecast horizon',[7,14,28],index=0,format_func=lambda x:f'{x} days',key='network_predictive_horizon')
    if st.button('Run network-wide predictive screening',type='primary',key='run_network_predictive'):
        with st.spinner(f'Evaluating {len(filtered)} cells over {network_horizon} days…'):
            nr=build_network_predictive_risk(forecasts,filtered.cell_id.astype(str).tolist(),int(network_horizon),float(threshold))
        st.session_state['cellcap_network_predictive_result']=nr
        st.session_state['cellcap_network_predictive_key']=(int(network_horizon),float(threshold),tuple(sorted(filtered.cell_id.astype(str).tolist())))
    nkey=(int(network_horizon),float(threshold),tuple(sorted(filtered.cell_id.astype(str).tolist())))
    nr=st.session_state.get('cellcap_network_predictive_result')
    if nr is not None and st.session_state.get('cellcap_network_predictive_key')==nkey:
        if not nr.get('available'): st.warning(nr.get('reason','Network-wide predictive screening unavailable.'))
        else:
            ns=nr['summary']; mc=st.columns(5)
            mc[0].metric('Cells evaluated',ns['cells_evaluated']); mc[1].metric('Cells with any risk',ns['cells_with_any_risk'])
            mc[2].metric('Maximum at-risk cells',ns['maximum_at_risk_cells']); mc[3].metric('Peak at-risk share',f"{ns['peak_at_risk_share_pct']:.1f}%"); mc[4].metric('Cells excluded',ns['cells_excluded'])
            nd=nr['daily']; fn=go.Figure()
            fn.add_trace(go.Scatter(x=nd.date,y=nd['Cells at/above threshold'],name='Cells at/above threshold',mode='lines+markers',line=dict(color='#F05D67',width=3)))
            fn.add_trace(go.Scatter(x=nd.date,y=nd['Cells forecast'],name='Cells evaluated',mode='lines',line=dict(color='#55A9F5',dash='dot')))
            fn.update_layout(title=f'Network forecast congestion exposure · {network_horizon} days',xaxis_title='Forecast date',yaxis_title='Number of cells',yaxis=dict(rangemode='tozero',dtick=1 if ns['cells_evaluated']<=20 else None),paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=390,legend=dict(orientation='h',y=-.22))
            render_plotly_chart(fn,use_container_width=True)
            st.markdown('**Network-wide cell risk register**'); st.dataframe(nr['register'],use_container_width=True,hide_index=True)
            st.download_button('Download network predictive risk register (CSV)',nr['register'].to_csv(index=False).encode(),file_name=f'CellCap_Network_Predictive_Risk_{network_horizon}day.csv',mime='text/csv')
            st.markdown('**Daily network exposure register**'); st.dataframe(nd,use_container_width=True,hide_index=True)
            if not nr['excluded'].empty:
                with st.expander(f"Cells excluded from network forecast ({len(nr['excluded'])})"): st.dataframe(nr['excluded'],use_container_width=True,hide_index=True)
            st.warning('Risk means forecast busy-hour DL PRB is at or above the selected threshold. These are screening counts, not probabilities or guaranteed outcomes.')
    else: st.info('Select a horizon and run network-wide predictive screening. Results remain while the horizon, threshold and filtered cell set are unchanged.')


    st.divider()
    st.subheader('Predictive Site & Cluster Risk Intelligence')
    st.caption('Aggregates cell-level forecasts into engineering site groups and geographic proximity groups. Geographic groups are distance-based screening groups, not RF coverage clusters.')
    site_inv = None
    if inventory_bytes is not None:
        try:
            site_inv = load_inventory(inventory_bytes, expected_cell_ids=bh.cell_id.astype(str).unique().tolist())
        except Exception as inv_exc:
            st.warning(f'Inventory could not be loaded for site/cluster prediction: {inv_exc}')
    if site_inv is None or not site_inv.get('available'):
        st.info('Upload and validate the Site & Cell Inventory workbook in the sidebar to enable predictive site and cluster analysis.')
    else:
        sr1,sr2=st.columns(2)
        site_cluster_horizon=sr1.selectbox('Site/cluster forecast horizon',[7,14,28],index=0,format_func=lambda x:f'{x} days',key='site_cluster_horizon')
        spatial_radius=sr2.slider('Geographic grouping radius (km)',0.1,10.0,1.5,0.1,key='site_cluster_radius')
        if st.button('Run predictive site & cluster analysis',type='primary',key='run_site_cluster_risk'):
            with st.spinner('Aggregating cell forecasts by site and geographic group…'):
                scr=build_predictive_site_cluster_risk(forecasts,filtered.cell_id.astype(str).tolist(),site_inv,int(site_cluster_horizon),float(threshold),float(spatial_radius))
            st.session_state['cellcap_site_cluster_result']=scr
            st.session_state['cellcap_site_cluster_key']=(int(site_cluster_horizon),float(threshold),float(spatial_radius),tuple(sorted(filtered.cell_id.astype(str).tolist())))
        scr_key=(int(site_cluster_horizon),float(threshold),float(spatial_radius),tuple(sorted(filtered.cell_id.astype(str).tolist())))
        scr=st.session_state.get('cellcap_site_cluster_result')
        if scr is not None and st.session_state.get('cellcap_site_cluster_key')==scr_key:
            if not scr.get('available'):
                st.warning(scr.get('reason','Site/cluster predictive analysis unavailable.'))
            else:
                ss=scr['summary']; sm=st.columns(5)
                sm[0].metric('Sites assessed',ss['sites_assessed']); sm[1].metric('Spatial groups',ss['spatial_groups_assessed'])
                sm[2].metric('Cells forecast',ss['cells_forecast']); sm[3].metric('Cells excluded',ss['cells_excluded'])
                sm[4].metric('Forecast horizon',f"{ss['horizon_days']} days")
                st.markdown('**Predictive site risk register**')
                st.dataframe(scr['site_summary'],use_container_width=True,hide_index=True)
                st.download_button('Download site risk register (CSV)',scr['site_summary'].to_csv(index=False).encode(),file_name='CellCap_Predictive_Site_Risk.csv',mime='text/csv')
                st.markdown('**Geographic cluster risk register**')
                st.dataframe(scr['cluster_summary'],use_container_width=True,hide_index=True)
                st.download_button('Download geographic cluster risk register (CSV)',scr['cluster_summary'].to_csv(index=False).encode(),file_name='CellCap_Predictive_Geographic_Cluster_Risk.csv',mime='text/csv')
                st.markdown('**Daily site risk exposure**')
                st.dataframe(scr['site_daily'],use_container_width=True,hide_index=True)
                st.markdown('**Daily geographic cluster exposure**')
                st.dataframe(scr['cluster_daily'],use_container_width=True,hide_index=True)
                if not scr['excluded'].empty:
                    with st.expander(f"Cells excluded due to insufficient forecast history ({len(scr['excluded'])})"):
                        st.dataframe(scr['excluded'],use_container_width=True,hide_index=True)
                st.warning('Site risk aggregates cells mapped to the same Site_ID. Geographic cluster risk uses connected components of cell coordinates within the selected radius. Neither result proves RF coverage overlap, interference coupling, or traffic-transfer feasibility.')

                st.divider()
                st.subheader('Predictive Capacity Planning & Early Warning System')
                st.caption('Warning categories use the first forecast date at or above the configured DL PRB threshold. Persistence describes how many forecast days are at risk; it is not a probability.')
                ew=classify_early_warnings(scr['cell_forecasts'],int(site_cluster_horizon),float(threshold))
                if ew.get('available'):
                    es=ew['summary']; ec=st.columns(5)
                    ec[0].metric('Cells with warning',es['cells_with_warning'])
                    ec[1].metric('Immediate · P1',es['immediate_cells'])
                    ec[2].metric('Near-term · P2',es['near_term_cells'])
                    ec[3].metric('Planned · P3',es['planned_cells'])
                    ec[4].metric('Persistent risk',es['persistent_cells'])
                    st.markdown('**Warning definitions**')
                    st.markdown('\n'.join(['- **P1 · Immediate:** first threshold crossing within 1–3 forecast days.','- **P2 · Near-term:** first crossing within 4–7 forecast days.','- **P3 · Planned:** first crossing after day 7 within the selected horizon.','- **Persistent:** at-risk on at least half the forecast horizon (minimum 3 days).']))
                    st.markdown('**Cell-level early-warning register**')
                    st.dataframe(ew['cell_warnings'],use_container_width=True,hide_index=True)
                    st.download_button('Download cell early-warning register (CSV)',ew['cell_warnings'].to_csv(index=False).encode(),file_name='CellCap_Cell_Early_Warnings.csv',mime='text/csv')
                    st.markdown('**Site-level early-warning register**')
                    st.dataframe(ew['site_warnings'],use_container_width=True,hide_index=True)
                    st.download_button('Download site early-warning register (CSV)',ew['site_warnings'].to_csv(index=False).encode(),file_name='CellCap_Site_Early_Warnings.csv',mime='text/csv')
                    st.markdown('**Geographic cluster early-warning register**')
                    st.dataframe(ew['cluster_warnings'],use_container_width=True,hide_index=True)
                    st.download_button('Download cluster early-warning register (CSV)',ew['cluster_warnings'].to_csv(index=False).encode(),file_name='CellCap_Geographic_Cluster_Early_Warnings.csv',mime='text/csv')
                    st.info('Recommended investigation timing: P1 review now; P2 include in the next weekly capacity review; P3 include in the next planning cycle. These are workflow suggestions, not automated change recommendations.')

                    st.divider()
                    st.subheader('Intelligent RAN Engineering Recommendation Engine')
                    st.caption('Context-aware engineering diagnosis using forecast trajectory, threshold timing, persistence and same-site co-occurrence where inventory mapping is available. Missing RF/traffic evidence is explicitly identified rather than assumed.')
                    rec_result = build_engineering_recommendations(ew, scr['cell_forecasts'])
                    if rec_result.get('available'):
                        rs = rec_result['summary']
                        rc = st.columns(5)
                        rc[0].metric('Cells reviewed', rs['cells_reviewed'])
                        rc[1].metric('Immediate · P1', rs['immediate'])
                        rc[2].metric('Near-term · P2', rs['near_term'])
                        rc[3].metric('Planned · P3', rs['planned'])
                        rc[4].metric('Monitor', rs['monitor'])
                        st.markdown('**Prioritized engineering recommendation register**')
                        st.dataframe(rec_result['recommendations'], use_container_width=True, hide_index=True)
                        st.download_button('Download engineering recommendation register (CSV)',
                            rec_result['recommendations'].to_csv(index=False).encode('utf-8'),
                            file_name='CellCap_Intelligent_RAN_Engineering_Recommendations.csv', mime='text/csv')
                        st.markdown('**Detailed recommendation review**')
                        rec_ids = rec_result['recommendations']['Cell_ID'].astype(str).tolist()
                        selected_rec = st.selectbox('Select cell for recommendation details', rec_ids, key='recommendation_detail_cell')
                        selected_row = rec_result['recommendations'].loc[rec_result['recommendations']['Cell_ID'].astype(str)==selected_rec].iloc[0]
                        st.markdown(f"#### {selected_rec} · {selected_row['Recommendation category']}")
                        st.write('**Engineering diagnosis**')
                        st.write(selected_row.get('Diagnosis type', selected_row['Recommendation category']))
                        st.write('**Evidence coverage**')
                        st.write(selected_row.get('Evidence coverage', 'Forecast evidence'))
                        if pd.notna(selected_row.get('Forecast trend', None)):
                            st.caption(f"Forecast trend: {selected_row.get('Forecast trend')} · PRB slope: {selected_row.get('Forecast PRB slope (pp/day)', 'N/A')} pp/day")
                        if pd.notna(selected_row.get('Peak same-site co-occurrence (%)', None)):
                            st.caption(f"Peak same-site co-occurrence: {selected_row.get('Peak same-site concurrent at-risk cells')} of {selected_row.get('Same-site cells assessed')} cells ({selected_row.get('Peak same-site co-occurrence (%)')}%)")
                        st.write('**Engineering recommendation**')
                        st.write(selected_row['Engineering recommendation'])
                        for field, label in [('Supporting evidence','Supporting evidence'),('Suggested investigation steps','Suggested investigation steps'),('Implementation prerequisites','Implementation prerequisites'),('Post-investigation validation','Post-investigation validation'),('Expected benefit (qualitative)','Expected benefit')]:
                            st.markdown(f'**{label}**')
                            st.write(selected_row[field])
                        st.warning('Guardrail: validate all recommendations against live OSS counters, RF measurements, vendor feature/configuration support, spectrum and hardware constraints, mobility performance and operational approvals. The engine does not execute network changes or guarantee capacity gains.')

                        st.divider()
                        st.subheader('RAN Optimization Action Planner')
                        st.caption('Converts each investigation recommendation into a structured action plan with suggested owner role, review window, prerequisites and post-action KPI checks. Plans are proposals for engineering review, not executable network changes.')
                        action_result = build_optimization_action_plan(rec_result['recommendations'])
                        if action_result.get('available'):
                            aps = action_result['summary']
                            ac = st.columns(5)
                            ac[0].metric('Actions planned', aps['actions_planned'])
                            ac[1].metric('Immediate', aps['immediate'])
                            ac[2].metric('Near-term', aps['near_term'])
                            ac[3].metric('Planned', aps['planned'])
                            ac[4].metric('Sites in scope', aps['sites_in_scope'])
                            st.markdown('**Prioritized optimization action register**')
                            st.dataframe(action_result['plans'].drop(columns=['Action plan','Dependencies and inputs','Evidence basis','Expected benefit (qualitative)','Post-action KPI validation']), use_container_width=True, hide_index=True)
                            st.download_button('Download RAN optimization action register (CSV)',
                                action_result['plans'].to_csv(index=False).encode('utf-8'),
                                file_name='CellCap_RAN_Optimization_Action_Planner.csv', mime='text/csv')
                            st.markdown('**Detailed action plan**')
                            action_ids = action_result['plans']['Cell_ID'].astype(str).tolist()
                            selected_action = st.selectbox('Select cell for action planning', action_ids, key='action_planner_cell')
                            action_row = action_result['plans'].loc[action_result['plans']['Cell_ID'].astype(str)==selected_action].iloc[0]
                            st.markdown(f"#### {selected_action} · {action_row['Intervention category']}")
                            ac1,ac2,ac3 = st.columns(3)
                            ac1.metric('Priority', action_row['Priority'])
                            ac2.metric('Suggested owner', action_row['Suggested owner role'])
                            ac3.metric('Action window', action_row['Action window'])
                            st.markdown('**Proposed engineering action sequence**')
                            st.write(action_row['Action plan'])
                            st.markdown('**Dependencies and required inputs**')
                            st.write(action_row['Dependencies and inputs'])
                            st.markdown('**Evidence basis**')
                            st.write(action_row['Evidence basis'])
                            st.markdown('**Expected benefit (qualitative)**')
                            st.write(action_row['Expected benefit (qualitative)'])
                            st.markdown('**Post-action KPI validation**')
                            st.write(action_row['Post-action KPI validation'])
                            st.info('Recommended validation KPIs include DL PRB, DL user throughput, DL traffic, active users, accessibility and retainability, using a comparable busy-hour baseline and an approved post-change observation window.')
                            st.warning('Engineering safeguard: the planner does not calculate guaranteed capacity gain, select vendor parameters, issue OSS commands or approve a change. Confirm RF, spectrum, hardware, mobility, target-cell headroom, vendor support and change governance before implementation.')
                        else:
                            st.warning(action_result.get('reason','Action planning unavailable.'))

                        st.divider()
                        st.subheader('Engineering Action Tracking & Actual KPI Impact Assessment')
                        st.caption('Maintain an engineering action register, record implementation details and enter comparable pre/post KPI measurements. Download the CSV after editing to preserve the tracker between sessions.')
                        tracker_upload = st.file_uploader('Upload previously saved action tracker CSV (optional)', type=['csv'], key='v294_tracker_upload')
                        saved_tracker = None
                        if tracker_upload is not None:
                            try:
                                saved_tracker = pd.read_csv(tracker_upload)
                            except Exception as exc:
                                st.error(f'Could not read action tracker CSV: {exc}')
                        tracker_initial = prepare_action_tracker(action_result['plans'], saved_tracker)
                        tracker_edit = st.data_editor(
                            tracker_initial,
                            use_container_width=True,
                            hide_index=True,
                            key='v294_action_tracker_editor',
                            disabled=['Cell_ID','Site_ID','Priority','Intervention category','Suggested owner role','Action window'],
                            column_config={
                                'Implementation status': st.column_config.SelectboxColumn('Implementation status', options=['Planned','In progress','Implemented','Validated'], required=True),
                                'Implementation date': st.column_config.DateColumn('Implementation date', format='YYYY-MM-DD'),
                                'Baseline DL PRB (%)': st.column_config.NumberColumn('Baseline DL PRB (%)', min_value=0.0, max_value=100.0, format='%.2f'),
                                'Post-action DL PRB (%)': st.column_config.NumberColumn('Post-action DL PRB (%)', min_value=0.0, max_value=100.0, format='%.2f'),
                                'Baseline DL user throughput (Mbps)': st.column_config.NumberColumn('Baseline DL user throughput (Mbps)', min_value=0.0, format='%.2f'),
                                'Post-action DL user throughput (Mbps)': st.column_config.NumberColumn('Post-action DL user throughput (Mbps)', min_value=0.0, format='%.2f'),
                            }
                        )
                        impact_register = assess_action_impact(tracker_edit)
                        tc = st.columns(4)
                        tc[0].metric('Total actions', len(impact_register))
                        tc[1].metric('In progress', int((impact_register['Implementation status']=='In progress').sum()))
                        tc[2].metric('Implemented', int((impact_register['Implementation status']=='Implemented').sum()))
                        tc[3].metric('Validated', int((impact_register['Implementation status']=='Validated').sum()))
                        st.markdown('**Actual KPI impact assessment**')
                        impact_cols=['Cell_ID','Implementation status','Baseline DL PRB (%)','Post-action DL PRB (%)','DL PRB change (pp)','Baseline DL user throughput (Mbps)','Post-action DL user throughput (Mbps)','DL user throughput change (%)','Impact assessment status']
                        st.dataframe(impact_register[impact_cols],use_container_width=True,hide_index=True)
                        st.download_button('Download updated engineering action tracker (CSV)',
                            impact_register.to_csv(index=False).encode('utf-8'),
                            file_name='CellCap_Engineering_Action_Tracker.csv',mime='text/csv')
                        st.info('Measurement discipline: compare equivalent busy-hour windows and comparable traffic conditions. A positive DL PRB change means PRB reduced; a positive throughput change means throughput improved. Consider accessibility, retainability, traffic, active users and RF quality before declaring overall success. CSV export is the persistence mechanism; download and re-upload it in a later session.')
                        st.divider()
                        st.subheader('Intervention Comparison & Predictive KPI Impact')
                        st.caption('Compare transparent first-order PRB sensitivity scenarios for the selected cell. Traffic shift and capacity uplift are hypothetical inputs, not confirmed feasible interventions.')
                        scenario_cells = rec_result['recommendations']['Cell_ID'].astype(str).tolist()
                        scenario_cell = st.selectbox('Cell for intervention comparison', scenario_cells, key='v293_scenario_cell')
                        scenario_history = scr['cell_forecasts'].loc[scr['cell_forecasts']['Cell_ID'].astype(str)==scenario_cell].sort_values('date').copy()
                        sc1, sc2 = st.columns(2)
                        shift_assumption = sc1.slider('Hypothetical traffic shift (%)', 0, 40, 10, 5, key='v293_shift')
                        capacity_assumption = sc2.slider('Hypothetical effective capacity uplift (%)', 0, 50, 10, 5, key='v293_capacity')
                        comparison = compare_intervention_scenarios(scenario_history, float(threshold), 0.0, float(shift_assumption), float(capacity_assumption))
                        if comparison.get('available'):
                            ss = comparison['summary']
                            sm = st.columns(4)
                            sm[0].metric('Baseline peak PRB', f"{ss['baseline_peak']:.1f}%")
                            sm[1].metric('Baseline risk days', ss['baseline_risk_days'])
                            sm[2].metric('Best scenario peak', f"{ss['best_sensitivity_peak']:.1f}%")
                            sm[3].metric('Screening threshold', f"{ss['threshold_pct']:.1f}%")
                            chart = go.Figure()
                            chart.add_trace(go.Scatter(x=scenario_history['date'], y=scenario_history['predicted_bh_dl_prb_pct'], name='Baseline forecast', line=dict(width=3)))
                            for scenario_name in ['Traffic shift sensitivity','Capacity uplift sensitivity','Combined sensitivity']:
                                curve = comparison['curves'][scenario_name]
                                chart.add_trace(go.Scatter(x=curve['date'],y=curve[scenario_name],name=scenario_name,line=dict(dash='dash')))
                            chart.add_hline(y=float(threshold),line_dash='dot',annotation_text='Screening threshold')
                            chart.update_layout(title=f'{scenario_cell} · intervention sensitivity comparison',xaxis_title='Forecast date',yaxis_title='Estimated DL PRB (%)',height=390,margin=dict(l=20,r=20,t=55,b=20),legend=dict(orientation='h',y=-0.25))
                            render_plotly_chart(chart,use_container_width=True)
                            st.markdown('**Scenario comparison register**')
                            st.dataframe(comparison['register'],use_container_width=True,hide_index=True)
                            st.download_button('Download intervention comparison (CSV)',comparison['register'].to_csv(index=False).encode('utf-8'),file_name=f'CellCap_{scenario_cell}_Intervention_Comparison.csv',mime='text/csv')
                            st.info('Interpretation: scenario deltas are mathematical sensitivities under the selected assumptions. They do not prove that traffic can be shifted, that additional capacity is available, or that the assumed uplift can be delivered. Confirm RF, mobility, spectrum, hardware, transport and vendor constraints before using these scenarios in a plan.')
                        else:
                            st.warning(comparison.get('reason','Intervention comparison unavailable.'))
                    else:
                        st.warning(rec_result.get('reason', 'Engineering recommendations unavailable.'))
                else:
                    st.warning(ew.get('reason','Early-warning analysis unavailable.'))
                st.warning('Early-warning scores are deterministic prioritization indicators, not calibrated probabilities. Confirm forecasts against live counters, busy-hour definitions, planned events, RF quality and capacity constraints before taking action.')

        else:
            st.info('Select a horizon and geographic grouping radius, then run the site and cluster analysis.')

with tabs[4]:
    cell_rca=st.selectbox('Cell for RCA review',filtered.cell_id.astype(str).tolist(),key='rca_cell')
    g,fc,ev,rca=forecasts[cell_rca]
    peer=peer_contexts.get(cell_rca, {'available': False, 'reason': 'Peer context unavailable.'})
    st.markdown(f'### {cell_rca} · Evidence-led engineering review')
    risk_color={'High':'🔴','Watch':'🟠','Low':'🟢'}[rca['risk']]
    st.markdown(f"**{risk_color} {rca['risk']} risk** · Forecast peak {rca['peak_prb']:.1f}% · {rca['days_over_threshold']} forecast days at/above threshold")
    d1,d2,d3=st.columns(3)
    d1.metric('Evidence signals',len(rca.get('drivers',[])))
    d2.metric('Recommended investigations',len(rca['actions']))
    d3.metric('Comparable peer cells',peer.get('peer_count',0) if peer.get('available') else 'N/A')
    st.markdown('#### Ranked engineering signals')
    if rca.get('drivers'):
        st.dataframe(pd.DataFrame(rca['drivers']),use_container_width=True,hide_index=True)
    else:
        st.info('No elevated signal beyond the forecast screening result was detected from the available KPIs.')
    left_rca,right_rca=st.columns(2)
    with left_rca:
        st.markdown('#### Potential contributing hypotheses')
        for item in rca['reasons']: st.markdown('- '+item)
        st.markdown('#### Supporting evidence')
        for item in rca['evidence']: st.markdown('- '+item)
    with right_rca:
        st.markdown('#### Recommended engineering investigations')
        for i,item in enumerate(rca['actions'],1): st.markdown(f'{i}. {item}')
        st.info(rca['caveat'])
    st.divider()
    st.markdown('#### KPI relationship analysis')
    rel=rca.get('relationships',pd.DataFrame())
    if not rel.empty:
        st.dataframe(rel,use_container_width=True,hide_index=True)
        st.caption('Pearson correlation is descriptive, based on paired daily busy-hour observations. It does not demonstrate a causal relationship.')
    else: st.info('Insufficient KPI pairs for relationship analysis.')
    st.divider()
    st.markdown('#### Peer cohort benchmark')
    if peer.get('available'):
        st.caption(f"Cohort: {peer['cohort']} · {peer['peer_count']} peers · Comparison date: {peer['peer_date']}")
        st.dataframe(peer['comparison'],use_container_width=True,hide_index=True)
        st.caption('Peer cohorts are based on same-site metadata when available, otherwise same technology. They are not verified RF neighbor lists.')
    else: st.info(peer.get('reason','Peer comparison unavailable.'))
    st.download_button('⬇ Download RCA evidence pack (CSV)',pd.DataFrame([{'cell_id':cell_rca,'risk':rca['risk'],'peak_forecast_prb_pct':rca['peak_prb'],'signal':x['driver'],'strength':x['strength'],'evidence':x['evidence']} for x in rca.get('drivers',[])]).to_csv(index=False).encode(),file_name=f'{cell_rca}_RCA_Evidence.csv',mime='text/csv')
    st.divider()
    st.markdown('**Optional LLM explanation**')
    st.caption('Core RCA, correlations and peer comparisons are deterministic and work offline. LLM output only summarizes supplied evidence; it must not add measurements or claim verified causes.')
    api_key=st.text_input('OpenAI API key (used only when you request an explanation)',type='password',key='llm_key')
    if st.button('Generate engineering narrative',disabled=not bool(api_key)):
        try:
            from openai import OpenAI
            client=OpenAI(api_key=api_key)
            payload={'cell':cell_rca,'risk':rca['risk'],'drivers':rca.get('drivers',[]),'evidence':rca['evidence'],'hypotheses':rca['reasons'],'actions':rca['actions'],'peer_context':peer.get('cohort'),'caveat':rca['caveat']}
            response=client.responses.create(model='gpt-4.1-mini',input='Write a concise telecom engineering investigation brief using only supplied evidence. Separate observations from hypotheses and recommended checks. Do not invent KPIs, infer unprovided RF neighbor relations, claim causality, or add unsupported facts. Data: '+str(payload))
            st.markdown(response.output_text)
        except ImportError: st.error('Optional package missing. Install with: pip install openai')
        except Exception as exc: st.error(f'LLM request failed: {exc}')



with tabs[5]:
    inventory = None
    st.subheader('Site & Cell Inventory · Stage 2')
    st.caption(f'Active inventory: {inventory_source_label or "none"}. The bundled demo workbook loads automatically; selecting another workbook in the sidebar overrides it. KPI-only analysis remains available without inventory.')
    if inventory_bytes is None:
        st.info('No site/cell inventory is available. Upload a Site & Cell Inventory workbook in the sidebar to activate inventory validation.')
    else:
        try:
            inventory = load_inventory(inventory_bytes, expected_cell_ids=bh.cell_id.astype(str).unique().tolist())
            inv = inventory['summary']
            a,b,c,d = st.columns(4)
            a.metric('Inventory cells', inv['cells']); b.metric('Sites', inv['sites'])
            c.metric('Neighbor relations', inv['neighbors']); d.metric('KPI cells matched', inv.get('kpi_cells_matched', 0))
            if inventory['available']:
                st.success('Inventory structure and critical references passed validation.')
            else:
                st.error('Inventory validation found blocking issues. Resolve these before topology-based analysis.')
            if inventory['errors']:
                st.markdown('**Blocking validation findings**')
                for item in inventory['errors']: st.error(item)
            if inventory['warnings']:
                st.markdown('**Warnings / review items**')
                for item in inventory['warnings']: st.warning(item)
            st.markdown('#### Cell inventory register')
            st.dataframe(inventory['cells'], use_container_width=True, hide_index=True)
            st.markdown('#### Site inventory register')
            st.dataframe(inventory['sites'], use_container_width=True, hide_index=True)
            st.markdown('#### Directional neighbor relations')
            st.caption('Neighbor rows are candidate topology evidence only. They are not proof of coverage overlap, successful mobility, or feasible traffic transfer.')
            st.dataframe(inventory['neighbors'], use_container_width=True, hide_index=True)
            audit = pd.DataFrame([{'Severity':'ERROR','Finding':x} for x in inventory['errors']] + [{'Severity':'WARNING','Finding':x} for x in inventory['warnings']])
            if not audit.empty:
                st.download_button('Download inventory validation audit (CSV)', audit.to_csv(index=False).encode(), file_name='CellCap_Inventory_Validation_Audit.csv', mime='text/csv')
        except InventoryValidationError as exc:
            st.error(str(exc))

    st.divider()
    st.subheader('Multi-cell Cluster Analysis & Optimization Planning')
    st.caption('v2.6 Stage 1 adds simultaneous congestion hotspot detection using actual hourly PRB observations.')
    st.caption('Use workbook cluster/site metadata or manually select a logical group. Cluster membership does not establish RF adjacency.')
    metadata=[c for c in ['cluster_id','site_id'] if c in bh.columns and bh[c].notna().any()]
    mode=st.radio('Cluster definition',['Use workbook metadata','Select cells manually'],horizontal=True,key='cluster_mode')
    eligible=sorted(filtered.cell_id.astype(str).unique().tolist())
    if mode=='Use workbook metadata' and metadata:
        meta=st.selectbox('Grouping field',metadata,key='cluster_group_field')
        groups=sorted(bh[meta].dropna().astype(str).unique().tolist())
        group_value=st.selectbox(f'Select {meta}',groups,key='cluster_group_value')
        members=sorted(bh.loc[bh[meta].astype(str)==group_value,'cell_id'].astype(str).unique().tolist())
        members=[x for x in members if x in forecasts and x in eligible]
        cluster_name=f'{meta}: {group_value}'
    else:
        if mode=='Use workbook metadata': st.info('No cluster_id/site_id found. Select cells manually or add one of these columns to Daily_KPIs.')
        members=st.multiselect('Select cells for this logical cluster',eligible,default=eligible[:min(5,len(eligible))],key='manual_cluster_cells')
        cluster_name='User-defined logical cluster'
    if members:
        st.markdown(f'### {cluster_name}')
        cd=build_cluster_summary(bh,forecasts,results,members,threshold)
        if cd['available']:
            sm=cd['summary']; kk=st.columns(5)
            kk[0].metric('Cells',sm['cells']); kk[1].metric('High risk',sm['high_risk'])
            kk[2].metric('Watch list',sm['watch']); kk[3].metric('Mean forecast peak',f"{sm['mean_forecast_peak_prb']:.1f}%")
            kk[4].metric('Cells over threshold',sm['cells_forecast_over_threshold'])
            st.markdown('#### Cluster cell register')
            st.dataframe(cd['detail'],use_container_width=True,hide_index=True)

            hotspot_result = {'available': False}
            imbalance = {'available': False}
            st.markdown('#### Stage 1 · Simultaneous congestion hotspots')
            st.caption('A hotspot is a date/hour window where the configured minimum number of selected cells simultaneously exceed the DL PRB threshold. This is temporal co-occurrence, not proof of RF adjacency or traffic-transfer feasibility.')
            min_hotspot_cells = st.number_input(
                'Minimum concurrently congested cells', min_value=2,
                max_value=max(2, len(members)), value=min(2, len(members)),
                step=1, key='hotspot_min_cells'
            )
            hotspot_result = detect_congestion_hotspots(
                hourly, members, threshold=threshold,
                min_concurrent_cells=int(min_hotspot_cells)
            )
            if hotspot_result.get('available'):
                hs = hotspot_result['summary']
                hm = st.columns(4)
                hm[0].metric('Simultaneous hotspot windows', hs['hotspot_windows'])
                hm[1].metric('Cells involved', hs['cells_in_hotspots'])
                hm[2].metric('Maximum concurrent cells', hs['max_concurrent_cells'])
                hm[3].metric('Mean concurrent cells', f"{hs['mean_concurrent_cells']:.1f}")
                if hs['hotspot_windows']:
                    st.markdown('**Cells most frequently involved**')
                    st.dataframe(hotspot_result['cell_summary'], use_container_width=True, hide_index=True)
                    st.markdown('**Hotspot time windows**')
                    st.dataframe(hotspot_result['events'], use_container_width=True, hide_index=True)
                    st.download_button(
                        'Download congestion hotspot audit (CSV)',
                        hotspot_result['events'].to_csv(index=False).encode(),
                        file_name='CellCap_Congestion_Hotspot_Audit.csv',
                        mime='text/csv'
                    )
                else:
                    st.info(hotspot_result.get('message'))
            else:
                st.warning(hotspot_result.get('reason', 'Hotspot analysis is unavailable.'))

            st.markdown('#### Stage 2 · Neighbor load-imbalance screening')
            st.caption('Screens active directional inventory relations at matching date/hour timestamps. A candidate exists when the source cell is highly loaded and its listed neighbor is materially less loaded. This is not a traffic-transfer feasibility verdict.')
            if inventory is None or not inventory.get('available'):
                st.info('Upload and validate the site/cell inventory workbook to enable neighbor-based load-imbalance screening.')
            else:
                p1, p2, p3 = st.columns(3)
                source_limit = p1.slider('Source cell DL PRB threshold (%)', 60, 100, int(threshold), key='imb_source_prb')
                target_limit = p2.slider('Neighbor cell DL PRB ceiling (%)', 0, 80, 50, key='imb_target_prb')
                gap_limit = p3.slider('Minimum DL PRB gap (percentage points)', 5, 60, 20, key='imb_gap')
                if target_limit >= source_limit:
                    st.warning('Set the neighbor PRB ceiling below the source congestion threshold.')
                else:
                    imbalance = detect_neighbor_load_imbalance(
                        hourly, inventory, source_prb_threshold=float(source_limit),
                        neighbor_prb_ceiling=float(target_limit), min_prb_gap=float(gap_limit))
                    if not imbalance.get('available'):
                        st.info(imbalance.get('reason', 'Load-imbalance screening is unavailable.'))
                    else:
                        im = imbalance['summary']
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric('Candidate neighbor-hours', im['candidate_hours'])
                        m2.metric('Directional pairs', im['directional_pairs'])
                        m3.metric('Busy source cells', im['source_cells'])
                        m4.metric('Lower-load neighbor cells', im['target_cells'])
                        if im['candidate_hours']:
                            st.markdown('**Ranked directional neighbor pairs**')
                            st.dataframe(imbalance['pair_summary'], use_container_width=True, hide_index=True)
                            st.markdown('**Aligned date/hour evidence**')
                            st.dataframe(imbalance['events'], use_container_width=True, hide_index=True)
                            st.download_button('Download load-imbalance evidence (CSV)', imbalance['events'].to_csv(index=False).encode(), file_name='CellCap_Neighbor_Load_Imbalance.csv', mime='text/csv')
                        else:
                            st.info(imbalance.get('message', 'No candidate windows found.'))
                st.warning('Engineering validation still required: confirm RF coverage overlap, handover success/attempts, band and RAT compatibility, neighbor configuration, target-cell headroom and vendor-specific mobility/load-balancing behavior before proposing traffic steering.')

            st.markdown('#### Stage 3 · Forecast-led capacity gap identification')
            st.caption('Estimates the effective capacity uplift needed to bring forecast peak DL PRB down to the selected planning target. This is a utilization-equivalent screening estimate, not a throughput/Mbps dimensioning result.')
            target_capacity_prb = st.slider('Capacity planning target DL PRB (%)', 50, 95, int(threshold), key='capacity_gap_target_prb')
            capacity_gap = estimate_capacity_gap(cd['detail'], target_prb_pct=float(target_capacity_prb), inventory=inventory)
            if capacity_gap.get('available'):
                cg = capacity_gap['summary']
                q1, q2, q3, q4 = st.columns(4)
                q1.metric('Cells assessed', cg['cells_assessed'])
                q2.metric('Cells with capacity gap', cg['cells_with_gap'])
                q3.metric('Critical cells', cg['critical_cells'])
                q4.metric('Maximum uplift required', f"{cg['max_capacity_uplift_pct']:.1f}%")
                st.markdown('**Capacity priority register**')
                st.dataframe(capacity_gap['detail'], use_container_width=True, hide_index=True)
                if cg['cells_with_gap']:
                    gap_chart = capacity_gap['detail'].sort_values('Capacity uplift required (%)', ascending=True)
                    fig = px.bar(gap_chart, x='Capacity uplift required (%)', y='Cell ID', color='Capacity gap status', orientation='h',
                                 title='Estimated effective capacity uplift by cell',
                                 color_discrete_map={'Critical':'#D94755','Gap identified':'#E3A43B','Within target':'#28A879'})
                    fig.update_layout(paper_bgcolor='#0D2038', plot_bgcolor='#0D2038', font_color='#E7F0FC', height=max(330, 42*len(gap_chart)))
                    render_plotly_chart(fig, use_container_width=True)
                st.download_button('Download capacity gap register (CSV)', capacity_gap['detail'].to_csv(index=False).encode(),
                                   file_name='CellCap_Capacity_Gap_Register.csv', mime='text/csv')
                st.info('Interpretation: uplift = max(0, forecast peak PRB ÷ target PRB − 1). Estimated additional busy-hour traffic headroom scales the latest observed busy-hour traffic by the same ratio. Validate carrier bandwidth, spectrum, MIMO, scheduler efficiency, radio conditions and vendor counters before translating this screening estimate into an actual capacity action.')
            else:
                st.warning(capacity_gap.get('reason', 'Capacity gap analysis is unavailable.'))

            st.markdown('#### Stage 4 · Intelligent engineering capacity priority ranking')
            st.caption('Combines forecast congestion severity, capacity gap, simultaneous hotspot recurrence and directional neighbor-imbalance evidence into a transparent screening score. Optional evidence not available in the selected data contributes zero; this is a planning aid, not an automated optimization command.')
            if capacity_gap.get('available'):
                ranking = rank_capacity_priorities(
                    capacity_gap['detail'], hotspot_result=hotspot_result,
                    imbalance_result=imbalance, planning_target_prb=float(target_capacity_prb))
                if ranking.get('available'):
                    rs = ranking['summary']
                    r1, r2, r3, r4 = st.columns(4)
                    r1.metric('Cells ranked', rs['cells_ranked'])
                    r2.metric('P1 · Immediate review', rs['p1_cells'])
                    r3.metric('P2 · High priority', rs['p2_cells'])
                    r4.metric('P3 · Monitor', rs['p3_cells'])
                    st.markdown('**Engineering priority register**')
                    st.dataframe(ranking['detail'], use_container_width=True, hide_index=True)
                    st.download_button('Download engineering priority register (CSV)', ranking['detail'].to_csv(index=False).encode(),
                                       file_name='CellCap_Engineering_Priority_Register.csv', mime='text/csv')
                    st.info('Score weights: congestion severity 30%, capacity gap 35%, hotspot persistence 20%, neighbor imbalance 15%. Components are normalized to 0–100. P1 ≥75; P2 ≥50; P3 <50. Validate evidence coverage and engineering feasibility before action.')
                else:
                    st.warning(ranking.get('reason', 'Priority ranking is unavailable.'))
            else:
                st.info('Complete Stage 3 capacity-gap analysis to enable engineering priority ranking.')

            st.markdown('#### Stage 5 · Capacity optimization scenario planner')
            st.caption('First-order sensitivity only: assumed capacity gain increases effective capacity; traffic offload reduces offered load. This is not a vendor-specific network simulator.')
            if capacity_gap.get('available'):
                sc1, sc2, sc3 = st.columns(3)
                scenario_capacity_gain = sc1.slider('Assumed effective capacity gain (%)', 0, 100, 20, key='stage5_capacity_gain')
                scenario_offload = sc2.slider('Assumed traffic offload (%)', 0, 80, 10, key='stage5_traffic_offload')
                scenario_target = sc3.slider('Scenario target DL PRB (%)', 50, 95, int(target_capacity_prb), key='stage5_target_prb')
                scenario_result = build_capacity_scenarios(capacity_gap['detail'], float(scenario_capacity_gain), float(scenario_offload), float(scenario_target))
                if scenario_result.get('available'):
                    ss = scenario_result['summary']; smc = st.columns(4)
                    smc[0].metric('Cells assessed', ss['cells_assessed'])
                    smc[1].metric('Baseline above target', ss['baseline_cells_above_target'])
                    smc[2].metric('Meet target after scenario', ss['cells_meeting_target_after_scenario'])
                    smc[3].metric('Remain above target', ss['remaining_cells_above_target'])
                    st.metric('Mean forecast PRB after combined scenario', f"{ss['mean_combined_prb_pct']:.1f}%", delta=f"{ss['mean_combined_prb_pct']-ss['mean_baseline_prb_pct']:.1f} pp vs baseline")
                    st.dataframe(scenario_result['detail'], use_container_width=True, hide_index=True)
                    st.download_button('Download capacity scenario results (CSV)', scenario_result['detail'].to_csv(index=False).encode(), file_name='CellCap_Capacity_Optimization_Scenarios.csv', mime='text/csv')
                else: st.warning(scenario_result.get('reason', 'Scenario analysis unavailable.'))
            else: st.info('Complete Stage 3 capacity-gap analysis to enable scenario planning.')
            st.warning('Engineering guardrail: validate spectrum/carrier availability, hardware, antenna capability, scheduler efficiency, RF quality, mobility, neighbor configuration and target-cell headroom. Assumed gains/offload are not guaranteed outcomes.')

            st.markdown('#### Geospatial RAN Intelligence')
            st.caption('Maps use uploaded WGS84 coordinates. Sector wedge fill now follows the selected cell-level metric (including forecast DL PRB); wedges remain illustrative azimuth/beamwidth shapes, not RF coverage predictions.')
            geo = build_geospatial_inventory(inventory, ranking.get('detail') if ranking.get('available') else None) if inventory is not None else {'available': False, 'reason': 'Upload and validate Site & Cell Inventory to enable geospatial intelligence.'}
            if geo.get('available'):
                gs = geo['summary']; gm = st.columns(4)
                gm[0].metric('Cells mapped', gs['cells_mapped']); gm[1].metric('Sites mapped', gs['sites_mapped'])
                gm[2].metric('Cells with azimuth', gs['cells_with_azimuth']); gm[3].metric('Active neighbor relations', gs['active_relations'])
                map_cells = geo['cells'].copy()
                label_col = 'Engineering priority' if 'Engineering priority' in map_cells else 'Priority' if 'Priority' in map_cells else None
                if 'Priority score' in map_cells: map_cells['Map priority'] = map_cells['Priority score'].fillna(0).round(0).astype(int).astype(str)
                elif label_col: map_cells['Map priority'] = map_cells[label_col].fillna('Not ranked').astype(str)
                else: map_cells['Map priority'] = 'Not ranked'
                map_cells['Map label'] = map_cells['Cell_ID'].astype(str) + ' · ' + map_cells['Technology'].astype(str) + ' · ' + map_cells['Band'].astype(str)
                map_color_options = ['Technology', 'Band', 'Operational_Status'] + (['Forecast peak PRB (%)'] if 'Forecast peak PRB (%)' in map_cells.columns else [])
                color_by = st.selectbox('Map coloring', map_color_options, index=map_color_options.index('Forecast peak PRB (%)') if 'Forecast peak PRB (%)' in map_color_options else 0, key='geo_color_by')
                show_sectors = st.checkbox('Show illustrative sector wedges', value=True, key='geo_show_sectors')
                beamwidth_deg = st.slider('Illustrative horizontal beamwidth (degrees)', 30, 180, 65, 5, key='geo_beamwidth')
                sector_length_km = st.slider('Illustrative sector display length (km)', 0.1, 2.0, 0.65, 0.05, key='geo_sector_length')
                show_neighbors = st.checkbox('Show active directional neighbor links', value=True, key='geo_show_neighbors')
                fig_geo = go.Figure()
                if show_neighbors:
                    valid_ids = set(map_cells['Cell_ID'].astype(str))
                    active = geo['neighbors'][geo['neighbors']['Relation_Active'].astype(str).str.lower().isin(['yes','true','active','1','y'])]
                    coord = map_cells.set_index(map_cells['Cell_ID'].astype(str))
                    for _, rel in active.iterrows():
                        a_id, b_id = str(rel['Source_Cell_ID']), str(rel['Neighbor_Cell_ID'])
                        if a_id in valid_ids and b_id in valid_ids:
                            arow, brow = coord.loc[a_id], coord.loc[b_id]
                            fig_geo.add_trace(go.Scattergeo(lon=[arow['Longitude'],brow['Longitude']],lat=[arow['Latitude'],brow['Latitude']],mode='lines',line=dict(color='#7C91A8',width=1,dash='dot'),opacity=.55,showlegend=False,hoverinfo='text',text=f'{a_id} → {b_id} · candidate relation'))
                if show_sectors:
                    # Draw a filled fan polygon from each site using great-circle destinations.
                    # This is a cartographic bearing/beamwidth illustration, not an RF footprint.
                    from cellcap.analytics.geospatial import destination
                    for _, cell in map_cells[map_cells['Azimuth_available']].iterrows():
                        half = float(beamwidth_deg) / 2.0
                        bearings = [float(cell['Azimuth_deg']) - half + i * (float(beamwidth_deg) / 24.0) for i in range(25)]
                        ring = [(float(cell['Latitude']), float(cell['Longitude']))]
                        ring.extend(destination(cell['Latitude'], cell['Longitude'], b, float(sector_length_km)) for b in bearings)
                        ring.append(ring[0])
                        lats = [p[0] for p in ring]; lons = [p[1] for p in ring]
                        # Color the sector itself from the selected cell metric. In PRB mode,
                        # use the same low-to-high RdYlGn_r scale as the cell marker/colorbar.
                        # Site symbols remain a fixed teal reference color and do not encode PRB.
                        sector_metric = pd.to_numeric(pd.Series([cell.get(color_by)]), errors='coerce').iloc[0] if color_by in map_cells.columns else np.nan
                        sector_fill, sector_line = sector_color(color_by, sector_metric)
                        sector_hover = (f"{cell['Cell_ID']} · Forecast peak PRB: {float(sector_metric):.1f}% · " if color_by == 'Forecast peak PRB (%)' and pd.notna(sector_metric) else f"{cell['Cell_ID']} · {color_by}: {sector_metric} · " if pd.notna(sector_metric) else f"{cell['Cell_ID']} · " )
                        sector_hover += f"azimuth {cell['Azimuth_deg']:.0f}° · illustrative beamwidth {beamwidth_deg}° · {sector_length_km:.2f} km"
                        fig_geo.add_trace(go.Scattergeo(lon=lons, lat=lats, mode='lines',
                            fill='toself', fillcolor=sector_fill,
                            line=dict(color=sector_line,width=1.5),
                            showlegend=False, hoverinfo='text', text=sector_hover))
                fig_geo.add_trace(go.Scattergeo(lon=map_cells['Longitude'],lat=map_cells['Latitude'],text=map_cells['Map label']+'<br>Azimuth: '+map_cells['Azimuth_deg'].fillna(-1).astype(str)+'°',customdata=map_cells[['Cell_ID','Site_ID','Technology','Band','Operational_Status','Map priority']],mode='markers+text',textposition='top center',marker=dict(size=(map_cells['Forecast peak PRB (%)'].fillna(0).clip(0,100).div(100).mul(20).add(9) if color_by == 'Forecast peak PRB (%)' else 13),color=(pd.to_numeric(map_cells[color_by],errors='coerce') if color_by == 'Forecast peak PRB (%)' else map_cells[color_by].astype(str).map({v:i for i,v in enumerate(map_cells[color_by].astype(str).unique())})),colorscale=('RdYlGn_r' if color_by == 'Forecast peak PRB (%)' else 'Turbo'),showscale=(color_by == 'Forecast peak PRB (%)'),colorbar=dict(title='Forecast PRB (%)') if color_by == 'Forecast peak PRB (%)' else None,line=dict(width=1,color='#EAF3FC')),name='Cells',showlegend=False,hovertemplate='<b>%{customdata[0]}</b><br>Site: %{customdata[1]}<br>Technology: %{customdata[2]}<br>Band: %{customdata[3]}<br>Status: %{customdata[4]}<br>Priority: %{customdata[5]}<extra></extra>'))
                # Use a directional sector glyph rather than a generic circle in the cell legend.
                # The legend glyph is schematic; the actual filled wedges above carry per-cell PRB colours.
                if show_sectors and map_cells['Azimuth_available'].any():
                    fig_geo.add_trace(go.Scattergeo(
                        lon=[None], lat=[None], mode='markers',
                        marker=dict(symbol='triangle-up', angle=65, size=13,
                                    color='#D9A441', line=dict(color='#F5D06F', width=1.2)),
                        name=f'Cells · {beamwidth_deg}° sector',
                        hoverinfo='skip', showlegend=True))
                fig_geo.add_trace(go.Scattergeo(lon=geo['sites']['Longitude'],lat=geo['sites']['Latitude'],text=geo['sites']['Site_ID'],mode='markers',marker=dict(size=8,symbol='square',color='#5EEAD4',line=dict(width=1,color='#07213A')),name='Sites',hovertemplate='Site %{text}<extra></extra>'))
                fig_geo.update_geos(fitbounds='locations',visible=True, showcountries=False,showland=True,landcolor='#102744',showocean=True,oceancolor='#071426',showlakes=True,lakecolor='#071426',showcoastlines=False,projection_type='mercator')
                fig_geo.update_layout(height=560,margin=dict(l=0,r=0,t=20,b=0),paper_bgcolor='#0D2038',font_color='#E7F0FC',legend=dict(orientation='h',y=1.02),geo_bgcolor='#071426')
                render_plotly_chart(fig_geo,use_container_width=True)
                # Great-circle distances and directional neighbor geometry.
                from cellcap.analytics.geospatial import haversine_km, circular_angle_difference
                site_dist = []
                site_rows = geo['sites'].drop_duplicates('Site_ID').set_index('Site_ID')
                site_ids = list(site_rows.index)
                for i, sid_a in enumerate(site_ids):
                    for sid_b in site_ids[i+1:]:
                        arow, brow = site_rows.loc[sid_a], site_rows.loc[sid_b]
                        site_dist.append({'Site A': sid_a, 'Site B': sid_b,
                            'Distance (km)': haversine_km(arow['Latitude'], arow['Longitude'], brow['Latitude'], brow['Longitude'])})
                st.markdown('**Inter-site distance analysis**')
                dist_df = pd.DataFrame(site_dist)
                if not dist_df.empty:
                    st.dataframe(dist_df.round(3), use_container_width=True, hide_index=True)
                    st.download_button('Download inter-site distances (CSV)', dist_df.to_csv(index=False).encode(), file_name='CellCap_Inter_Site_Distances.csv', mime='text/csv')
                cell_idx = map_cells.drop_duplicates('Cell_ID').set_index(map_cells.drop_duplicates('Cell_ID')['Cell_ID'].astype(str))
                neighbor_geo = geo['neighbors'].copy()
                geo_rows = []
                for _, rel in neighbor_geo.iterrows():
                    a_id, b_id = str(rel['Source_Cell_ID']), str(rel['Neighbor_Cell_ID'])
                    if a_id in cell_idx.index and b_id in cell_idx.index:
                        aa, bb = cell_idx.loc[a_id], cell_idx.loc[b_id]
                        distance = haversine_km(aa['Latitude'], aa['Longitude'], bb['Latitude'], bb['Longitude'])
                        azdiff = circular_angle_difference(aa.get('Azimuth_deg'), bb.get('Azimuth_deg'))
                        geo_rows.append({'Source cell':a_id,'Neighbor cell':b_id,'Distance (km)':distance,
                            'Source azimuth (deg)':aa.get('Azimuth_deg'),'Neighbor azimuth (deg)':bb.get('Azimuth_deg'),
                            'Azimuth difference (deg)':azdiff,'Relation active':rel.get('Relation_Active')})
                neighbor_geometry = pd.DataFrame(geo_rows)
                st.markdown('**Neighbor distance and azimuth geometry**')
                if not neighbor_geometry.empty:
                    st.dataframe(neighbor_geometry.round(2), use_container_width=True, hide_index=True)
                    st.download_button('Download neighbor geometry (CSV)', neighbor_geometry.to_csv(index=False).encode(), file_name='CellCap_Neighbor_Geometry.csv', mime='text/csv')
                st.markdown('#### Spatial congestion intelligence')
                st.caption('Groups forecast-congested cells by geographic proximity and overlays forecast PRB severity. Proximity is not proof of RF overlap or a shared interference domain.')
                if 'Forecast peak PRB (%)' in map_cells.columns:
                    gc1, gc2 = st.columns(2)
                    spatial_radius = gc1.slider('Spatial grouping radius (km)', 0.2, 10.0, 1.5, 0.1, key='geo_cluster_radius')
                    spatial_threshold = gc2.slider('Forecast congestion threshold (%)', 50, 100, int(threshold), key='geo_cluster_prb')
                    spatial_result = identify_spatial_congestion_clusters(map_cells, radius_km=float(spatial_radius), prb_threshold_pct=float(spatial_threshold))
                    if spatial_result.get('available'):
                        st.metric('Geographic congestion clusters', spatial_result['summary']['clusters'], delta=f"{spatial_result['summary']['cells_in_clusters']} cells in clusters")
                        if not spatial_result['clusters'].empty:
                            st.dataframe(spatial_result['clusters'].round(3), use_container_width=True, hide_index=True)
                            st.download_button('Download spatial congestion clusters (CSV)', spatial_result['clusters'].to_csv(index=False).encode(), file_name='CellCap_Spatial_Congestion_Clusters.csv', mime='text/csv')
                        else:
                            st.info(spatial_result.get('reason', 'No spatial congestion clusters found.'))
                    else:
                        st.info(spatial_result.get('reason', 'Spatial clustering unavailable.'))
                else:
                    st.info('Forecast PRB is unavailable in the current cell register. Complete forecasting and capacity analysis to enable spatial congestion intelligence.')
                st.markdown('#### Advanced RAN spatial correlation')
                st.caption('Compares forecast PRB across active directional neighbor relations and their geographic separation. This is an association screen, not evidence of RF overlap, interference or causal impact.')
                spatial_corr = analyze_neighbor_spatial_correlation(map_cells, geo['neighbors'])
                if spatial_corr.get('available'):
                    cs = spatial_corr['summary']
                    cc = st.columns(4)
                    cc[0].metric('Active pairs assessed', cs['active_pairs'])
                    cc[1].metric('Both ends elevated', cs['both_elevated'])
                    cc[2].metric('Source high / neighbor lower', cs['source_high_neighbor_lower'])
                    cc[3].metric('Mean pair distance', f"{cs.get('mean_pair_distance_km', 0):.2f} km")
                    if cs.get('pearson_correlation') is not None:
                        st.metric('Directional-pair PRB correlation', f"{cs['pearson_correlation']:.2f}",
                                  help='Pearson correlation across directional neighbor-pair observations; descriptive only and sensitive to small samples and repeated cells.')
                    if not spatial_corr['detail'].empty:
                        st.dataframe(spatial_corr['detail'].round(2), use_container_width=True, hide_index=True)
                        st.download_button('Download spatial correlation register (CSV)',
                            spatial_corr['detail'].to_csv(index=False).encode(),
                            file_name='CellCap_Spatial_Correlation_Register.csv', mime='text/csv')
                    else:
                        st.info(spatial_corr.get('reason', 'No eligible neighbor pairs.'))
                else:
                    st.info(spatial_corr.get('reason', 'Spatial correlation unavailable.'))

                st.markdown('**Mapped cell register**')
                st.dataframe(map_cells,use_container_width=True,hide_index=True)
                st.download_button('Download geospatial cell register (CSV)',map_cells.to_csv(index=False).encode(),file_name='CellCap_Geospatial_Cell_Register.csv',mime='text/csv')
                st.markdown('**Neighbor topology register**')
                st.dataframe(geo['neighbors'],use_container_width=True,hide_index=True)
            else:
                st.info(geo.get('reason','Geospatial analysis unavailable.'))
            st.info('Geospatial guardrail: sector wedges are illustrative bearing/beamwidth drawings, not RF coverage predictions. Distances and azimuth differences are geometric screening metrics only. Neighbor links do not prove RF overlap or load-transfer feasibility. Demo coordinates are synthetic.')

            st.download_button('Download cluster register (CSV)',cd['detail'].to_csv(index=False).encode(),file_name='CellCap_Cluster_Register.csv',mime='text/csv')
            left,right=st.columns(2)
            with left:
                fig=px.bar(cd['detail'],x='Cell ID',y='Forecast peak PRB (%)',color='Risk',title='Forecast peak PRB by cell',
                           color_discrete_map={'High':'#D94755','Watch':'#E3A43B','Low':'#28A879'})
                fig.add_hline(y=threshold,line_dash='dot',line_color='#F05D67')
                fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=360)
                render_plotly_chart(fig,use_container_width=True)
            with right:
                rdf=pd.DataFrame({'Risk':['High','Watch','Low'],'Cells':[sm['high_risk'],sm['watch'],sm['low']]})
                fig=px.pie(rdf,names='Risk',values='Cells',hole=.58,color='Risk',title='Cluster risk composition',
                           color_discrete_map={'High':'#D94755','Watch':'#E3A43B','Low':'#28A879'})
                fig.update_layout(paper_bgcolor='#0D2038',font_color='#E7F0FC',height=360)
                render_plotly_chart(fig,use_container_width=True)
            st.markdown('#### Network-wide optimization sensitivity')
            st.caption('First-order sensitivity applied independently to each cell; not a traffic-routing or neighbor-load-transfer simulator.')
            a,b,c=st.columns(3)
            growth=a.slider('Cluster traffic growth (%)',-20,50,10,key='cluster_growth')
            shift=b.slider('Offered-load reduction (%)',0,50,0,key='cluster_shift')
            capacity=c.slider('Effective capacity gain (%)',0,50,0,key='cluster_capacity')
            scenario=build_cluster_scenario(forecasts,members,growth,shift,capacity,threshold)
            if not scenario.empty:
                x,y,z=st.columns(3)
                x.metric('Baseline cluster peak',f"{scenario['Baseline forecast peak PRB (%)'].max():.1f}%")
                y.metric('Scenario cluster peak',f"{scenario['Scenario peak PRB (%)'].max():.1f}%",
                         delta=f"{scenario['Scenario peak PRB (%)'].max()-scenario['Baseline forecast peak PRB (%)'].max():+.1f} pp",delta_color='inverse')
                z.metric('Scenario cells over threshold',int(scenario['Scenario threshold breach'].sum()))
                fig=px.bar(scenario,x='Cell ID',y=['Baseline forecast peak PRB (%)','Scenario peak PRB (%)'],barmode='group',title='Baseline versus scenario')
                fig.add_hline(y=threshold,line_dash='dot',line_color='#F05D67')
                fig.update_layout(paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=360)
                render_plotly_chart(fig,use_container_width=True)
                st.dataframe(scenario,use_container_width=True,hide_index=True)
                st.download_button('Download cluster scenario (CSV)',scenario.to_csv(index=False).encode(),file_name='CellCap_Cluster_Scenario.csv',mime='text/csv')
            st.markdown('#### Optimization attention queue')
            attention=cd['detail'][cd['detail']['Priority score']>=50]
            if attention.empty: st.success('No cells meet the default priority score of 50.')
            else: st.dataframe(attention[['Cell ID','Risk','Priority score','Forecast peak PRB (%)','Forecast days >= threshold']],use_container_width=True,hide_index=True)
        else: st.warning(cd['reason'])
    else: st.info('Select at least one eligible cell to build a cluster analysis.')

with tabs[6]:
    st.subheader('RAN Engineering Copilot')
    st.caption('Ask a question about a selected cell. The offline assistant uses the workbook, forecast, RCA and peer evidence already calculated by CellCap AI.')
    cop_cell=st.selectbox('Cell to investigate',filtered.cell_id.astype(str).tolist(),key='copilot_cell')
    cg,cfc,cev,crca=forecasts[cop_cell]
    cpeer=peer_contexts.get(cop_cell, {'available':False,'reason':'Peer context unavailable.'})
    examples=['Why is this cell at congestion risk?','What should I investigate first?',
              'How reliable is the seven-day forecast?','Compare this cell with its peer cohort.',
              'Do the available RF KPIs suggest a radio quality issue?']
    st.markdown('**Example questions**')
    qcols=st.columns(5)
    for idx,example in enumerate(examples):
        with qcols[idx]:
            if st.button(example,key=f'copilot_example_{idx}',use_container_width=True):
                st.session_state['copilot_question']=example
    question=st.text_area('Ask an engineering question',key='copilot_question',height=90,
                          placeholder='Example: Why is DL PRB increasing while traffic is stable?')
    if st.button('Analyse with CellCap Copilot',type='primary',key='run_copilot'):
        try:
            st.session_state['copilot_answer']=build_copilot_answer(question,cop_cell,cg,cfc,cev,crca,cpeer,threshold)
            st.session_state['copilot_answer_cell']=cop_cell
        except Exception as exc: st.error(f'Unable to prepare evidence-based answer: {exc}')
    saved_answer=st.session_state.get('copilot_answer')
    if saved_answer and st.session_state.get('copilot_answer_cell')==cop_cell:
        st.divider()
        with st.container(key='copilot_answer_panel'):
                st.markdown('''<style>
                .st-key-copilot_answer_panel p,
                .st-key-copilot_answer_panel li,
                .st-key-copilot_answer_panel h3 {font-size:0.91rem; line-height:1.48;}
                .st-key-copilot_answer_panel h3 {font-weight:650; margin-bottom:0.55rem;}
                .st-key-copilot_answer_panel ul,
                .st-key-copilot_answer_panel ol {margin-top:0.25rem; margin-bottom:0.55rem;}
                </style>''', unsafe_allow_html=True)
                st.markdown(answer_as_markdown(saved_answer))
        st.download_button('Download investigation brief (.md)',answer_as_markdown(saved_answer).encode('utf-8'),
            file_name=f'{cop_cell}_engineering_investigation.md',mime='text/markdown',key='download_copilot_brief')
        with st.expander('Optional LLM rewrite (requires internet and your own API key)'):
            st.caption('The deterministic evidence answer is the source of truth. The optional model may improve wording but must not add measurements, claim causality or infer unverified neighbors.')
            llm_key=st.text_input('OpenAI API key (not saved)',type='password',key='copilot_llm_key')
            if st.button('Generate polished engineering brief',disabled=not bool(llm_key),key='copilot_llm_run'):
                try:
                    from openai import OpenAI
                    client=OpenAI(api_key=llm_key)
                    prompt=("Rewrite this structured RAN investigation evidence as a concise engineering brief. Use only supplied facts. "
                            "Separate observations, hypotheses and checks. Do not invent KPI values, claim causality, infer RF neighbors "
                            "or propose automatic parameter changes. Preserve all caveats.\\n\\n"+
                            json.dumps(saved_answer['llm_context'],ensure_ascii=False,default=str))
                    response=client.responses.create(model='gpt-4.1-mini',input=prompt)
                    st.markdown(response.output_text)
                except ImportError: st.error('Optional package missing. Install with: python -m pip install openai')
                except Exception as exc: st.error(f'LLM request failed: {exc}')
    else: st.info('Choose a cell, enter a question or select an example, then run the copilot. Core answers work offline.')
    st.info('This is an evidence-grounded investigation assistant, not an autonomous network controller. Validate engineering hypotheses before action.')

with tabs[7]:
    sim_cell=st.selectbox('Cell for capacity scenario',filtered.cell_id.astype(str).tolist(),key='sim_cell')
    g,fc,ev,rca=forecasts[sim_cell]
    s1,s2,s3=st.columns(3)
    growth=s1.slider('DL traffic growth (%)',-20,50,15)
    shifted=s2.slider('Traffic shifted away (%)',0,50,0)
    capacity=s3.slider('Effective capacity gain (%)',0,50,0)
    scenario=simulate_capacity(fc,growth,shifted,capacity)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=fc.date,y=fc.predicted_bh_dl_prb_pct,name='Baseline forecast',line=dict(color='#55A9F5',width=3)))
    fig.add_trace(go.Scatter(x=scenario.date,y=scenario.scenario_prb_pct,name='Scenario PRB',line=dict(color='#F3A847',width=3,dash='dash')))
    fig.add_hline(y=threshold,line_dash='dot',line_color='#F05D67')
    fig.update_layout(title='First-order capacity sensitivity scenario',yaxis_title='Estimated DL PRB (%)',paper_bgcolor='#0D2038',plot_bgcolor='#0D2038',font_color='#E7F0FC',height=390)
    render_plotly_chart(fig,use_container_width=True)
    k1,k2,k3=st.columns(3)
    k1.metric('Baseline peak',f'{fc.predicted_bh_dl_prb_pct.max():.1f}%')
    k2.metric('Scenario peak',f'{scenario.scenario_prb_pct.max():.1f}%',delta=f'{scenario.scenario_prb_pct.max()-fc.predicted_bh_dl_prb_pct.max():+.1f} pp',delta_color='inverse')
    k3.metric('Scenario days above threshold',int((scenario.scenario_prb_pct>=threshold).sum()))
    st.warning('Scenario assumption: PRB changes linearly with traffic load and inversely with effective capacity. This is a sensitivity calculator, not a validated RF/network simulator. Traffic shift is modeled as a reduction in this cell’s offered load.')
    st.dataframe(scenario,use_container_width=True,hide_index=True)

with tabs[8]:
    st.subheader('Input data quality')
    q1,q2,q3,q4=st.columns(4)
    q1.metric('Quality status',quality['quality_status'])
    q2.metric('Hourly rows usable',quality['hourly_rows_usable'])
    q3.metric('Incomplete cell-days',quality['cell_days_with_incomplete_24h'])
    q4.metric('Duplicate hourly rows',quality['duplicate_cell_date_hour_rows'])
    quality_summary={k:v for k,v in quality.items() if k!='coverage_detail'}
    st.json(quality_summary)
    st.markdown('**Hourly coverage by cell and date**')
    coverage_detail=quality.get('coverage_detail',pd.DataFrame())
    if not coverage_detail.empty:
        quality_cells=['All cells']+sorted(coverage_detail.cell_id.astype(str).unique().tolist())
        quality_cell=st.selectbox('Inspect data quality for cell',quality_cells,key='quality_cell_filter')
        quality_view=coverage_detail if quality_cell=='All cells' else coverage_detail[coverage_detail.cell_id.astype(str)==quality_cell]
        st.dataframe(quality_view,use_container_width=True,hide_index=True)
        st.download_button('⬇ Download hourly coverage audit (CSV)',quality_view.to_csv(index=False).encode(),file_name='CellCap_AI_Hourly_Coverage_Audit.csv',mime='text/csv')
    st.markdown('**Forecast eligibility**')
    st.write(f'Forecasted cells: {len(results)} · Excluded cells: {len(excluded)} · Minimum history: 42 consecutive daily busy-hour observations.')
    if excluded: st.dataframe(pd.DataFrame(excluded),use_container_width=True,hide_index=True)
    st.markdown('**Report export**')
    summary={'cells':len(filtered),'high':int((filtered.risk=='High').sum()),'other':int((filtered.risk!='High').sum()),'threshold':threshold}
    report_cell=st.selectbox('Include optional detailed RCA section',filtered.cell_id.astype(str).tolist(),key='report_cell')
    rg,rfc,rev,rrca=forecasts[report_cell]
    try:
        from cellcap.reports.pdf_report import build_pdf
        pdf=build_pdf(summary,filtered,report_cell,rrca)
        st.download_button('⬇ Download executive PDF report',pdf,file_name='CellCap_AI_Executive_Report.pdf',mime='application/pdf')
    except ImportError as exc:
        st.warning('PDF export is temporarily unavailable because the ReportLab dependency is missing or incompatible. Install the compatible version with: python -m pip install \"reportlab>=4.4.9,<5\"')
        st.caption(f'Dependency detail: {exc}')
    st.download_button('⬇ Download complete forecast register (CSV)',filtered.to_csv(index=False).encode(),file_name='CellCap_AI_Forecast_Register.csv',mime='text/csv')

st.divider()
st.caption('CellCap AI · Local-first demonstration · Synthetic sample data · Forecasts and RCA are decision-support screening outputs, not proof of subscriber impact or verified root cause.')
